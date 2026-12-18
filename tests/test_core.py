import asyncio
import base64
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from cryptography.fernet import Fernet
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from backend.nova import agent, main, providers
from backend.nova.db import Base, get_db
from backend.nova.mcp_client import discover_tools, validate_tool_arguments
from backend.nova.models import Approval, Conversation, ConversationMessage, GitHubConnection, MCPServer, Project, ProjectNote, ProviderConfig, Task
from backend.nova.migrations import run_migrations
from backend.nova.plugins import discover_bundled_plugins, discover_skills, validate_manifest, validate_skill_package
from backend.nova.security import decrypt_secret, encrypt_secret, redact_secrets


@pytest.fixture
def credentials(monkeypatch):
    monkeypatch.setenv("NOVA_API_TOKEN", "test-token")
    monkeypatch.setenv("NOVA_SECRET_KEY", Fernet.generate_key().decode())
    from backend.nova.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
async def test_db(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def override_db():
        async with factory() as session:
            yield session

    main.app.dependency_overrides[get_db] = override_db
    yield factory
    main.app.dependency_overrides.clear()
    await engine.dispose()


@pytest.mark.asyncio
async def test_api_auth_and_project_data_lifecycle(credentials, test_db):
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        denied = await client.get("/api/projects")
        assert denied.status_code == 401
        response = await client.post(
            "/api/projects",
            headers={"Authorization": "Bearer test-token"},
            json={"name": "NOVA test", "description": "project", "instructions": "Do not store secrets"},
        )
        assert response.status_code == 201
        project_id = response.json()["id"]
        note = await client.post(
            f"/api/projects/{project_id}/notes",
            headers={"Authorization": "Bearer test-token"},
            json={"title": "Architecture", "content": "FastAPI and SQLite"},
        )
        assert note.status_code == 201
        assert (await client.get(f"/api/projects/{project_id}/notes", headers={"Authorization": "Bearer test-token"})).json()[0]["title"] == "Architecture"
        conversation = await client.post(
            "/api/conversations",
            headers={"Authorization": "Bearer test-token"},
            json={"title": "Design discussion", "project_id": project_id},
        )
        assert conversation.status_code == 201
        assert (await client.get(f"/api/conversations/{conversation.json()['id']}/messages", headers={"Authorization": "Bearer test-token"})).json() == []
        assert (await client.get(f"/api/conversations?project_id={project_id}", headers={"Authorization": "Bearer test-token"})).json()[0]["id"] == conversation.json()["id"]
        deleted = await client.delete(f"/api/projects/{project_id}", headers={"Authorization": "Bearer test-token"})
        assert deleted.status_code == 204
        async with test_db() as db:
            assert await db.get(ProjectNote, note.json()["id"]) is None


def test_secret_encryption_and_plugin_validation(credentials):
    secret = "provider-key-never-returned"
    encrypted = encrypt_secret(secret)
    assert encrypted != secret
    assert decrypt_secret(encrypted) == secret
    fake_github_token = "ghp_" + "x" * 24
    redacted = redact_secrets(f"token={fake_github_token}")
    assert fake_github_token not in redacted
    assert "[REDACTED_SECRET]" in redacted
    event_data = agent._redact_event_data(
        {"access_token": "plain-token-value", "input_tokens": 12, "nested": {"api_key": "plain-key-value"}}
    )
    assert event_data == {
        "access_token": "[REDACTED_SECRET]",
        "input_tokens": 12,
        "nested": {"api_key": "[REDACTED_SECRET]"},
    }

    manifest = {"name": "valid-plugin", "version": "1.0.0", "description": "A test plugin"}
    assert validate_manifest(manifest)["name"] == "valid-plugin"
    with pytest.raises(ValueError):
        validate_manifest({**manifest, "skills": "../outside"})
    with pytest.raises(ValueError):
        validate_manifest({**manifest, "name": "../unsafe"})
    with pytest.raises(ValueError):
        validate_skill_package([{"name": "../unsafe", "instructions": "must not install"}])
    assert len(discover_skills()) >= 8
    assert any(item["manifest"]["name"] == "github-development" for item in discover_bundled_plugins())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "model", "response_body"),
    [
        ("openai", "test-model", {"choices": [{"message": {"content": "OK"}}], "usage": {"prompt_tokens": 2, "completion_tokens": 1}}),
        ("groq", "test-model", {"choices": [{"message": {"content": "OK"}}], "usage": {"prompt_tokens": 2, "completion_tokens": 1}}),
        ("anthropic", "test-model", {"content": [{"type": "text", "text": "OK"}], "usage": {"input_tokens": 2, "output_tokens": 1}}),
        ("gemini", "test-model", {"candidates": [{"content": {"parts": [{"text": "OK"}]}}], "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1}}),
        ("openai-compatible", "test-model", {"choices": [{"message": {"content": "OK"}}], "usage": {"prompt_tokens": 2, "completion_tokens": 1}}),
    ],
)
async def test_provider_adapters(credentials, monkeypatch, kind, model, response_body):
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, *args, **kwargs):
            return httpx.Response(200, json=response_body)

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    result = await providers.complete(kind, "key", model, "", "system", "prompt")
    assert result == ("OK", 2, 1)


@pytest.mark.asyncio
async def test_groq_native_tool_call_request(credentials, monkeypatch):
    observed = {}

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, url, headers, json):
            observed.update(url=url, headers=headers, payload=json)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "function": {"name": "nova_tool_0", "arguments": '{"query":"NOVA"}'},
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
                },
            )

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    tools = [{"type": "function", "function": {"name": "nova_tool_0", "parameters": {"type": "object"}}}]
    response = await providers.complete_with_tools("groq", "secret", "llama-test", "", "system", "prompt", tools)
    assert response == ("", 7, 3, [{"id": "call_1", "name": "nova_tool_0", "arguments": {"query": "NOVA"}}])
    assert observed["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert observed["headers"]["Authorization"] == "Bearer secret"
    assert observed["payload"]["tools"] == tools
    assert observed["payload"]["tool_choice"] == "auto"


@pytest.mark.asyncio
async def test_requests_without_tools_explicitly_disable_tool_choice(credentials, monkeypatch):
    observed = []

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, url, headers, json):
            observed.append(json)
            return httpx.Response(200, json={"choices": [{"message": {"content": "Text only."}}]})

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    assert await providers.complete("groq", "key", "model", "", "system", "prompt") == ("Text only.", 0, 0)
    assert observed[0]["tool_choice"] == "none"
    assert "tools" not in observed[0]

    await providers.complete_with_tools("groq", "key", "model", "", "system", "prompt", [])
    assert observed[1]["tool_choice"] == "none"
    assert "tools" not in observed[1]


@pytest.mark.asyncio
async def test_disabled_tool_request_rejects_tool_call_history(credentials, monkeypatch):
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, *args, **kwargs):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "commentary", "arguments": "{}"},
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    with pytest.raises(providers.ProviderError, match="when no tools were included"):
        await providers.complete("groq", "key", "model", "", "system", "prompt")

    class RejectClient(FakeClient):
        async def post(self, *args, **kwargs):
            pytest.fail("Invalid tool-call history must be rejected before making a provider request")

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: RejectClient())
    messages = [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "fn", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{}"},
    ]
    with pytest.raises(providers.ProviderError, match="unsupported tool call"):
        await providers.complete("groq", "key", "model", "", "system", "prompt", messages=messages)


@pytest.mark.asyncio
async def test_native_tool_call_rejects_malformed_arguments(credentials, monkeypatch):
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, *args, **kwargs):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "tool_calls": [
                                    {"id": "call_bad", "function": {"name": "allowed", "arguments": "[]"}}
                                ]
                            }
                        }
                    ]
                },
            )

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    tools = [{"type": "function", "function": {"name": "allowed", "parameters": {"type": "object"}}}]
    with pytest.raises(providers.ProviderError, match="invalid native tool-call arguments"):
        await providers.complete_with_tools("groq", "key", "model", "", "system", "prompt", tools)


@pytest.mark.asyncio
async def test_unknown_groq_tool_call_is_rejected(credentials, monkeypatch):
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, *args, **kwargs):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "tool_calls": [
                                    {
                                        "id": "call_unknown",
                                        "type": "function",
                                        "function": {"name": "commentary", "arguments": "{}"},
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    tools = [{"type": "function", "function": {"name": "nova_tool_0", "parameters": {"type": "object"}}}]
    with pytest.raises(providers.ProviderError, match="unsupported tool call 'commentary'"):
        await providers.complete_with_tools("groq", "key", "model", "", "system", "prompt", tools)


@pytest.mark.asyncio
async def test_commentary_channel_is_text_not_a_tool(credentials, monkeypatch):
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, *args, **kwargs):
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "channel": "commentary", "content": "Planning safely."}}]},
            )

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    tools = [{"type": "function", "function": {"name": "nova_tool_0", "parameters": {"type": "object"}}}]
    assert await providers.complete_with_tools("groq", "key", "model", "", "system", "prompt", tools) == (
        "Planning safely.",
        0,
        0,
        [],
    )


@pytest.mark.asyncio
async def test_provider_errors_explain_key_model_and_rate_limit(credentials, monkeypatch):
    class FakeClient:
        def __init__(self, status):
            self.status = status

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, *args, **kwargs):
            return httpx.Response(self.status, json={"error": {"message": "provider detail"}})

    for status, expected in (
        (401, "API key is invalid"),
        (404, "model is unavailable or not accessible"),
        (429, "rate limit exceeded"),
    ):
        monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient(status))
        with pytest.raises(providers.ProviderError, match=expected):
            await providers.complete("groq", "key", "model", "", "system", "prompt")


@pytest.mark.asyncio
async def test_groq_compacts_old_history_without_truncating_the_current_task(credentials, monkeypatch):
    observed = {}

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, url, headers, json):
            observed["payload"] = json
            return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    messages = [
        {"role": "system", "content": "Keep these planner instructions intact."},
        *[
            {"role": "user" if index % 2 == 0 else "assistant", "content": f"old-{index} " + "x" * 15000}
            for index in range(20)
        ],
        {"role": "user", "content": "CURRENT ESSENTIAL TASK: preserve all these instructions"},
    ]
    await providers.complete("groq", "key", "model", "", "system", "prompt", messages=messages)
    submitted = observed["payload"]["messages"]
    assert len(submitted) == 3
    assert submitted[0]["content"] == "Keep these planner instructions intact."
    assert "Earlier conversation summary" in submitted[1]["content"]
    assert "CURRENT ESSENTIAL TASK: preserve all these instructions" in submitted[-1]["content"]


@pytest.mark.asyncio
async def test_tool_definitions_are_deduplicated_and_oversized_ones_are_rejected(credentials, monkeypatch):
    observed = {}

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, url, headers, json):
            observed["payload"] = json
            return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    definition = {
        "type": "function",
        "function": {"name": "read_file", "description": "Read a file", "parameters": {"type": "object"}},
    }
    await providers.complete_with_tools("groq", "key", "model", "", "system", "prompt", [definition, definition])
    assert observed["payload"]["tools"] == [definition]

    oversized = {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "x" * providers.MAX_PROVIDER_REQUEST_BYTES,
            "parameters": {"type": "object"},
        },
    }

    class NoRequestClient(FakeClient):
        async def post(self, *args, **kwargs):
            pytest.fail("Oversized definitions must fail before contacting the provider")

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: NoRequestClient())
    with pytest.raises(providers.ProviderError, match="request remains too large") as error:
        await providers.complete_with_tools("groq", "key", "model", "", "system", "prompt", [oversized])
    assert error.value.classification == "request_too_large"


def test_large_tool_results_are_bounded_with_a_diagnostic():
    bounded = agent._limited_tool_result({"content": "begin-" + "x" * 20000 + "-end"})
    assert bounded["truncated"] is True
    assert bounded["original_chars"] > 20000
    assert bounded["preview"].startswith('{"content": "begin-')
    assert bounded["preview"].endswith('-end"}')


@pytest.mark.asyncio
async def test_provider_413_is_classified_as_permanent_request_size_failure(credentials, monkeypatch):
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, *args, **kwargs):
            return httpx.Response(413, json={"error": {"message": "payload too large"}})

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    with pytest.raises(providers.ProviderError, match="request payload is too large") as error:
        await providers.complete("groq", "key", "model", "", "system", "prompt")
    assert error.value.status_code == 413
    assert error.value.classification == "request_too_large"


@pytest.mark.asyncio
async def test_provider_429_parses_retry_after_and_token_limit_headers(credentials, monkeypatch):
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, *args, **kwargs):
            return httpx.Response(
                429,
                json={"error": {"message": "rate limit"}},
                headers={"Retry-After": "3", "x-ratelimit-remaining-tokens": "0"},
            )

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    with pytest.raises(providers.ProviderError, match="token rate limit exceeded.*retry after 3 seconds") as error:
        await providers.complete("groq", "key", "model", "", "system", "prompt")
    assert error.value.retry_after_seconds == 3
    assert error.value.rate_limit_kind == "token"
    assert error.value.classification == "token_rate_limit"


@pytest.mark.asyncio
async def test_groq_model_discovery_uses_authenticated_models_endpoint(credentials, monkeypatch):
    observed = {}

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def get(self, url, headers):
            observed.update(url=url, headers=headers)
            return httpx.Response(200, json={"data": [{"id": "model-a"}, {"id": "model-b"}]})

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    assert await providers.list_models("groq", "key") == ["model-a", "model-b"]
    assert observed == {
        "url": "https://api.groq.com/openai/v1/models",
        "headers": {"Authorization": "Bearer key"},
    }


@pytest.mark.asyncio
async def test_anthropic_native_tool_call_request(credentials, monkeypatch):
    observed = {}

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, url, headers, json):
            observed.update(url=url, headers=headers, payload=json)
            return httpx.Response(
                200,
                json={
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "lookup",
                            "input": {"query": "NOVA"},
                        }
                    ],
                    "usage": {"input_tokens": 4, "output_tokens": 2},
                },
            )

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Find a record",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
        }
    ]
    response = await providers.complete_with_tools("anthropic", "secret", "claude-test", "", "system", "prompt", tools)
    assert response == ("", 4, 2, [{"id": "toolu_1", "name": "lookup", "arguments": {"query": "NOVA"}}])
    assert observed["url"] == "https://api.anthropic.com/v1/messages"
    assert observed["headers"]["x-api-key"] == "secret"
    assert observed["payload"]["tools"] == [
        {
            "name": "lookup",
            "description": "Find a record",
            "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
        }
    ]
    assert observed["payload"]["tool_choice"] == {"type": "auto"}


@pytest.mark.asyncio
async def test_gemini_native_tool_call_request(credentials, monkeypatch):
    observed = {}

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, url, params, json):
            observed.update(url=url, params=params, payload=json)
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "functionCall": {
                                            "name": "lookup",
                                            "args": {"query": "NOVA"},
                                        }
                                    }
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2},
                },
            )

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Find a record",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
        }
    ]
    response = await providers.complete_with_tools("gemini", "secret", "models/gemini-test", "", "system", "prompt", tools)
    assert response == (
        "",
        4,
        2,
        [{"id": "gemini-call-1", "name": "lookup", "arguments": {"query": "NOVA"}}],
    )
    assert observed["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
    assert observed["params"] == {"key": "secret"}
    assert observed["payload"]["tools"] == [
        {
            "functionDeclarations": [
                {
                    "name": "lookup",
                    "description": "Find a record",
                    "parameters": {"type": "OBJECT", "properties": {"query": {"type": "STRING"}}},
                }
            ]
        }
    ]
    assert observed["payload"]["toolConfig"] == {"functionCallingConfig": {"mode": "AUTO"}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "response_body"),
    [
        ("anthropic", {"content": [{"type": "text", "text": "Text-only response"}], "usage": {}}),
        ("gemini", {"candidates": [{"content": {"parts": [{"text": "Text-only response"}]}}], "usageMetadata": {}}),
    ],
)
async def test_anthropic_and_gemini_text_only_request_formats(credentials, monkeypatch, kind, response_body):
    observed = {}

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, url, **kwargs):
            observed.update(url=url, **kwargs)
            return httpx.Response(200, json=response_body)

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    messages = [
        {"role": "system", "content": "history system"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "second"},
    ]
    assert await providers.complete(kind, "key", "selected-model", "", "system", "prompt", messages) == (
        "Text-only response",
        0,
        0,
    )
    assert "tools" not in observed["json"]
    if kind == "anthropic":
        assert observed["url"] == "https://api.anthropic.com/v1/messages"
        assert observed["headers"] == {"x-api-key": "key", "anthropic-version": "2023-06-01"}
        assert observed["json"]["system"] == "system"
        assert observed["json"]["messages"] == [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "second"},
        ]
    else:
        assert observed["url"] == "https://generativelanguage.googleapis.com/v1beta/models/selected-model:generateContent"
        assert observed["params"] == {"key": "key"}
        assert observed["json"]["systemInstruction"] == {"parts": [{"text": "system"}]}
        assert observed["json"]["contents"] == [
            {"role": "user", "parts": [{"text": "first"}]},
            {"role": "model", "parts": [{"text": "second"}]},
        ]


@pytest.mark.asyncio
async def test_gemini_404_reports_unavailable_model(credentials, monkeypatch):
    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, *args, **kwargs):
            return httpx.Response(404, json={"error": {"message": "model not found"}})

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    with pytest.raises(providers.ProviderError, match="model is unavailable or not accessible") as error:
        await providers.complete("gemini", "key", "retired-model", "", "system", "prompt")
    assert error.value.status_code == 404


@pytest.mark.asyncio
async def test_native_model_discovery_for_anthropic_and_gemini(credentials, monkeypatch):
    observed = []

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def get(self, url, **kwargs):
            observed.append((url, kwargs))
            if "anthropic.com" in url:
                return httpx.Response(200, json={"data": [{"id": "claude-live"}], "has_more": False})
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "models/gemini-live", "supportedGenerationMethods": ["generateContent"]},
                        {"name": "models/embed-only", "supportedGenerationMethods": ["embedContent"]},
                    ]
                },
            )

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    assert await providers.list_models("anthropic", "anthropic-secret") == ["claude-live"]
    assert await providers.list_models("gemini", "gemini-secret") == ["gemini-live"]
    assert observed[0] == (
        "https://api.anthropic.com/v1/models",
        {
            "headers": {"x-api-key": "anthropic-secret", "anthropic-version": "2023-06-01"},
            "params": {"limit": 1000},
        },
    )
    assert observed[1] == (
        "https://generativelanguage.googleapis.com/v1beta/models",
        {"params": {"key": "gemini-secret", "pageSize": 1000}},
    )


@pytest.mark.asyncio
async def test_agent_plans_executes_logs_and_summarizes(credentials, test_db, monkeypatch):
    async with test_db() as db:
        project = Project(name="Agent project", instructions="Save a note")
        provider = ProviderConfig(
            name="test provider",
            kind="openai",
            model="test-model",
            base_url="",
            encrypted_api_key=encrypt_secret("key"),
        )
        db.add_all([project, provider])
        await db.commit()
        task = Task(project_id=project.id, instruction="Save context and document it", provider_id=provider.id)
        db.add(task)
        await db.commit()
        task_id, project_id = task.id, project.id

    monkeypatch.setattr(agent, "SessionLocal", test_db)
    specialist_requests = []

    async def fake_complete(kind, api_key, model, base_url, system, prompt):
        if "You are NOVA," in system:
            response = {
                "plan": [
                    {"title": "Save project information", "tool": "project.save_note", "arguments": {"title": "Scope", "content": "Initial project context"}, "reason": "Keep context"},
                    {"title": "Research the result", "agent": "research", "tool": None, "arguments": {}, "reason": "Verify context"},
                    {"title": "Document the result", "agent": "documentation", "tool": None, "arguments": {}, "reason": "Summarize evidence"},
                ]
            }
        elif "Documentation Agent" in system:
            specialist_requests.append((system, prompt))
            response = "The note was saved; document this verified result."
        elif "Research Agent" in system:
            specialist_requests.append((system, prompt))
            response = "Research confirmed the saved note."
        else:
            response = "Verified: the project note was saved and documentation analysis completed."
        return json.dumps(response) if isinstance(response, dict) else response, 3, 2

    monkeypatch.setattr(agent, "complete", fake_complete)

    async def fake_complete_with_tools(kind, api_key, model, base_url, system, prompt, tools, messages=None):
        response, input_tokens, output_tokens = await fake_complete(kind, api_key, model, base_url, system, prompt)
        return response, input_tokens, output_tokens, []

    monkeypatch.setattr(agent, "complete_with_tools", fake_complete_with_tools)
    await agent.execute_task(task_id)
    async with test_db() as db:
        saved = await db.get(Task, task_id)
        assert saved.status == "completed"
        assert "Verified" in saved.result
        assert saved.input_tokens == 12
        notes = list((await db.scalars(__import__("sqlalchemy").select(ProjectNote).where(ProjectNote.project_id == project_id))).all())
        events = list((await db.scalars(__import__("sqlalchemy").select(main.TaskEvent).where(main.TaskEvent.task_id == task_id))).all())
        assert len(notes) == 1
        assert any(event.kind == "tool_result" for event in events)
        assert len([event for event in events if event.kind == "agent_result"]) == 2
        assert specialist_requests[0][0].startswith("You are NOVA's Research Agent.")
        assert specialist_requests[1][0].startswith("You are NOVA's Documentation Agent.")


@pytest.mark.asyncio
async def test_agent_routes_native_tool_calls_through_allowlist(credentials, test_db, monkeypatch):
    async with test_db() as db:
        project = Project(name="Native tool project")
        conversation = Conversation(title="Existing context", project_id=project.id)
        provider = ProviderConfig(
            name="Groq",
            kind="groq",
            model="llama-test",
            base_url="",
            encrypted_api_key=encrypt_secret("key"),
        )
        db.add_all([project, conversation, provider])
        await db.commit()
        db.add_all(
            [
                ConversationMessage(conversation_id=conversation.id, role="user", content="Earlier user request"),
                ConversationMessage(conversation_id=conversation.id, role="assistant", content="Earlier assistant reply"),
            ]
        )
        task = Task(
            project_id=project.id,
            conversation_id=conversation.id,
            instruction="Save project context",
            provider_id=provider.id,
        )
        db.add(task)
        await db.commit()
        task_id, project_id = task.id, project.id

    monkeypatch.setattr(agent, "SessionLocal", test_db)
    observed = {}

    async def fake_complete_with_tools(kind, api_key, model, base_url, system, prompt, tools, messages=None):
        assert kind == "groq"
        observed["tools"] = tools
        observed["planner_messages"] = messages
        return "", 4, 2, [
            {
                "id": "call_1",
                "name": tools[0]["function"]["name"],
                "arguments": {"title": "Scope", "content": "Saved through native calling"},
            }
        ]

    async def fake_complete(kind, api_key, model, base_url, system, prompt, messages=None):
        if messages:
            observed["summary_messages"] = messages
        return "The project note was saved successfully.", 3, 1

    monkeypatch.setattr(agent, "complete_with_tools", fake_complete_with_tools)
    monkeypatch.setattr(agent, "complete", fake_complete)
    await agent.execute_task(task_id)
    async with test_db() as db:
        task = await db.get(Task, task_id)
        note = await db.scalar(
            __import__("sqlalchemy").select(ProjectNote).where(ProjectNote.project_id == project_id)
        )
        assert task.status == "completed"
        assert note and note.content == "Saved through native calling"
        assert observed["tools"][0]["function"]["name"] == "nova_tool_0"
        assert observed["tools"][0]["function"]["parameters"]["required"] == ["title", "content"]
        assert observed["planner_messages"][0]["role"] == "system"
        assert [message["role"] for message in observed["planner_messages"]] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
        assert observed["planner_messages"][1]["content"] == "Earlier user request"
        planner_context = json.loads(observed["planner_messages"][-1]["content"])
        assert "available_tools" not in planner_context
        assert "project.save_note" in planner_context["registered_tool_names"]
        assert "github-development" not in planner_context["registered_tool_names"]
        summary_evidence = json.loads(observed["summary_messages"][1]["content"])
        trace = summary_evidence["tool_execution_trace"][0]
        assert trace["tool_call_id"] == "call_1"
        assert trace["name"] == "nova_tool_0"
        assert trace["arguments"] == {"title": "Scope", "content": "Saved through native calling"}
        assert trace["result"]["title"] == "Scope" and trace["result"]["saved"] is True


@pytest.mark.asyncio
async def test_provider_retries_are_bounded_and_do_not_retry_payload_errors(credentials, test_db, monkeypatch):
    async with test_db() as db:
        provider = ProviderConfig(
            name="Groq",
            kind="groq",
            model="available-model",
            encrypted_api_key=encrypt_secret("key"),
        )
        db.add(provider)
        await db.commit()
        task = Task(instruction="Retry safely", provider_id=provider.id)
        db.add(task)
        await db.commit()
        task_id, provider_id = task.id, provider.id

    calls = []
    delays = []

    async def rate_limited(*args, **kwargs):
        calls.append(1)
        raise providers.ProviderError(
            "Groq request rate limit exceeded (HTTP 429); retry after 2 seconds",
            status_code=429,
            classification="request_rate_limit",
            retry_after_seconds=1.5,
            rate_limit_kind="request",
        )

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(agent, "complete", rate_limited)
    monkeypatch.setattr(agent.asyncio, "sleep", fake_sleep)
    async with test_db() as db:
        task = await db.get(Task, task_id)
        provider = await db.get(ProviderConfig, provider_id)
        with pytest.raises(providers.ProviderError, match="rate limit"):
            await agent._invoke_internal(
                db, agent.ProviderRoute(provider, None), task, "planner", "instructions", "request"
            )
        retry_events = list(
            (
                await db.scalars(
                    __import__("sqlalchemy").select(main.TaskEvent).where(
                        main.TaskEvent.task_id == task_id, main.TaskEvent.kind == "provider_retry"
                    )
                )
            ).all()
        )
    assert len(calls) == 3
    assert delays == [1.5, 1.5]
    assert len(retry_events) == 2
    assert all(event.data["rate_limit_kind"] == "request" for event in retry_events)

    calls.clear()

    async def too_large(*args, **kwargs):
        calls.append(1)
        raise providers.ProviderError(
            "Groq request payload is too large (HTTP 413)",
            status_code=413,
            classification="request_too_large",
        )

    monkeypatch.setattr(agent, "complete", too_large)
    async with test_db() as db:
        task = await db.get(Task, task_id)
        provider = await db.get(ProviderConfig, provider_id)
        with pytest.raises(providers.ProviderError, match="payload is too large"):
            await agent._invoke_internal(
                db, agent.ProviderRoute(provider, None), task, "planner", "instructions", "request"
            )
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_planner_cannot_execute_an_unregistered_skill_name(credentials, test_db, monkeypatch):
    async with test_db() as db:
        provider = ProviderConfig(
            name="Groq",
            kind="groq",
            model="available-model",
            encrypted_api_key=encrypt_secret("key"),
        )
        db.add(provider)
        await db.commit()
        task = Task(instruction="Use GitHub development", provider_id=provider.id)
        db.add(task)
        await db.commit()
        task_id = task.id

    monkeypatch.setattr(agent, "SessionLocal", test_db)
    observed = {}

    async def fake_complete_with_tools(kind, api_key, model, base_url, system, prompt, tools, messages=None):
        observed["system"] = system
        observed["tools"] = tools
        return (
            json.dumps(
                {
                    "plan": [
                        {
                            "title": "Use the bundled GitHub skill as a tool",
                            "tool": "github-development",
                            "arguments": {},
                        }
                    ]
                }
            ),
            1,
            1,
            [],
        )

    monkeypatch.setattr(agent, "complete_with_tools", fake_complete_with_tools)
    await agent.execute_task(task_id)
    async with test_db() as db:
        task = await db.get(Task, task_id)
        assert task.status == "failed"
        assert "Planner requested unregistered tool 'github-development'" in task.error
        assert "registered tools are:" in task.error
    assert "github.repositories" in observed["system"]
    assert "github-development is not an executable tool" in observed["system"]
    assert all(definition["function"]["name"] != "github-development" for definition in observed["tools"])


@pytest.mark.asyncio
async def test_registered_github_read_tool_remains_available_and_read_only(credentials, test_db, monkeypatch):
    encrypted_token = encrypt_secret("github-token")
    async with test_db() as db:
        connection = GitHubConnection(
            login="test-user",
            encrypted_token=encrypted_token,
        )
        task = Task(instruction="Read a repository file")
        db.add_all([connection, task])
        await db.commit()
        task_id = task.id

    observed = {}

    async def fake_github_request(token, method, path):
        observed.update(token=token, method=method, path=path)
        return {
            "type": "file",
            "content": base64.b64encode(b"repository contents").decode("ascii"),
        }

    monkeypatch.setattr(agent, "github_request", fake_github_request)
    async with test_db() as db:
        task = await db.get(Task, task_id)
        tools = await agent._available_tools(db)
        assert "github.read_file" in {tool["name"] for tool in tools}
        assert "github-development" not in {tool["name"] for tool in tools}
        result = await agent._run_tool(
            db, task, "github.read_file", {"owner": "octo", "repo": "project", "path": "README.md"}
        )
    assert result == {"path": "README.md", "content": "repository contents", "untrusted": True}
    assert observed == {
        "token": encrypted_token,
        "method": "GET",
        "path": "/repos/octo/project/contents/README.md",
    }


@pytest.mark.asyncio
async def test_groq_tool_validation_error_uses_validated_json_planner(credentials, test_db, monkeypatch):
    async with test_db() as db:
        project = Project(name="Fallback project")
        provider = ProviderConfig(
            name="Groq",
            kind="groq",
            model="available-model",
            base_url="",
            encrypted_api_key=encrypt_secret("key"),
        )
        db.add_all([project, provider])
        await db.commit()
        task = Task(project_id=project.id, instruction="Save a note", provider_id=provider.id)
        db.add(task)
        await db.commit()
        task_id, project_id = task.id, project.id

    monkeypatch.setattr(agent, "SessionLocal", test_db)
    calls = []

    async def reject_native_tools(*args, **kwargs):
        calls.append(("native_tools", args[0], args[2]))
        raise providers.ProviderError(
            "Groq rejected native tools (HTTP 400): invalid tool schema",
            status_code=400,
        )

    async def fake_complete(kind, api_key, model, base_url, system, prompt):
        calls.append(("text", kind, model))
        if "You are NOVA," in system:
            return (
                json.dumps(
                    {
                        "plan": [
                            {
                                "title": "Save note",
                                "tool": "project.save_note",
                                "arguments": {"title": "Fallback", "content": "Validated JSON plan"},
                            }
                        ]
                    }
                ),
                2,
                1,
            )
        return "The note was saved successfully.", 2, 1

    monkeypatch.setattr(agent, "complete_with_tools", reject_native_tools)
    monkeypatch.setattr(agent, "complete", fake_complete)
    await agent.execute_task(task_id)
    async with test_db() as db:
        saved = await db.get(Task, task_id)
        note = await db.scalar(
            __import__("sqlalchemy").select(ProjectNote).where(ProjectNote.project_id == project_id)
        )
        events = list(
            (
                await db.scalars(
                    __import__("sqlalchemy").select(main.TaskEvent).where(main.TaskEvent.task_id == task_id)
                )
            ).all()
        )
        assert saved.status == "completed"
        assert saved.model_id == "available-model"
        assert note and note.content == "Validated JSON plan"
        planner_fallbacks = [event for event in events if event.kind == "provider_fallback"]
        assert len(planner_fallbacks) == 1
        assert planner_fallbacks[0].data["fallback_type"] == "json_planner"
        assert planner_fallbacks[0].data["model_id"] == "available-model"
    assert calls == [
        ("native_tools", "groq", "available-model"),
        ("text", "groq", "available-model"),
        ("text", "groq", "available-model"),
    ]


@pytest.mark.asyncio
async def test_groq_tool_choice_none_failure_is_reported_not_skipped(credentials, test_db, monkeypatch):
    async with test_db() as db:
        provider = ProviderConfig(
            name="Groq",
            kind="groq",
            model="available-model",
            base_url="",
            encrypted_api_key=encrypt_secret("key"),
        )
        db.add(provider)
        await db.commit()
        task = Task(instruction="Document a change", provider_id=provider.id)
        db.add(task)
        await db.commit()
        task_id = task.id

    monkeypatch.setattr(agent, "SessionLocal", test_db)
    observed = []
    json_module = json

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, url, headers, json):
            observed.append(json)
            if json.get("tools"):
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": json_module.dumps(
                                        {
                                            "plan": [
                                                {
                                                    "title": "Document the change",
                                                    "agent": "documentation",
                                                    "tool": None,
                                                    "arguments": {},
                                                }
                                            ]
                                        }
                                    )
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Tool choice is none, but model called a tool api_key=provider-secret"
                    }
                },
            )

    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    await agent.execute_task(task_id)

    async with test_db() as db:
        task = await db.get(Task, task_id)
        events = list(
            (
                await db.scalars(
                    __import__("sqlalchemy").select(main.TaskEvent).where(main.TaskEvent.task_id == task_id)
                )
            ).all()
        )
        assert task.status == "failed"
        assert "Groq rejected the request (HTTP 400)" in task.error
        assert "Tool choice is none, but model called a tool" in task.error
        assert "provider-secret" not in task.error
        assert any(event.kind == "error" for event in events)
        assert not any(event.kind == "agent_result" for event in events)

    assert len(observed) == 2
    assert observed[0]["tool_choice"] == "auto" and "tools" in observed[0]
    assert observed[1]["tool_choice"] == "none" and "tools" not in observed[1]


@pytest.mark.asyncio
async def test_ai_workspace_task_uses_isolated_planner_and_agent_tool_config(credentials, test_db, monkeypatch):
    async with test_db() as db:
        project = Project(name="Workspace project")
        provider = ProviderConfig(
            name="Groq",
            kind="groq",
            model="available-model",
            base_url="",
            encrypted_api_key=encrypt_secret("key"),
        )
        db.add_all([project, provider])
        await db.commit()
        project_id, provider_id = project.id, provider.id

    monkeypatch.setattr(agent, "SessionLocal", test_db)
    tasks = []

    def run_task(task_id):
        tasks.append(asyncio.create_task(agent.execute_task(task_id)))

    monkeypatch.setattr(main, "start_task", run_task)
    requests = []
    plan = {
        "plan": [
            {
                "title": "Save workspace note",
                "tool": "project.save_note",
                "arguments": {"title": "Workspace", "content": "Tool output recorded."},
            },
            {"title": "Document the result", "agent": "documentation", "tool": None, "arguments": {}},
        ]
    }

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, url, headers, json):
            requests.append(json)
            if json.get("tools"):
                return httpx.Response(200, json={"choices": [{"message": {"content": json_module.dumps(plan)}}]})
            if "Documentation Agent" in json["messages"][0]["content"]:
                text = "Documentation agent confirmed the note."
            else:
                text = "Workspace task completed using recorded evidence."
            return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

    json_module = json
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(providers.httpx, "AsyncClient", lambda **kwargs: FakeClient())
    transport = httpx.ASGITransport(app=main.app)
    async with real_async_client(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/tasks",
            headers={"Authorization": "Bearer test-token"},
            json={
                "instruction": "Save and document a workspace note",
                "project_id": project_id,
                "provider_id": provider_id,
            },
        )
        assert response.status_code == 202
        task_id = response.json()["id"]
        await tasks[0]
        result = await client.get(
            f"/api/tasks/{task_id}",
            headers={"Authorization": "Bearer test-token"},
        )

    assert result.status_code == 200
    assert result.json()["status"] == "completed"
    assert "Workspace task completed" in result.json()["result"]
    assert result.json()["requested_provider_id"] == provider_id
    assert result.json()["provider_id"] == provider_id
    assert result.json()["requested_model_id"] == "available-model"
    assert result.json()["model_id"] == "available-model"
    assert len(requests) == 3
    assert requests[0]["tool_choice"] == "auto" and "tools" in requests[0]
    assert requests[1]["tool_choice"] == "none" and "tools" not in requests[1]
    assert requests[2]["tool_choice"] == "none" and "tools" not in requests[2]
    async with test_db() as db:
        note = await db.scalar(
            __import__("sqlalchemy").select(ProjectNote).where(ProjectNote.project_id == project_id)
        )
        assert note and note.content == "Tool output recorded."


@pytest.mark.asyncio
async def test_provider_fallback_uses_enabled_backup(credentials, test_db, monkeypatch):
    async with test_db() as db:
        primary = ProviderConfig(name="primary", kind="openai", model="p", base_url="", encrypted_api_key=encrypt_secret("primary"))
        fallback = ProviderConfig(name="fallback", kind="anthropic", model="f", base_url="", encrypted_api_key=encrypt_secret("fallback"), is_fallback=True)
        db.add_all([primary, fallback])
        await db.commit()
        task = Task(instruction="use fallback", requested_provider_id=primary.id)
        db.add(task)
        await db.commit()
        task_id = task.id

    calls = []

    async def fail_primary(kind, api_key, model, base_url, system, prompt):
        calls.append(api_key)
        if api_key == "primary":
            raise providers.ProviderError("Provider returned HTTP 401")
        return "backup response", 4, 2

    monkeypatch.setattr(agent, "complete", fail_primary)
    monkeypatch.setattr(agent, "SessionLocal", test_db)
    async with test_db() as db:
        task = await db.get(Task, task_id)
        route = await agent._provider_for_task(db, task)
        response = await agent._invoke(db, route, task, "diagnostic", "system", "prompt")
        assert response == ("backup response", 4, 2, fallback.id, fallback.model)
        assert route.provider.id == fallback.id
        assert task.provider_id == fallback.id
        assert task.model_id == fallback.model
    assert calls == ["primary", "fallback"]


@pytest.mark.asyncio
async def test_provider_selection_is_deterministic_and_explicit(credentials, test_db):
    created = datetime(2025, 1, 1, tzinfo=timezone.utc)
    async with test_db() as db:
        providers_to_add = [
            ProviderConfig(
                id="z-provider",
                name="Later primary",
                kind="openai",
                model="later-model",
                encrypted_api_key=encrypt_secret("later-key"),
                created_at=created + timedelta(days=1),
            ),
            ProviderConfig(
                id="b-provider",
                name="Tied primary B",
                kind="openai",
                model="tied-b-model",
                encrypted_api_key=encrypt_secret("tied-b-key"),
                created_at=created,
            ),
            ProviderConfig(
                id="a-provider",
                name="Tied primary A",
                kind="openai",
                model="tied-a-model",
                encrypted_api_key=encrypt_secret("tied-a-key"),
                created_at=created,
            ),
            ProviderConfig(
                id="fallback-provider",
                name="Fallback",
                kind="gemini",
                model="fallback-model",
                encrypted_api_key=encrypt_secret("fallback-key"),
                is_fallback=True,
                created_at=created - timedelta(days=1),
            ),
            ProviderConfig(
                id="disabled-provider",
                name="Disabled",
                kind="openai",
                model="disabled-model",
                encrypted_api_key=encrypt_secret("disabled-key"),
                enabled=False,
                created_at=created - timedelta(days=2),
            ),
        ]
        db.add_all(providers_to_add)
        default_task = Task(instruction="default")
        explicit_task = Task(instruction="explicit", requested_provider_id="z-provider")
        disabled_task = Task(instruction="disabled", requested_provider_id="disabled-provider")
        missing_task = Task(instruction="missing", requested_provider_id="missing-provider")
        db.add_all([default_task, explicit_task, disabled_task, missing_task])
        await db.commit()

        default_route = await agent._provider_for_task(db, default_task)
        explicit_route = await agent._provider_for_task(db, explicit_task)
        assert default_route.provider.id == "a-provider"
        assert default_route.provider.model == "tied-a-model"
        assert explicit_route.provider.id == "z-provider"
        with pytest.raises(providers.ProviderError, match="requested provider is disabled"):
            await agent._provider_for_task(db, disabled_task)
        with pytest.raises(providers.ProviderError, match="requested provider no longer exists"):
            await agent._provider_for_task(db, missing_task)


@pytest.mark.asyncio
async def test_fallback_is_sticky_across_all_task_stages(credentials, test_db, monkeypatch):
    async with test_db() as db:
        primary = ProviderConfig(
            name="Primary",
            kind="openai",
            model="primary-model",
            encrypted_api_key=encrypt_secret("primary-secret"),
        )
        fallback = ProviderConfig(
            name="Fallback",
            kind="anthropic",
            model="fallback-model",
            encrypted_api_key=encrypt_secret("fallback-secret"),
            is_fallback=True,
        )
        db.add_all([primary, fallback])
        await db.commit()
        task = Task(
            instruction="Research and document a provider route",
            requested_provider_id=primary.id,
        )
        db.add(task)
        await db.commit()
        task_id, primary_id, fallback_id = task.id, primary.id, fallback.id

    monkeypatch.setattr(agent, "SessionLocal", test_db)
    requests = []
    plan = {
        "plan": [
            {"title": "Research evidence", "agent": "research", "tool": None, "arguments": {}},
            {"title": "Document evidence", "agent": "documentation", "tool": None, "arguments": {}},
        ]
    }

    async def fake_complete_with_tools(kind, api_key, model, base_url, system, prompt, tools, messages=None):
        requests.append((kind, model, "native_tools"))
        if kind == "openai":
            raise providers.ProviderError("Provider API key is invalid (HTTP 401)", status_code=401)
        return json.dumps(plan), 5, 2, []

    async def fake_complete(kind, api_key, model, base_url, system, prompt, messages=None):
        requests.append((kind, model, "text"))
        if "Research Agent" in system:
            return "Research evidence verified.", 3, 1
        if "Documentation Agent" in system:
            return "Documentation evidence verified.", 3, 1
        return "Task completed with both agent results.", 4, 2

    monkeypatch.setattr(agent, "complete_with_tools", fake_complete_with_tools)
    monkeypatch.setattr(agent, "complete", fake_complete)
    await agent.execute_task(task_id)

    async with test_db() as db:
        task = await db.get(Task, task_id)
        events = list(
            (
                await db.scalars(
                    __import__("sqlalchemy").select(main.TaskEvent).where(main.TaskEvent.task_id == task_id)
                )
            ).all()
        )
        assert task.status == "completed"
        assert task.requested_provider_id == primary_id
        assert task.requested_model_id == "primary-model"
        assert task.provider_id == fallback_id
        assert task.model_id == "fallback-model"
        assert len([event for event in events if event.kind == "provider_fallback"]) == 1
        assert any(event.kind == "provider_error" and event.data["provider_id"] == primary_id for event in events)
        assert all(
            event.data.get("model_id") == "fallback-model"
            for event in events
            if event.kind in {"planner_result", "agent_result", "summary_result"}
        )
        assert "primary-secret" not in repr(events)
        assert "fallback-secret" not in repr(events)
    assert requests == [
        ("openai", "primary-model", "native_tools"),
        ("anthropic", "fallback-model", "native_tools"),
        ("anthropic", "fallback-model", "text"),
        ("anthropic", "fallback-model", "text"),
        ("anthropic", "fallback-model", "text"),
    ]


@pytest.mark.asyncio
async def test_provider_credentials_are_not_returned(credentials, test_db, monkeypatch):
    async def fake_complete(*_args):
        return "OK", 1, 1

    async def fake_list_models(*_args):
        return ["test"]

    monkeypatch.setattr(main, "complete", fake_complete)
    monkeypatch.setattr(main, "list_models", fake_list_models)
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        headers = {"Authorization": "Bearer test-token"}
        response = await client.post(
            "/api/providers",
            headers=headers,
            json={
                "name": "Private provider",
                "kind": "groq",
                "model": "test",
                "api_key": "test-secret-value",
                "base_url": "https://provider.test/v1?api_key=embedded-url-secret",
            },
        )
        assert response.status_code == 201
        assert "test-secret-value" not in response.text
        assert "embedded-url-secret" not in response.text
        provider_id = response.json()["id"]
        connection = await client.post(f"/api/providers/{provider_id}/test", headers=headers)
        assert connection.status_code == 200
        assert connection.json()["connected"] is True
        assert connection.json()["text_generation"] == "passed"
        api_check = await client.post(
            f"/api/providers/{provider_id}/test/connectivity",
            headers=headers,
        )
        assert api_check.status_code == 200
        assert api_check.json() == {
            "connected": True,
            "model_discovery": "passed",
            "available_model_count": 1,
        }
        listing = await client.get("/api/providers", headers=headers)
        assert "test-secret-value" not in listing.text


@pytest.mark.asyncio
async def test_model_settings_discover_and_select_groq_model(credentials, test_db, monkeypatch):
    async with test_db() as db:
        provider = ProviderConfig(
            name="Groq",
            kind="groq",
            model="retired-model",
            base_url="",
            encrypted_api_key=encrypt_secret("provider-secret"),
        )
        db.add(provider)
        await db.commit()
        provider_id = provider.id

    calls = []

    async def fake_list_models(kind, api_key, base_url):
        calls.append((kind, api_key, base_url))
        return ["current-model"]

    monkeypatch.setattr(main, "list_models", fake_list_models)
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        headers = {"Authorization": "Bearer test-token"}
        response = await client.get(f"/api/providers/{provider_id}/models", headers=headers)
        assert response.status_code == 200
        assert response.json() == {"models": ["current-model"]}
        assert "provider-secret" not in response.text
        unavailable = await client.patch(
            f"/api/providers/{provider_id}?model=retired-model",
            headers=headers,
        )
        assert unavailable.status_code == 422
        updated = await client.patch(
            f"/api/providers/{provider_id}?model=current-model",
            headers=headers,
        )
        assert updated.status_code == 200
        assert updated.json()["model"] == "current-model"
        assert updated.json()["model_validation"] == {"status": "verified"}
    assert calls == [("groq", "provider-secret", "")] * 3

    async with test_db() as db:
        task = Task(instruction="use selected model", provider_id=provider_id)
        db.add(task)
        await db.commit()
        selected = await agent._provider_for_task(db, task)
        assert selected.provider.id == provider_id
        assert selected.provider.model == "current-model"
        requested_models = []

        async def fake_complete(kind, api_key, model, base_url, system, prompt):
            requested_models.append(model)
            return "OK", 1, 1

        monkeypatch.setattr(agent, "complete", fake_complete)
        await agent._invoke(db, selected, task, "diagnostic", "system", "prompt")
        assert requested_models == ["current-model"]


@pytest.mark.asyncio
async def test_github_oauth_reads_and_write_approval(credentials, test_db, monkeypatch):
    async with test_db() as db:
        db.add(GitHubConnection(login="nova-user", encrypted_token=encrypt_secret("github-token"), scopes="read:user,repo"))
        await db.commit()

    async def fake_github_request(token, method, path, payload=None):
        assert decrypt_secret(token) == "github-token"
        assert method == "GET" and path.startswith("/user/repos")
        return [{"full_name": "owner/project", "private": False, "description": "Test", "default_branch": "main", "html_url": "https://github.com/owner/project", "permissions": {"push": False}}]

    monkeypatch.setattr(main, "github_request", fake_github_request)
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        headers = {"Authorization": "Bearer test-token"}
        repositories = await client.get("/api/github/repositories", headers=headers)
        assert repositories.status_code == 200
        assert repositories.json()[0]["full_name"] == "owner/project"
        proposal = await client.post(
            "/api/github/proposals",
            headers=headers,
            json={"action": "put_file", "owner": "owner", "repo": "project", "branch": "feature/test", "path": "README.md", "content": "Proposed content"},
        )
        assert proposal.status_code == 201
        assert proposal.json()["requires_approval"] is True
        blocked = await client.post(f"/api/approvals/{proposal.json()['id']}/execute", headers=headers)
        assert blocked.status_code == 428


@pytest.mark.asyncio
async def test_mcp_requires_explicit_confirmation(credentials, test_db):
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/mcp/not-a-server/call",
            headers={"Authorization": "Bearer test-token"},
            json={"tool_name": "unsafe.call", "arguments": {}},
        )
        assert response.status_code == 428


@pytest.mark.asyncio
async def test_mcp_streamable_http_handshake_and_session(credentials, monkeypatch):
    observed = []

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, url, headers, json):
            observed.append((json.get("method"), headers.get("MCP-Session-Id"), headers.get("MCP-Protocol-Version")))
            if json.get("method") == "initialize":
                return httpx.Response(
                    200,
                    json={"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2025-03-26"}},
                    headers={"MCP-Session-Id": "session-123"},
                )
            if json.get("method") == "notifications/initialized":
                return httpx.Response(202)
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 2, "result": {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]}})

    monkeypatch.setattr("backend.nova.mcp_client.httpx.AsyncClient", lambda **kwargs: FakeClient())
    tools, session_id = await discover_tools("http://localhost:8765/mcp")
    assert tools[0]["name"] == "echo"
    assert session_id == "session-123"
    assert observed[1] == ("notifications/initialized", "session-123", "2025-03-26")
    assert observed[2] == ("tools/list", "session-123", "2025-03-26")
    with pytest.raises(ValueError):
        validate_tool_arguments(
            {"type": "object", "properties": {"count": {"type": "integer"}}, "additionalProperties": False},
            {"count": "not-an-integer"},
        )


@pytest.mark.asyncio
async def test_mcp_agent_approval_executes_only_after_confirmation(credentials, test_db, monkeypatch):
    schema = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"], "additionalProperties": False}
    async with test_db() as db:
        server = MCPServer(name="approved-server", url="https://mcp.example.com/mcp", enabled=True, tools_json=[{"name": "echo", "inputSchema": schema}], session_id="session")
        task = Task(instruction="Call echo", status="awaiting_approval")
        conversation = Conversation(title="Test thread")
        db.add_all([conversation, server])
        await db.flush()
        task.conversation_id = conversation.id
        db.add(task)
        await db.flush()
        approval = Approval(
            action="mcp_call",
            target="approved-server:echo",
            payload={"server_id": server.id, "tool_name": "echo", "arguments": {"text": "hello"}},
            task_id=task.id,
        )
        db.add(approval)
        await db.commit()
        approval_id = approval.id

    async def fake_rpc(url, method, params, token=None, session_id=None):
        assert method == "tools/call"
        assert session_id == "session"
        return {"content": [{"type": "text", "text": "hello"}]}

    monkeypatch.setattr(main, "rpc", fake_rpc)
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        headers = {"Authorization": "Bearer test-token"}
        blocked = await client.post(f"/api/approvals/{approval_id}/execute", headers=headers)
        assert blocked.status_code == 428
        approved = await client.post(f"/api/approvals/{approval_id}/execute?confirmed=true", headers=headers)
        assert approved.status_code == 200
        assert approved.json()["status"] == "executed"
        async with test_db() as db:
            task = await db.scalar(__import__("sqlalchemy").select(Task).where(Task.status == "completed"))
            assert task and "Approved MCP tool echo" in task.result
            messages = list((await db.scalars(__import__("sqlalchemy").select(ConversationMessage))).all())
            assert len(messages) == 1


@pytest.mark.asyncio
async def test_schema_migration_adds_provider_route_and_existing_columns(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'legacy.db'}")
    async with engine.begin() as connection:
        for statement in (
            "CREATE TABLE projects (id VARCHAR(36) PRIMARY KEY, name VARCHAR(160) NOT NULL, description TEXT NOT NULL, instructions TEXT NOT NULL, github_repo VARCHAR(300), created_at DATETIME NOT NULL)",
            "CREATE TABLE tasks (id VARCHAR(36) PRIMARY KEY, project_id VARCHAR(36), instruction TEXT NOT NULL, status VARCHAR(24) NOT NULL, plan JSON NOT NULL, result TEXT NOT NULL, error TEXT NOT NULL, provider_id VARCHAR(36), input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL)",
            "CREATE TABLE mcp_servers (id VARCHAR(36) PRIMARY KEY, name VARCHAR(100) NOT NULL UNIQUE, url VARCHAR(1000) NOT NULL, encrypted_token TEXT, enabled BOOLEAN NOT NULL, created_at DATETIME NOT NULL)",
            "CREATE TABLE approvals (id VARCHAR(36) PRIMARY KEY, action VARCHAR(40) NOT NULL, target VARCHAR(500) NOT NULL, payload JSON NOT NULL, status VARCHAR(24) NOT NULL, result JSON NOT NULL, created_at DATETIME NOT NULL)",
            "CREATE TABLE nova_schema_migrations (revision VARCHAR(80) PRIMARY KEY, applied_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP)",
            "INSERT INTO nova_schema_migrations (revision) VALUES ('0001_initial')",
        ):
            await connection.exec_driver_sql(statement)
        await run_migrations(connection)
        tables = await connection.run_sync(lambda sync: set(__import__("sqlalchemy").inspect(sync).get_table_names()))
        assert {"conversations", "conversation_messages"} <= tables
        columns = await connection.run_sync(
            lambda sync: {
                table: {column["name"] for column in __import__("sqlalchemy").inspect(sync).get_columns(table)}
                for table in ("tasks", "mcp_servers", "approvals")
            }
        )
        assert "conversation_id" in columns["tasks"]
        assert {"requested_provider_id", "requested_model_id", "model_id"} <= columns["tasks"]
        assert {"session_id", "tools_json"} <= columns["mcp_servers"]
        assert "task_id" in columns["approvals"]
    await engine.dispose()
