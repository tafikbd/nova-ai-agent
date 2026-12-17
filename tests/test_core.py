import asyncio
import json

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
        ("anthropic", "test-model", {"content": [{"text": "OK"}], "usage": {"input_tokens": 2, "output_tokens": 1}}),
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
        summary_evidence = json.loads(observed["summary_messages"][1]["content"])
        trace = summary_evidence["tool_execution_trace"][0]
        assert trace["tool_call_id"] == "call_1"
        assert trace["name"] == "nova_tool_0"
        assert trace["arguments"] == {"title": "Scope", "content": "Saved through native calling"}
        assert trace["result"]["title"] == "Scope" and trace["result"]["saved"] is True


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

    async def reject_native_tools(*args, **kwargs):
        raise providers.ProviderError(
            "Groq rejected the request (HTTP 400): Tool call validation failed",
            status_code=400,
        )

    async def fake_complete(kind, api_key, model, base_url, system, prompt):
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
        assert note and note.content == "Validated JSON plan"
        assert any(event.kind == "provider_fallback" for event in events)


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
        primary_id = primary.id

    calls = []

    async def fail_primary(kind, api_key, model, base_url, system, prompt):
        calls.append(api_key)
        if api_key == "primary":
            raise providers.ProviderError("Provider returned HTTP 401")
        return "backup response", 4, 2

    monkeypatch.setattr(agent, "complete", fail_primary)
    monkeypatch.setattr(agent, "SessionLocal", test_db)
    async with test_db() as db:
        response = await agent._invoke(db, await db.get(ProviderConfig, primary_id), "system", "prompt")
    assert response == ("backup response", 4, 2, fallback.id)
    assert calls == ["primary", "fallback"]


@pytest.mark.asyncio
async def test_provider_credentials_are_not_returned(credentials, test_db, monkeypatch):
    async def fake_complete(*_args):
        return "OK", 1, 1

    monkeypatch.setattr(main, "complete", fake_complete)
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        headers = {"Authorization": "Bearer test-token"}
        response = await client.post(
            "/api/providers",
            headers=headers,
            json={"name": "Private provider", "kind": "groq", "model": "test", "api_key": "test-secret-value"},
        )
        assert response.status_code == 201
        assert "test-secret-value" not in response.text
        provider_id = response.json()["id"]
        connection = await client.post(f"/api/providers/{provider_id}/test", headers=headers)
        assert connection.status_code == 200
        assert connection.json()["connected"] is True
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
        updated = await client.patch(
            f"/api/providers/{provider_id}?model=current-model",
            headers=headers,
        )
        assert updated.status_code == 200
        assert updated.json()["model"] == "current-model"
    assert calls == [("groq", "provider-secret", "")]

    async with test_db() as db:
        task = Task(instruction="use selected model", provider_id=provider_id)
        db.add(task)
        await db.commit()
        selected = await agent._provider_for_task(db, task)
        assert selected.id == provider_id
        assert selected.model == "current-model"
        requested_models = []

        async def fake_complete(kind, api_key, model, base_url, system, prompt):
            requested_models.append(model)
            return "OK", 1, 1

        monkeypatch.setattr(agent, "complete", fake_complete)
        await agent._invoke(db, selected, "system", "prompt")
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
async def test_schema_migration_adds_conversation_and_mcp_columns(tmp_path):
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
        assert {"session_id", "tools_json"} <= columns["mcp_servers"]
        assert "task_id" in columns["approvals"]
    await engine.dispose()
