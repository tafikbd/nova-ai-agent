import json
import logging
import math
import re
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote

import httpx

from .security import redact_secrets


class ProviderError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        classification: str | None = None,
        retry_after_seconds: float | None = None,
        rate_limit_kind: str | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.classification = classification
        self.retry_after_seconds = retry_after_seconds
        self.rate_limit_kind = rate_limit_kind


OPENAI_COMPATIBLE_KINDS = {"openai", "groq", "openai-compatible"}
NATIVE_TOOL_CALL_KINDS = OPENAI_COMPATIBLE_KINDS | {"anthropic", "gemini"}
MAX_PROVIDER_REQUEST_BYTES = 512 * 1024
MAX_PROVIDER_REQUEST_TOKENS = 64_000
logger = logging.getLogger(__name__)
_request_context: ContextVar[dict] = ContextVar("nova_provider_request_context", default={})


@contextmanager
def provider_request_context(**metadata):
    token = _request_context.set(metadata)
    try:
        yield
    finally:
        _request_context.reset(token)


async def complete(
    kind: str,
    api_key: str,
    model: str,
    base_url: str,
    system: str,
    prompt: str,
    messages: list[dict] | None = None,
) -> tuple[str, int, int]:
    text, input_tokens, output_tokens, _ = await _complete(kind, api_key, model, base_url, system, prompt, messages=messages)
    return text, input_tokens, output_tokens


async def complete_with_tools(
    kind: str,
    api_key: str,
    model: str,
    base_url: str,
    system: str,
    prompt: str,
    tools: list[dict],
    messages: list[dict] | None = None,
) -> tuple[str, int, int, list[dict]]:
    if kind not in NATIVE_TOOL_CALL_KINDS:
        raise ProviderError(f"Native tool calling is not supported for provider {kind}")
    return await _complete(kind, api_key, model, base_url, system, prompt, _deduplicate_tools(tools), messages)


async def list_models(kind: str, api_key: str, base_url: str = "") -> list[str]:
    if kind not in NATIVE_TOOL_CALL_KINDS:
        raise ProviderError(f"Model discovery is not supported for provider {kind}")
    timeout = httpx.Timeout(30, connect=10)
    identifiers = set()
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            if kind in OPENAI_COMPATIBLE_KINDS:
                root = _openai_root(kind, base_url)
                response = await client.get(
                    f"{root}/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                data = _provider_json(response, _openai_provider_name(kind))
                models = data.get("data") if isinstance(data, dict) else None
                if not isinstance(models, list):
                    raise ProviderError("Provider returned an unexpected model-list shape")
                identifiers.update(
                    model["id"]
                    for model in models
                    if isinstance(model, dict) and isinstance(model.get("id"), str) and model["id"].strip()
                )
            elif kind == "anthropic":
                root = _anthropic_root(base_url)
                params = {"limit": 1000}
                last_id = None
                while True:
                    response = await client.get(
                        f"{root}/models",
                        headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                        params=params,
                    )
                    data = _provider_json(response, "Anthropic")
                    models = data.get("data") if isinstance(data, dict) else None
                    if not isinstance(models, list):
                        raise ProviderError("Anthropic returned an unexpected model-list shape")
                    identifiers.update(
                        model["id"]
                        for model in models
                        if isinstance(model, dict) and isinstance(model.get("id"), str) and model["id"].strip()
                    )
                    if not data.get("has_more"):
                        break
                    next_id = data.get("last_id") or (models[-1].get("id") if models else None)
                    if not isinstance(next_id, str) or not next_id or next_id == last_id:
                        raise ProviderError("Anthropic returned an invalid model-list pagination cursor")
                    last_id = next_id
                    params["after_id"] = next_id
            else:
                root = _gemini_root(base_url)
                params = {"key": api_key, "pageSize": 1000}
                page_token = None
                while True:
                    if page_token:
                        params["pageToken"] = page_token
                    response = await client.get(f"{root}/models", params=params)
                    data = _provider_json(response, "Gemini")
                    models = data.get("models") if isinstance(data, dict) else None
                    if not isinstance(models, list):
                        raise ProviderError("Gemini returned an unexpected model-list shape")
                    for model in models:
                        if not isinstance(model, dict) or not isinstance(model.get("name"), str):
                            continue
                        methods = model.get("supportedGenerationMethods")
                        if isinstance(methods, list) and "generateContent" in methods:
                            identifiers.add(model["name"].removeprefix("models/"))
                    next_token = data.get("nextPageToken")
                    if not next_token:
                        break
                    if not isinstance(next_token, str) or next_token == page_token:
                        raise ProviderError("Gemini returned an invalid model-list pagination token")
                    page_token = next_token
        except httpx.TimeoutException as exc:
            raise ProviderError("Provider model-list request timed out") from exc
        except httpx.RequestError as exc:
            raise ProviderError(f"Could not connect to provider: {exc.__class__.__name__}") from exc
    if not identifiers:
        raise ProviderError("Provider did not return any available models")
    return sorted(identifiers)


async def _complete(
    kind: str,
    api_key: str,
    model: str,
    base_url: str,
    system: str,
    prompt: str,
    tools: list[dict] | None = None,
    messages: list[dict] | None = None,
) -> tuple[str, int, int, list[dict]]:
    timeout = httpx.Timeout(90, connect=15)
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            if kind in OPENAI_COMPATIBLE_KINDS:
                root = _openai_root(kind, base_url)
                request_messages = messages if messages is not None else [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ]
                submitted_tools = tools or []
                request_messages = _fit_openai_messages(request_messages, submitted_tools, model)
                _validate_messages(request_messages, submitted_tools)
                payload = {
                    "model": model,
                    "messages": request_messages,
                    "temperature": 0.2,
                    "tool_choice": "auto" if submitted_tools else "none",
                }
                if submitted_tools:
                    payload["tools"] = submitted_tools
                size = _request_size(payload)
                if size["bytes"] > MAX_PROVIDER_REQUEST_BYTES or size["estimated_tokens"] > MAX_PROVIDER_REQUEST_TOKENS:
                    raise ProviderError(
                        "Provider request remains too large after compacting old conversation history "
                        f"({size['bytes']} bytes; approximately {size['estimated_tokens']} tokens). "
                        "Reduce optional context or tool definitions; task instructions were not truncated.",
                        classification="request_too_large",
                    )
                logger.info(
                    "provider_request",
                    extra={
                        **_request_context.get(),
                        "provider": kind,
                        "model_id": model,
                        "request_size_bytes": size["bytes"],
                        "request_size_estimate_tokens": size["estimated_tokens"],
                        "conversation_message_count": len(request_messages),
                        "tool_definition_count": len(submitted_tools),
                    },
                )
                response = await client.post(
                    f"{root}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
                )
                logger.info(
                    "provider_response",
                    extra={
                        **_request_context.get(),
                        "provider": kind,
                        "model_id": model,
                        "http_status": response.status_code,
                        "request_size_bytes": size["bytes"],
                        "request_size_estimate_tokens": size["estimated_tokens"],
                    },
                )
                data = _provider_json(response, _openai_provider_name(kind))
                message = data["choices"][0]["message"]
                text = message.get("content") or ""
                usage = data.get("usage") or {}
                if tools is None and message.get("tool_calls"):
                    raise ProviderError("Provider returned a tool call when no tools were included in the request")
                calls = _tool_calls(message, tools) if tools is not None else []
                _require_response(text, calls)
                return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)), calls
            if kind == "anthropic":
                root = _anthropic_root(base_url)
                request_messages = _anthropic_messages(messages, prompt)
                payload = {
                    "model": model,
                    "max_tokens": 4096,
                    "system": system,
                    "messages": request_messages,
                }
                if tools:
                    payload["tools"] = [
                        {
                            "name": tool["function"]["name"],
                            "description": tool["function"].get("description", ""),
                            "input_schema": tool["function"]["parameters"],
                        }
                        for tool in tools
                    ]
                    payload["tool_choice"] = {"type": "auto"}
                size = _check_request_size(payload, "Anthropic", model, len(request_messages), len(tools or []))
                response = await client.post(
                    f"{root}/messages",
                    headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                    json=payload,
                )
                _log_provider_response("Anthropic", model, response.status_code, size)
                data = _provider_json(response, "Anthropic")
                content = data.get("content", [])
                if not isinstance(content, list):
                    raise ProviderError("Anthropic returned an unexpected response shape")
                text = "\n".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
                calls = []
                if tools is not None:
                    calls = _validate_parsed_tool_calls(
                        [
                            {
                                "id": part.get("id"),
                                "name": part.get("name"),
                                "arguments": part.get("input"),
                            }
                            for part in content
                            if isinstance(part, dict) and part.get("type") == "tool_use"
                        ],
                        tools,
                    )
                usage = data.get("usage") or {}
                _require_response(text, calls)
                return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0)), calls
            if kind == "gemini":
                root = _gemini_root(base_url)
                request_contents = _gemini_contents(messages, prompt)
                payload = {
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": request_contents,
                    "generationConfig": {"temperature": 0.2},
                }
                if tools:
                    payload["tools"] = [
                        {
                            "functionDeclarations": [
                                {
                                    "name": tool["function"]["name"],
                                    "description": tool["function"].get("description", ""),
                                    "parameters": _gemini_parameters(tool["function"]["parameters"]),
                                }
                                for tool in tools
                            ]
                        }
                    ]
                    payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
                size = _check_request_size(payload, "Gemini", model, len(request_contents), len(tools or []))
                model_path = model.removeprefix("models/")
                response = await client.post(
                    f"{root}/models/{quote(model_path, safe='-_.')}:generateContent",
                    params={"key": api_key},
                    json=payload,
                )
                _log_provider_response("Gemini", model, response.status_code, size)
                data = _provider_json(response, "Gemini")
                parts = [
                    part
                    for candidate in data.get("candidates", [])
                    for part in candidate.get("content", {}).get("parts", [])
                ]
                text = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
                calls = []
                if tools is not None:
                    calls = _validate_parsed_tool_calls(
                        [
                            {
                                "id": f"gemini-call-{index}",
                                "name": part["functionCall"].get("name"),
                                "arguments": part["functionCall"].get("args"),
                            }
                            for index, part in enumerate(parts, start=1)
                            if isinstance(part, dict) and isinstance(part.get("functionCall"), dict)
                        ],
                        tools,
                    )
                usage = data.get("usageMetadata") or {}
                _require_response(text, calls)
                return text, int(usage.get("promptTokenCount", 0)), int(usage.get("candidatesTokenCount", 0)), calls
        except httpx.TimeoutException as exc:
            raise ProviderError("Provider request timed out") from exc
        except httpx.RequestError as exc:
            raise ProviderError(f"Could not connect to provider: {exc.__class__.__name__}") from exc
        except (AttributeError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError("Provider returned an unexpected response shape") from exc
    raise ProviderError("Provider must be openai, groq, anthropic, gemini, or openai-compatible")


def _openai_root(kind: str, base_url: str) -> str:
    default_url = "https://api.groq.com/openai/v1" if kind == "groq" else "https://api.openai.com/v1"
    root = (base_url or default_url).rstrip("/")
    return root if root.endswith("/v1") else f"{root}/v1"


def _openai_provider_name(kind: str) -> str:
    if kind == "groq":
        return "Groq"
    if kind == "openai":
        return "OpenAI"
    return "OpenAI-compatible"


def _anthropic_root(base_url: str) -> str:
    root = (base_url or "https://api.anthropic.com/v1").rstrip("/")
    return root if root.endswith("/v1") else f"{root}/v1"


def _gemini_root(base_url: str) -> str:
    root = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
    if not root.endswith(("/v1", "/v1beta")):
        root += "/v1beta"
    return root


def _anthropic_messages(messages: list[dict] | None, prompt: str) -> list[dict]:
    if messages is None:
        return [{"role": "user", "content": prompt}]
    converted = []
    for message in messages:
        if message.get("role") not in {"user", "assistant"}:
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content:
            continue
        role = message["role"]
        if converted and converted[-1]["role"] == role:
            converted[-1]["content"] += "\n" + content
        else:
            converted.append({"role": role, "content": content})
    return converted or [{"role": "user", "content": prompt}]


def _gemini_contents(messages: list[dict] | None, prompt: str) -> list[dict]:
    if messages is None:
        return [{"role": "user", "parts": [{"text": prompt}]}]
    converted = []
    for message in messages:
        role = message.get("role")
        if role not in {"user", "assistant"}:
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content:
            continue
        provider_role = "model" if role == "assistant" else "user"
        if converted and converted[-1]["role"] == provider_role:
            converted[-1]["parts"].append({"text": content})
        else:
            converted.append({"role": provider_role, "parts": [{"text": content}]})
    return converted or [{"role": "user", "parts": [{"text": prompt}]}]


def _gemini_parameters(schema: dict) -> dict:
    allowed = {"type", "description", "enum", "format", "properties", "required", "items", "nullable"}
    converted = {}
    for key, value in schema.items():
        if key not in allowed:
            continue
        if key == "type" and isinstance(value, str):
            converted[key] = value.upper()
        elif key == "properties" and isinstance(value, dict):
            converted[key] = {
                name: _gemini_parameters(property_schema)
                for name, property_schema in value.items()
                if isinstance(property_schema, dict)
            }
        elif key == "items" and isinstance(value, dict):
            converted[key] = _gemini_parameters(value)
        else:
            converted[key] = value
    return converted


def _validate_parsed_tool_calls(calls: list[dict], tools: list[dict]) -> list[dict]:
    allowed_names = {tool["function"]["name"] for tool in tools}
    parsed = []
    call_ids = set()
    for call in calls:
        call_id = call.get("id")
        name = call.get("name")
        arguments = call.get("arguments")
        if not isinstance(name, str) or name not in allowed_names:
            raise ProviderError(
                f"Provider returned unsupported tool call {name!r}; it was not included in the request"
            )
        if (
            not isinstance(call_id, str)
            or not call_id
            or call_id in call_ids
            or not isinstance(arguments, dict)
        ):
            raise ProviderError("Provider returned invalid native tool-call arguments")
        call_ids.add(call_id)
        parsed.append({"id": call_id, "name": name, "arguments": arguments})
    return parsed


def _require_response(text: str, calls: list[dict]) -> None:
    if not text.strip() and not calls:
        raise ProviderError("Provider returned neither text nor tool calls")


def _validate_tool_definitions(tools: list[dict]) -> None:
    if not isinstance(tools, list):
        raise ProviderError("Tool definitions must be a list")
    names = []
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ProviderError("Tool definition is not a supported function")
        function = tool.get("function")
        name = function.get("name") if isinstance(function, dict) else None
        parameters = function.get("parameters") if isinstance(function, dict) else None
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise ProviderError("Tool definition has an invalid function name")
        if not isinstance(parameters, dict) or parameters.get("type") != "object":
            raise ProviderError(f"Tool definition {name} must have an object parameter schema")
        names.append(name)
    if len(names) != len(set(names)):
        raise ProviderError("Tool definitions contain duplicate function names")


def _validate_messages(messages: list[dict], tools: list[dict]) -> None:
    if not isinstance(messages, list) or not messages:
        raise ProviderError("Provider messages must be a non-empty list")
    allowed_names = {tool["function"]["name"] for tool in tools}
    pending_calls: set[str] = set()
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant", "tool"}:
            raise ProviderError("Provider messages contain an unsupported message role")
        if message["role"] == "tool":
            if (
                not isinstance(message.get("tool_call_id"), str)
                or not message["tool_call_id"]
                or not isinstance(message.get("content"), str)
            ):
                raise ProviderError("Tool result messages require a tool_call_id")
            call_id = message["tool_call_id"]
            if call_id not in pending_calls:
                raise ProviderError("Tool result message does not match an earlier assistant tool call")
            pending_calls.remove(call_id)
        elif not isinstance(message.get("content"), (str, type(None))):
            raise ProviderError("Provider message content must be text or null")
        if message["role"] == "assistant" and "tool_calls" in message:
            calls = message["tool_calls"]
            if not isinstance(calls, list):
                raise ProviderError("Assistant tool_calls must be a list")
            for call in calls:
                function = call.get("function") if isinstance(call, dict) else None
                if (
                    not isinstance(call, dict)
                    or not isinstance(call.get("id"), str)
                    or not call["id"]
                    or call.get("type") != "function"
                    or not isinstance(function, dict)
                    or not isinstance(function.get("name"), str)
                    or not isinstance(function.get("arguments"), str)
                ):
                    raise ProviderError("Assistant tool_calls contain an invalid function call")
                if function["name"] not in allowed_names:
                    raise ProviderError(
                        f"Assistant history contains unsupported tool call {function['name']!r}"
                    )
                if call["id"] in pending_calls:
                    raise ProviderError("Assistant history contains duplicate tool call IDs")
                pending_calls.add(call["id"])
    if pending_calls:
        raise ProviderError("Assistant tool calls must have matching tool result messages")


def _tool_calls(message: dict, tools: list[dict] | None) -> list[dict]:
    calls = message.get("tool_calls")
    if calls is None:
        return []
    if not isinstance(calls, list):
        raise ProviderError("Provider returned an unexpected tool-call shape")
    parsed = []
    for call in calls:
        try:
            if not isinstance(call, dict) or call.get("type", "function") != "function":
                raise ValueError
            function = call["function"]
            arguments = function["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            name, call_id = function["name"], call.get("id")
            if not isinstance(arguments, dict):
                raise ValueError
            parsed.append({"id": call_id, "name": name, "arguments": arguments})
        except ProviderError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError("Provider returned invalid native tool-call arguments") from exc
    return _validate_parsed_tool_calls(parsed, tools or [])


def _provider_json(response: httpx.Response, name: str) -> dict:
    if not response.is_success:
        try:
            body = response.json()
            error = body.get("error", {}) if isinstance(body, dict) else {}
            detail = error.get("message", response.text[:400]) if isinstance(error, dict) else response.text[:400]
        except (AttributeError, ValueError):
            detail = response.text[:400]
        status_messages = {
            400: f"{name} rejected the request (HTTP 400)",
            401: f"{name} API key is invalid (HTTP 401)",
            403: f"{name} API key lacks permission for this request (HTTP 403)",
            404: f"{name} model is unavailable or not accessible (HTTP 404)",
            413: f"{name} request payload is too large (HTTP 413)",
        }
        summary = status_messages.get(response.status_code, f"{name} request failed (HTTP {response.status_code})")
        if response.status_code == 429:
            rate_limit_kind = _rate_limit_kind(response, detail)
            summary = f"{name} {rate_limit_kind} rate limit exceeded (HTTP 429)"
            retry_after = _retry_after_seconds(response)
            if retry_after is not None:
                summary += f"; retry after {max(1, math.ceil(retry_after))} seconds"
            raise ProviderError(
                summary,
                status_code=429,
                classification=f"{rate_limit_kind}_rate_limit",
                retry_after_seconds=retry_after,
                rate_limit_kind=rate_limit_kind,
            )
        if response.status_code == 400 or response.status_code >= 500:
            summary = f"{summary}: {redact_secrets(detail)[:400]}"
        classification = "request_too_large" if response.status_code == 413 else None
        raise ProviderError(summary, status_code=response.status_code, classification=classification)
    try:
        return response.json()
    except ValueError as exc:
        raise ProviderError(f"{name} returned invalid JSON") from exc


def estimate_request_size(payload: dict) -> dict[str, int]:
    return _request_size(payload)


def _request_size(payload: dict) -> dict[str, int]:
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return {"bytes": len(serialized), "estimated_tokens": math.ceil(len(serialized) / 3.5)}


def _check_request_size(payload: dict, provider: str, model: str, message_count: int, tool_count: int) -> dict[str, int]:
    size = _request_size(payload)
    if size["bytes"] > MAX_PROVIDER_REQUEST_BYTES or size["estimated_tokens"] > MAX_PROVIDER_REQUEST_TOKENS:
        raise ProviderError(
            f"{provider} request remains too large ({size['bytes']} bytes; approximately "
            f"{size['estimated_tokens']} tokens). Reduce optional context or tool definitions; "
            "task instructions were not truncated.",
            classification="request_too_large",
        )
    logger.info(
        "provider_request",
        extra={
            **_request_context.get(),
            "provider": provider,
            "model_id": model,
            "request_size_bytes": size["bytes"],
            "request_size_estimate_tokens": size["estimated_tokens"],
            "conversation_message_count": message_count,
            "tool_definition_count": tool_count,
        },
    )
    return size


def _log_provider_response(provider: str, model: str, status: int, size: dict[str, int]) -> None:
    logger.info(
        "provider_response",
        extra={
            **_request_context.get(),
            "provider": provider,
            "model_id": model,
            "http_status": status,
            "request_size_bytes": size["bytes"],
            "request_size_estimate_tokens": size["estimated_tokens"],
        },
    )


def _fit_openai_messages(messages: list[dict], tools: list[dict], model: str) -> list[dict]:
    def size_for(candidate: list[dict]) -> dict[str, int]:
        payload = {"model": model, "messages": candidate, "temperature": 0.2, "tool_choice": "auto" if tools else "none"}
        if tools:
            payload["tools"] = tools
        return _request_size(payload)

    size = size_for(messages)
    if size["bytes"] <= MAX_PROVIDER_REQUEST_BYTES and size["estimated_tokens"] <= MAX_PROVIDER_REQUEST_TOKENS:
        return messages

    if not messages or any(
        not isinstance(message, dict)
        or message.get("role") not in {"system", "user", "assistant"}
        or "tool_calls" in message
        or not isinstance(message.get("content"), (str, type(None)))
        for message in messages
    ):
        return messages

    system_messages = [message for message in messages if message.get("role") == "system"]
    history = [message for message in messages if message.get("role") != "system"]
    if len(history) < 2:
        return messages

    older_messages, latest_message = history[:-1], history[-1]
    excerpts = []
    for message in older_messages:
        content = (message.get("content") or "").strip()
        if content:
            excerpt = content if len(content) <= 240 else f"{content[:160]} … {content[-60:]}"
            excerpts.append(f"{message['role']}: {excerpt}")
    summary = "Earlier conversation summary (context only; current request follows): " + "\n".join(excerpts)
    summary = summary[:2400]
    compacted = [*system_messages]
    if summary:
        compacted.append({"role": "user", "content": summary})
    compacted.append(latest_message)
    return compacted


def _deduplicate_tools(tools: list[dict]) -> list[dict]:
    if not isinstance(tools, list):
        raise ProviderError("Tool definitions must be a list")
    unique = {}
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        if not isinstance(name, str):
            raise ProviderError("Tool definition has an invalid function name")
        existing = unique.get(name)
        if existing is not None and existing != tool:
            raise ProviderError(f"Tool definitions contain conflicting entries for {name}")
        unique.setdefault(name, tool)
    result = list(unique.values())
    _validate_tool_definitions(result)
    return result


def _retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def _rate_limit_kind(response: httpx.Response, detail: str) -> str:
    message = detail.lower()
    remaining_tokens = response.headers.get("x-ratelimit-remaining-tokens")
    if "token" in message or remaining_tokens == "0":
        return "token"
    return "request"
