import json
import re

import httpx

from .security import redact_secrets


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


OPENAI_COMPATIBLE_KINDS = {"openai", "groq", "openai-compatible"}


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
    if kind not in OPENAI_COMPATIBLE_KINDS:
        raise ProviderError(f"Native tool calling is not supported for provider {kind}")
    _validate_tool_definitions(tools)
    return await _complete(kind, api_key, model, base_url, system, prompt, tools, messages)


async def list_models(kind: str, api_key: str, base_url: str = "") -> list[str]:
    if kind not in OPENAI_COMPATIBLE_KINDS:
        raise ProviderError(f"Model discovery is not supported for provider {kind}")
    default_url = "https://api.groq.com/openai/v1" if kind == "groq" else "https://api.openai.com/v1"
    root = (base_url or default_url).rstrip("/")
    if not root.endswith("/v1"):
        root += "/v1"
    timeout = httpx.Timeout(30, connect=10)
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            response = await client.get(
                f"{root}/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            data = _provider_json(response, "Groq" if kind == "groq" else "OpenAI-compatible")
        except httpx.TimeoutException as exc:
            raise ProviderError("Provider model-list request timed out") from exc
        except httpx.RequestError as exc:
            raise ProviderError(f"Could not connect to provider: {exc.__class__.__name__}") from exc
    if not isinstance(data, dict):
        raise ProviderError("Provider returned an unexpected model-list shape")
    models = data.get("data")
    if not isinstance(models, list):
        raise ProviderError("Provider returned an unexpected model-list shape")
    identifiers = sorted(
        {
            model["id"]
            for model in models
            if isinstance(model, dict) and isinstance(model.get("id"), str) and model["id"].strip()
        }
    )
    if not identifiers:
        raise ProviderError("Provider did not return any available models")
    return identifiers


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
                default_url = "https://api.groq.com/openai/v1" if kind == "groq" else "https://api.openai.com/v1"
                root = (base_url or default_url).rstrip("/")
                if not root.endswith("/v1"):
                    root += "/v1"
                request_messages = messages if messages is not None else [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ]
                submitted_tools = tools or []
                _validate_messages(request_messages, submitted_tools)
                payload = {
                    "model": model,
                    "messages": request_messages,
                    "temperature": 0.2,
                    "tool_choice": "auto" if submitted_tools else "none",
                }
                if submitted_tools:
                    payload["tools"] = submitted_tools
                response = await client.post(
                    f"{root}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
                )
                data = _provider_json(response, "Groq" if kind == "groq" else "OpenAI-compatible")
                message = data["choices"][0]["message"]
                text = message.get("content") or ""
                usage = data.get("usage") or {}
                if tools is None and message.get("tool_calls"):
                    raise ProviderError("Provider returned a tool call when no tools were included in the request")
                calls = _tool_calls(message, tools) if tools is not None else []
                return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)), calls
            if kind == "anthropic":
                root = (base_url or "https://api.anthropic.com/v1").rstrip("/")
                response = await client.post(
                    f"{root}/messages",
                    headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                    json={
                        "model": model,
                        "max_tokens": 4096,
                        "system": system,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                data = _provider_json(response, "Anthropic")
                text = "\n".join(part.get("text", "") for part in data.get("content", []))
                usage = data.get("usage") or {}
                return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0)), []
            if kind == "gemini":
                root = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
                response = await client.post(
                    f"{root}/models/{model}:generateContent",
                    params={"key": api_key},
                    json={
                        "systemInstruction": {"parts": [{"text": system}]},
                        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": 0.2},
                    },
                )
                data = _provider_json(response, "Gemini")
                text = "".join(
                    part.get("text", "")
                    for candidate in data.get("candidates", [])
                    for part in candidate.get("content", {}).get("parts", [])
                )
                usage = data.get("usageMetadata") or {}
                return text, int(usage.get("promptTokenCount", 0)), int(usage.get("candidatesTokenCount", 0)), []
        except httpx.TimeoutException as exc:
            raise ProviderError("Provider request timed out") from exc
        except httpx.RequestError as exc:
            raise ProviderError(f"Could not connect to provider: {exc.__class__.__name__}") from exc
        except (AttributeError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError("Provider returned an unexpected response shape") from exc
    raise ProviderError("Provider must be openai, groq, anthropic, gemini, or openai-compatible")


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
    allowed_names = {
        tool["function"]["name"]
        for tool in (tools or [])
        if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
    }
    parsed = []
    call_ids = set()
    for call in calls:
        try:
            if not isinstance(call, dict) or call.get("type", "function") != "function":
                raise ValueError
            function = call["function"]
            arguments = function["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            name, call_id = function["name"], call.get("id")
            if not isinstance(arguments, dict) or not isinstance(name, str) or not isinstance(call_id, str) or not call_id:
                raise ValueError
            if call_id in call_ids:
                raise ValueError
            if name not in allowed_names:
                raise ProviderError(f"Provider returned unsupported tool call {name!r}; it was not included in the request")
            call_ids.add(call_id)
            parsed.append({"id": call_id, "name": name, "arguments": arguments})
        except ProviderError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError("Provider returned invalid native tool-call arguments") from exc
    return parsed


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
            429: f"{name} rate limit exceeded (HTTP 429)",
        }
        summary = status_messages.get(response.status_code, f"{name} request failed (HTTP {response.status_code})")
        if response.status_code == 400 or response.status_code >= 500:
            summary = f"{summary}: {redact_secrets(detail)[:400]}"
        raise ProviderError(summary, status_code=response.status_code)
    try:
        return response.json()
    except ValueError as exc:
        raise ProviderError(f"{name} returned invalid JSON") from exc
