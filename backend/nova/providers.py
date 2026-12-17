import json

import httpx


class ProviderError(RuntimeError):
    pass


OPENAI_COMPATIBLE_KINDS = {"openai", "groq", "openai-compatible"}


async def complete(kind: str, api_key: str, model: str, base_url: str, system: str, prompt: str) -> tuple[str, int, int]:
    text, input_tokens, output_tokens, _ = await _complete(kind, api_key, model, base_url, system, prompt)
    return text, input_tokens, output_tokens


async def complete_with_tools(
    kind: str,
    api_key: str,
    model: str,
    base_url: str,
    system: str,
    prompt: str,
    tools: list[dict],
) -> tuple[str, int, int, list[dict]]:
    if kind not in OPENAI_COMPATIBLE_KINDS:
        raise ProviderError(f"Native tool calling is not supported for provider {kind}")
    return await _complete(kind, api_key, model, base_url, system, prompt, tools)


async def _complete(
    kind: str,
    api_key: str,
    model: str,
    base_url: str,
    system: str,
    prompt: str,
    tools: list[dict] | None = None,
) -> tuple[str, int, int, list[dict]]:
    timeout = httpx.Timeout(90, connect=15)
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            if kind in OPENAI_COMPATIBLE_KINDS:
                default_url = "https://api.groq.com/openai/v1" if kind == "groq" else "https://api.openai.com/v1"
                root = (base_url or default_url).rstrip("/")
                if not root.endswith("/v1"):
                    root += "/v1"
                payload = {
                    "model": model,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    "temperature": 0.2,
                }
                if tools is not None:
                    payload.update({"tools": tools, "tool_choice": "auto"})
                response = await client.post(
                    f"{root}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
                )
                data = _provider_json(response, "Groq" if kind == "groq" else "OpenAI-compatible")
                message = data["choices"][0]["message"]
                text = message.get("content") or ""
                usage = data.get("usage") or {}
                return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)), _tool_calls(message)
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
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("Provider returned an unexpected response shape") from exc
    raise ProviderError("Provider must be openai, groq, anthropic, gemini, or openai-compatible")


def _tool_calls(message: dict) -> list[dict]:
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list):
        raise ProviderError("Provider returned an unexpected tool-call shape")
    parsed = []
    for call in calls:
        try:
            function = call["function"]
            arguments = function["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict) or not isinstance(function["name"], str):
                raise ValueError
            parsed.append({"id": call.get("id"), "name": function["name"], "arguments": arguments})
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError("Provider returned invalid native tool-call arguments") from exc
    return parsed


def _provider_json(response: httpx.Response, name: str) -> dict:
    if not response.is_success:
        try:
            detail = response.json().get("error", {}).get("message", response.text[:400])
        except ValueError:
            detail = response.text[:400]
        raise ProviderError(f"{name} returned HTTP {response.status_code}: {detail}")
    try:
        return response.json()
    except ValueError as exc:
        raise ProviderError(f"{name} returned invalid JSON") from exc
