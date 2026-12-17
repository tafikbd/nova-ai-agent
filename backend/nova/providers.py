import httpx


class ProviderError(RuntimeError):
    pass


async def complete(kind: str, api_key: str, model: str, base_url: str, system: str, prompt: str) -> tuple[str, int, int]:
    timeout = httpx.Timeout(90, connect=15)
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            if kind in {"openai", "openai-compatible"}:
                root = (base_url or "https://api.openai.com/v1").rstrip("/")
                if not root.endswith("/v1"):
                    root += "/v1"
                response = await client.post(
                    f"{root}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": model,
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                        "temperature": 0.2,
                    },
                )
                data = _provider_json(response, "OpenAI-compatible")
                text = data["choices"][0]["message"]["content"]
                usage = data.get("usage") or {}
                return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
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
                return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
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
                return text, int(usage.get("promptTokenCount", 0)), int(usage.get("candidatesTokenCount", 0))
        except httpx.TimeoutException as exc:
            raise ProviderError("Provider request timed out") from exc
        except httpx.RequestError as exc:
            raise ProviderError(f"Could not connect to provider: {exc.__class__.__name__}") from exc
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("Provider returned an unexpected response shape") from exc
    raise ProviderError("Provider must be openai, anthropic, gemini, or openai-compatible")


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
