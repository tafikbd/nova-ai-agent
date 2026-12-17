import httpx

from .security import decrypt_secret

API = "https://api.github.com"


class GitHubError(RuntimeError):
    pass


async def request(token_encrypted: str, method: str, path: str, payload: dict | None = None) -> dict:
    headers = {
        "Authorization": f"Bearer {decrypt_secret(token_encrypted)}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
        response = await client.request(method, f"{API}{path}", headers=headers, json=payload)
    if not response.is_success:
        try:
            message = response.json().get("message", response.text[:300])
        except ValueError:
            message = response.text[:300]
        raise GitHubError(f"GitHub API returned HTTP {response.status_code}: {message}")
    return response.json() if response.content else {}
