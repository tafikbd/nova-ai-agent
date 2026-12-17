import base64
import hashlib
import hmac
import json
import re
import secrets
import time

from cryptography.fernet import Fernet, InvalidToken
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import get_settings

bearer = HTTPBearer(auto_error=False)
_SECRET_PATTERNS = [
    re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{30,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{15,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)\b(api[_ -]?key|access[_ -]?token|password|client[_ -]?secret)\s*[:=]\s*(['\"]?)[^\s,;'\"]+"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z ]*PRIVATE KEY-----"),
]


def redact_secrets(value: str) -> str:
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub("[REDACTED_SECRET]", value)
    return value


def require_auth(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
    expected = get_settings().nova_api_token
    if not expected:
        raise HTTPException(status_code=503, detail="Set NOVA_API_TOKEN before using protected endpoints")
    if credentials is None or not hmac.compare_digest(credentials.credentials, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing bearer token")
    return "admin"


def _fernet() -> Fernet:
    raw = get_settings().nova_secret_key
    if not raw:
        raise ValueError("NOVA_SECRET_KEY must be configured before storing credentials")
    try:
        key = raw.encode()
        return Fernet(key)
    except Exception as exc:
        raise ValueError("NOVA_SECRET_KEY must be a URL-safe base64-encoded 32-byte key") from exc


def encrypt_secret(value: str) -> str:
    return _fernet().encrypt(value.encode()).decode()


def decrypt_secret(value: str) -> str:
    try:
        return _fernet().decrypt(value.encode()).decode()
    except InvalidToken as exc:
        raise ValueError("Stored credential cannot be decrypted with the configured NOVA_SECRET_KEY") from exc


def signed_state(payload: dict) -> str:
    body = base64.urlsafe_b64encode(json.dumps({**payload, "exp": int(time.time()) + 600}).encode()).decode().rstrip("=")
    signature = hmac.new(get_settings().nova_secret_key.encode(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{signature}"


def verify_state(value: str) -> dict:
    try:
        body, signature = value.rsplit(".", 1)
        expected = hmac.new(get_settings().nova_secret_key.encode(), body.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            raise ValueError
        decoded = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
        payload = json.loads(decoded)
        if payload["exp"] < time.time():
            raise ValueError
        return payload
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or expired OAuth state") from exc
