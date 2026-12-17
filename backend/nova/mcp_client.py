import ipaddress
import json
import socket
from urllib.parse import urlparse

import httpx

from .config import get_settings

PROTOCOL_VERSION = "2025-03-26"


def validate_tool_arguments(schema: dict, arguments: dict) -> None:
    if not isinstance(schema, dict) or not isinstance(arguments, dict):
        raise ValueError("MCP tool schema and arguments must be JSON objects")

    def validate(value, definition, path):
        expected = definition.get("type")
        valid = {
            "object": lambda item: isinstance(item, dict),
            "array": lambda item: isinstance(item, list),
            "string": lambda item: isinstance(item, str),
            "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
            "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
            "boolean": lambda item: isinstance(item, bool),
            "null": lambda item: item is None,
        }
        if expected in valid and not valid[expected](value):
            raise ValueError(f"{path} must have JSON type {expected}")
        if "enum" in definition and value not in definition["enum"]:
            raise ValueError(f"{path} is not an allowed value")
        if isinstance(value, dict):
            properties = definition.get("properties") or {}
            unknown = set(value) - set(properties)
            if unknown and definition.get("additionalProperties") is False:
                raise ValueError(f"{path} contains unsupported properties")
            missing = set(definition.get("required") or []) - set(value)
            if missing:
                raise ValueError(f"{path} is missing required properties: {', '.join(sorted(missing))}")
            for key, item in value.items():
                if key in properties:
                    validate(item, properties[key], f"{path}.{key}")
        if isinstance(value, list) and definition.get("items"):
            for index, item in enumerate(value):
                validate(item, definition["items"], f"{path}[{index}]")

    validate(arguments, schema, "arguments")


def validate_server_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("MCP URL must be an absolute HTTP(S) URL without embedded credentials")
    if parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Remote MCP servers must use HTTPS")
    if not get_settings().nova_allow_private_mcp and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        try:
            addresses = {ipaddress.ip_address(result[4][0]) for result in socket.getaddrinfo(parsed.hostname, None)}
        except OSError as exc:
            raise ValueError("MCP host could not be resolved") from exc
        if any(not address.is_global for address in addresses):
            raise ValueError("MCP server resolves to a private or reserved address")
    return url


async def _post(url: str, payload: dict, token: str | None, session_id: str | None) -> tuple[dict, str | None]:
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if session_id:
        headers["MCP-Session-Id"] = session_id
        headers["MCP-Protocol-Version"] = PROTOCOL_VERSION
    async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
        response = await client.post(validate_server_url(url), headers=headers, json=payload)
    if not response.is_success:
        raise RuntimeError(f"MCP server returned HTTP {response.status_code}")
    response_payload = {}
    if response.content:
        response_payload = response.json() if "application/json" in response.headers.get("content-type", "") else _sse_json(response.text)
    elif "id" in payload:
        raise RuntimeError("MCP server accepted a request without returning a JSON-RPC result")
    if "error" in response_payload:
        raise RuntimeError(response_payload["error"].get("message", "MCP JSON-RPC error"))
    return response_payload.get("result", {}), response.headers.get("MCP-Session-Id") or session_id


async def initialize_server(url: str, token: str | None = None) -> tuple[str | None, dict]:
    result, session_id = await _post(
        url,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "NOVA", "version": "1.0.0"},
            },
        },
        token,
        None,
    )
    await _post(url, {"jsonrpc": "2.0", "method": "notifications/initialized"}, token, session_id)
    return session_id, result


async def discover_tools(url: str, token: str | None = None) -> tuple[list[dict], str | None]:
    session_id, _ = await initialize_server(url, token)
    result, _ = await _post(
        url,
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        token,
        session_id,
    )
    tools = result.get("tools", [])
    if not isinstance(tools, list) or len(tools) > 200 or len(json.dumps(tools)) > 1_000_000:
        raise RuntimeError("MCP server returned an invalid or oversized tool catalog")
    if any(
        not isinstance(tool, dict)
        or not isinstance(tool.get("name"), str)
        or len(tool["name"]) > 200
        or not isinstance(tool.get("inputSchema", {}), dict)
        for tool in tools
    ):
        raise RuntimeError("MCP server returned an invalid tool schema")
    return tools, session_id


async def rpc(url: str, method: str, params: dict | None = None, token: str | None = None, session_id: str | None = None) -> dict:
    if session_id is None:
        session_id, _ = await initialize_server(url, token)
    result, _ = await _post(
        url,
        {"jsonrpc": "2.0", "id": 3, "method": method, "params": params or {}},
        token,
        session_id,
    )
    return result


def _sse_json(text: str) -> dict:
    for line in text.splitlines():
        if line.startswith("data:"):
            return json.loads(line[5:].strip())
    raise RuntimeError("MCP server returned no JSON-RPC result")
