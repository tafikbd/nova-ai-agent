# NOVA AI Agent

NOVA is an independently implemented AI development workspace: a FastAPI service, persistent task runner, provider adapters, guarded tool registry, review-first GitHub operations, and a static vanilla-JavaScript frontend. The Codex plugin conventions in the OpenAI [`plugins`](https://github.com/openai/plugins) repository informed the plugin manifest, `SKILL.md`, MCP config, agents, commands, hooks, and marketplace layouts. NOVA does not copy plugin implementation code or treat that repository as an agent backend.

## Status and boundaries

The application has real database-backed projects, conversations, tasks, logs, provider configuration, skills, plugin validation/installation, MCP HTTP tool discovery and approval-gated calls, GitHub OAuth/API integration, and usage reporting. An AI provider and external credentials must be configured by the operator. OpenAI, Groq, OpenAI-compatible, Anthropic, and Gemini providers use their native function-calling request formats. Provider selection and model IDs are resolved once per task; a configured fallback is recorded and pinned for the remainder of that task. Tool calls use the same allowlist and approval gates; a native-tool request rejected with HTTP 400 can retry through NOVA's validated JSON planner on the same provider/model. GitHub mutations are staged as proposals and require a separate confirmation request. Plugin packages are metadata/instructions only: NOVA never executes plugin scripts or hooks. MCP support implements Streamable HTTP JSON-RPC (`initialize`, `tools/list`, `tools/call`), not MCP stdio transport. A single shared `NOVA_API_TOKEN` currently protects API access; this is a single-operator deployment, not a multi-user identity system.

## Local setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Generate and set distinct secrets before starting:

```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Put the first output in `NOVA_SECRET_KEY` and the second in `NOVA_API_TOKEN`. Keep the encryption key stable: changing it makes already stored provider, GitHub, and MCP credentials unreadable. Set an AI provider in **Model Settings** in the UI after login.

Start the application from the repository root:

```bash
uvicorn nova.main:app --app-dir backend --reload
```

Open `http://localhost:8000`, enter `NOVA_API_TOKEN`, and add a provider. The API is documented at `/docs`; `/api/health` is intentionally public. SQLite is the local default. Set `DATABASE_URL` to a SQLAlchemy async PostgreSQL URL (`postgresql+asyncpg://...`) for production.

## Configuration

| Variable | Purpose |
|---|---|
| `NOVA_API_TOKEN` | Required shared bearer token for all protected APIs |
| `NOVA_SECRET_KEY` | Required Fernet key for provider/GitHub/MCP credential encryption and OAuth state signatures |
| `DATABASE_URL` | Async SQLAlchemy URL; SQLite by default, PostgreSQL supported |
| `CORS_ORIGINS` | Comma-separated exact allowed browser origins |
| `FRONTEND_URL` | Static frontend origin used after GitHub OAuth |
| `GITHUB_CLIENT_ID`, `GITHUB_CLIENT_SECRET` | GitHub OAuth App credentials; see below |
| `GITHUB_REDIRECT_URI` | Must exactly match the OAuth App callback URL |
| `NOVA_ALLOW_PRIVATE_MCP` | Set `true` only if private-network MCP targets are explicitly trusted |
| `TASK_TIMEOUT_SECONDS` | Maximum task execution duration |
| `TASK_MAX_RETRIES` | Bounded retries for transient model requests (capped at three, with jitter and provider `Retry-After` support) |

Never commit `.env`, provider keys, GitHub OAuth secrets, or MCP bearer tokens. NOVA returns only provider metadata and whether a key is set, never credential values.

## Architecture

- `backend/nova/main.py`: REST API, authentication boundary, background task lifecycle, GitHub approval flow, and MCP routes.
- `backend/nova/agent.py`: planner/executor, explicit tool registry, task logs, cancellation, verification summary.
- `backend/nova/providers.py`: OpenAI, Groq, Anthropic, Gemini, and OpenAI-compatible chat adapters, including native OpenAI-format tool calls.
- `backend/nova/models.py` and `backend/nova/migrations/`: SQLAlchemy models and versioned schema upgrades run at startup.
- `backend/nova/plugins.py` and `plugins/`: Codex-style plugin manifest validation and `SKILL.md` discovery.
- `skills/`: initial development, debugging, research, testing, docs, and deployment skills.
- `web/`: static HTML/CSS/JavaScript client. Configure `NOVA_API_BASE_URL` in the UI for GitHub Pages or a different API origin.

Tasks deterministically select the requested enabled provider or the earliest-created enabled non-fallback provider (provider ID breaks timestamp ties). They pin its model across planner, specialists, and summary; if that provider fails and an enabled fallback succeeds, the task records the switch and remains on that provider/model. Requested and actual provider/model IDs, provider errors, fallback transitions, stage results, and final task status are available in task details/events. Provider requests estimate serialized payload size before sending, compact older conversation history while preserving system instructions and the current task, and reject requests that remain above the byte/token budget. Large tool results are bounded before reuse by later agents. Safe request-size, message-count, tool-count, stage, provider/model, response-status, and retry diagnostics exclude prompt content and credentials. HTTP 429 responses distinguish request and token limits, honor short `Retry-After` delays, and use bounded jittered retries; oversized HTTP 413 requests and other permanent errors are not retried. Planner prompts distinguish registered executable tool names from skill names, and every planned tool is validated against the current registry without implicit aliases. Planner tool calls use the provider's native request format; a native-tool request rejected with HTTP 400 retries as a validated JSON plan on the same provider/model. Text-only requests do not send tool definitions. Planner output cannot invoke arbitrary code or unregistered tools. GitHub file changes require an existing non-default branch and create an approval proposal. MCP calls planned by the agent pause the task until explicit approval. Tool results and repository content are treated as untrusted input. NOVA does not execute local shell commands or run remote repository test suites; use a trusted CI/runner integration for those operations.

For OpenAI-compatible, Anthropic, and Gemini providers, Model Settings can load available model IDs from the provider's authenticated model-list endpoint and update a saved configuration without replacing its encrypted credentials. IDs are discovered live rather than hardcoded; a model that becomes unavailable is reported by the provider during a generation request.

## GitHub OAuth setup

Create a GitHub OAuth App (Settings → Developer settings → OAuth Apps). Set its authorization callback URL to the exact `GITHUB_REDIRECT_URI`. Provide the client ID and secret through the backend environment. NOVA uses the OAuth authorization-code flow and encrypts the resulting user token at rest. The user must authorize the OAuth App; their repository permissions remain enforced by GitHub.

The flow requests `read:user repo` because private-repository reads and content/branch/PR writes use GitHub's repository APIs. This OAuth App scope is broader than a narrowly scoped GitHub App installation; production operators needing least privilege should configure a GitHub App and replace the OAuth adapter with installation/user access-token issuance. NOVA does not impersonate a user's permissions when GitHub denies access.

Reads include repository metadata, repository contents, code search, and pull request status. File/branch/PR writes are not sent from a task directly: create a proposal, inspect its exact repository/branch/payload in the UI, then separately confirm it. Review pull request diff/status before merging; NOVA does not merge automatically.

## Plugins and skills

A plugin package uses `.codex-plugin/plugin.json`; optional companion paths include `skills/`, `.mcp.json`, `agents/`, `commands/`, `hooks.json`, and `assets/`. Manifest fields align with current examples in OpenAI's `plugins` repo. NOVA validates core fields, relative paths, and naming, and supports manifest + skill-instruction registration through the API. Marketplace entries follow `.agents/plugins/marketplace.json`.

`SKILL.md` uses YAML frontmatter with `name` and `description`, followed by plain-text instructions. NOVA discovers skills in `skills/<name>/SKILL.md` and plugin skill directories and supplies their names/descriptions to its planner. Skill scripts/assets are not executed or loaded into the model context yet. Codex hook event handlers, agent YAML execution, slash-command runtime behavior, marketplace source fetching, and Codex-specific app metadata need host-specific adapters; these are cataloged as inert metadata rather than falsely advertised as executable NOVA features.

## MCP

Register HTTPS Streamable HTTP servers from MCP settings, discover schemas, enable a server, and invoke tools only from the explicit confirmation prompt. OAuth discovery flows, stdio process launch, and automatic agent tool routing are not enabled. Remote URLs are HTTPS-only and are checked against private/reserved IP resolutions; local HTTP is permitted for loopback development. Set `NOVA_ALLOW_PRIVATE_MCP=true` only when intentionally connecting trusted private-network MCP servers.

## Deployment

**Render API:** create a Python web service from this repository using the included `render.yaml` blueprint. It configures the managed PostgreSQL database, public health check, and non-secret task/MCP defaults; set the generated API token, encryption key, exact frontend CORS origin(s), and optional GitHub OAuth values in Render. Add provider credentials through Model Settings after deployment. Health check path: `/api/health`. Persistent SQLite is not recommended on ephemeral hosts. GitHub Actions runs the test suite and Python compilation on pushes and pull requests.

**GitHub Pages frontend:** publish `web/` as the Pages artifact (or set Pages to the `/web` directory through a workflow), open the NOVA login screen, and set API base URL to the Render service origin. Update the Render `CORS_ORIGINS` to the exact Pages origin and `FRONTEND_URL` to that same origin. GitHub Pages is static; all API/provider credentials remain server-side.

On Android, use the same hosted web URL in Chrome; the responsive workspace supports narrow screens. For local Android-device testing, expose the development server on the LAN, use a secure tunnel for HTTPS callbacks, and set matching CORS and OAuth redirect origins. Do not expose a development server directly to the public internet.

## Tests

```bash
pytest -q
```

Tests use mock providers and isolated SQLite databases, including Groq-compatible request formatting and native tool-call routing. Live model, GitHub OAuth/write, and remote MCP checks require operator credentials and are not represented as passed by the test suite.