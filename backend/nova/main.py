import asyncio
import base64
import json
import secrets
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote, urlencode

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from . import models
from .agent import TASK_CANCEL, TASK_HANDLES, start_task
from .config import get_settings
from .db import Base, SessionLocal, engine, get_db
from .github_api import GitHubError, request as github_request
from .mcp_client import discover_tools, rpc, validate_server_url, validate_tool_arguments
from .models import (
    Approval,
    Conversation,
    ConversationMessage,
    GitHubConnection,
    MCPServer,
    PluginRecord,
    Project,
    ProjectNote,
    ProviderConfig,
    Task,
    TaskEvent,
)
from .migrations import run_migrations
from .plugins import discover_bundled_plugins, discover_skills, validate_manifest, validate_skill_package
from .providers import ProviderError, complete, list_models
from .roles import SPECIALISTS
from .security import decrypt_secret, encrypt_secret, redact_secrets, require_auth, signed_state, verify_state

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web"
_REQUESTS: dict[str, deque[float]] = defaultdict(deque)


@asynccontextmanager
async def lifespan(_: FastAPI):
    async with engine.begin() as connection:
        await run_migrations(connection)
    async with SessionLocal() as db:
        running = list((await db.scalars(select(Task).where(Task.status.in_(["queued", "planning", "running", "verifying"])))).all())
        for task in running:
            task.status = "failed"
            task.error = "Backend restarted before task completion"
            db.add(TaskEvent(task_id=task.id, kind="error", message=task.error, data={}))
        interrupted_approvals = list((await db.scalars(select(Approval).where(Approval.status == "executing"))).all())
        for approval in interrupted_approvals:
            approval.status = "failed"
            approval.result = {"error": "Backend restarted during execution; inspect the external system before retrying"}
        await db.commit()
    yield
    await engine.dispose()


app = FastAPI(title="NOVA AI Agent", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def rate_limit_and_security_headers(request, call_next):
    now = time.monotonic()
    key = request.client.host if request.client else "unknown"
    bucket = _REQUESTS[key]
    while bucket and now - bucket[0] > 60:
        bucket.popleft()
    if request.url.path != "/api/health" and len(bucket) >= 120:
        return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded; retry shortly"})
    bucket.append(now)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/api/") else "no-cache"
    return response


class ProjectInput(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=5000)
    instructions: str = Field(default="", max_length=12000)
    github_repo: str | None = Field(default=None, max_length=300)


class TaskInput(BaseModel):
    instruction: str = Field(min_length=1, max_length=12000)
    project_id: str | None = None
    conversation_id: str | None = None
    provider_id: str | None = Field(default=None, min_length=1, max_length=36)


class ProviderInput(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    kind: str = Field(pattern="^(openai|groq|anthropic|gemini|openai-compatible)$")
    model: str = Field(min_length=1, max_length=160)
    api_key: str = Field(min_length=1, max_length=1000)
    base_url: str = Field(default="", max_length=500)
    is_fallback: bool = False


class NoteInput(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=12000)


class ConversationInput(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    project_id: str | None = None


class PluginInstallInput(BaseModel):
    manifest: dict
    skills: list[dict] = Field(default_factory=list, max_length=50)


class MCPInput(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    url: str = Field(min_length=1, max_length=1000)
    bearer_token: str | None = Field(default=None, max_length=2000)


class MCPCallInput(BaseModel):
    tool_name: str
    arguments: dict = Field(default_factory=dict)
    confirmed: bool = False


class GitHubProposalInput(BaseModel):
    action: str = Field(pattern="^(create_branch|put_file|delete_file|create_pull_request)$")
    owner: str = Field(min_length=1, max_length=100, pattern="^[A-Za-z0-9-]+$")
    repo: str = Field(min_length=1, max_length=100, pattern="^[A-Za-z0-9_.-]+$")
    branch: str = Field(min_length=1, max_length=255)
    path: str | None = Field(default=None, max_length=1000)
    content: str | None = Field(default=None, max_length=100000)
    message: str | None = Field(default=None, max_length=500)
    base: str | None = Field(default=None, max_length=255)
    title: str | None = Field(default=None, max_length=256)
    body: str | None = Field(default=None, max_length=10000)


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ProviderError):
        return HTTPException(status_code=502, detail=redact_secrets(str(exc)))
    if isinstance(exc, GitHubError):
        return HTTPException(status_code=502, detail=redact_secrets(str(exc)))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=redact_secrets(str(exc)))
    return HTTPException(status_code=502, detail=f"Integration error: {exc.__class__.__name__}")


async def _github(db: AsyncSession) -> GitHubConnection:
    connection = await db.scalar(select(GitHubConnection).order_by(GitHubConnection.created_at.desc()))
    if connection is None:
        raise HTTPException(status_code=409, detail="Connect GitHub before using repository operations")
    return connection


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "nova-ai-agent"}


@app.get("/api/dashboard")
async def dashboard(_: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    counts = {}
    for label, model, where in [
        ("projects", Project, None),
        ("tasks", Task, None),
        ("active_tasks", Task, Task.status.in_(["queued", "planning", "running", "verifying", "awaiting_approval"])),
        ("plugins", PluginRecord, PluginRecord.enabled.is_(True)),
        ("providers", ProviderConfig, ProviderConfig.enabled.is_(True)),
    ]:
        query = select(func.count()).select_from(model)
        if where is not None:
            query = query.where(where)
        counts[label] = await db.scalar(query) or 0
    recent = list((await db.scalars(select(Task).order_by(Task.created_at.desc()).limit(6))).all())
    return {
        **counts,
        "github_connected": await db.scalar(select(func.count()).select_from(GitHubConnection)) > 0,
        "recent_tasks": [_task_json(task) for task in recent],
    }


@app.get("/api/projects")
async def list_projects(_: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    projects = list((await db.scalars(select(Project).order_by(Project.created_at.desc()))).all())
    return [_project_json(item) for item in projects]


@app.post("/api/projects", status_code=201)
async def create_project(body: ProjectInput, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    values = body.model_dump()
    values["description"] = redact_secrets(values["description"])
    values["instructions"] = redact_secrets(values["instructions"])
    project = Project(**values)
    db.add(project)
    await db.commit()
    return _project_json(project)


@app.get("/api/projects/{project_id}")
async def get_project(project_id: str, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    project = await db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    return _project_json(project)


@app.patch("/api/projects/{project_id}")
async def update_project(project_id: str, body: ProjectInput, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    project = await db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    values = body.model_dump()
    values["description"] = redact_secrets(values["description"])
    values["instructions"] = redact_secrets(values["instructions"])
    for key, value in values.items():
        setattr(project, key, value)
    await db.commit()
    return _project_json(project)


@app.delete("/api/projects/{project_id}", status_code=204)
async def delete_project(project_id: str, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    project = await db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    await db.delete(project)
    await db.commit()


@app.get("/api/projects/{project_id}/notes")
async def list_notes(project_id: str, query: str = "", _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    if not await db.get(Project, project_id):
        raise HTTPException(status_code=404, detail="Project not found")
    notes = list((await db.scalars(select(ProjectNote).where(ProjectNote.project_id == project_id).order_by(ProjectNote.created_at.desc()))).all())
    if query:
        notes = [note for note in notes if query.casefold() in f"{note.title}\n{note.content}".casefold()]
    return [_note_json(note) for note in notes]


@app.post("/api/projects/{project_id}/notes", status_code=201)
async def create_note(project_id: str, body: NoteInput, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    if not await db.get(Project, project_id):
        raise HTTPException(status_code=404, detail="Project not found")
    values = body.model_dump()
    values["title"] = redact_secrets(values["title"])
    values["content"] = redact_secrets(values["content"])
    note = ProjectNote(project_id=project_id, **values)
    db.add(note)
    await db.commit()
    return _note_json(note)


@app.delete("/api/projects/{project_id}/notes/{note_id}", status_code=204)
async def delete_note(project_id: str, note_id: str, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    note = await db.scalar(select(ProjectNote).where(ProjectNote.id == note_id, ProjectNote.project_id == project_id))
    if not note:
        raise HTTPException(status_code=404, detail="Note not found")
    await db.delete(note)
    await db.commit()


@app.get("/api/tasks")
async def list_tasks(_: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    tasks = list((await db.scalars(select(Task).order_by(Task.created_at.desc()).limit(100))).all())
    return [_task_json(task) for task in tasks]


@app.get("/api/conversations")
async def list_conversations(project_id: str | None = None, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    query = select(Conversation).order_by(Conversation.updated_at.desc()).limit(100)
    if project_id:
        query = query.where(Conversation.project_id == project_id)
    records = list((await db.scalars(query)).all())
    return [_conversation_json(item) for item in records]


@app.post("/api/conversations", status_code=201)
async def create_conversation(body: ConversationInput, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    if body.project_id and not await db.get(Project, body.project_id):
        raise HTTPException(status_code=404, detail="Project not found")
    conversation = Conversation(title=redact_secrets(body.title), project_id=body.project_id)
    db.add(conversation)
    await db.commit()
    return _conversation_json(conversation)


@app.get("/api/conversations/{conversation_id}/messages")
async def list_conversation_messages(conversation_id: str, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    if not await db.get(Conversation, conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    messages = list(
        (
            await db.scalars(
                select(ConversationMessage)
                .where(ConversationMessage.conversation_id == conversation_id)
                .order_by(ConversationMessage.created_at)
            )
        ).all()
    )
    return [_message_json(item) for item in messages]


@app.delete("/api/conversations/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: str, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    conversation = await db.get(Conversation, conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    await db.delete(conversation)
    await db.commit()


@app.post("/api/tasks", status_code=202)
async def create_task(body: TaskInput, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    if body.project_id and not await db.get(Project, body.project_id):
        raise HTTPException(status_code=404, detail="Project not found")
    if body.provider_id:
        selected_provider = await db.get(ProviderConfig, body.provider_id)
        if not selected_provider:
            raise HTTPException(status_code=404, detail="Selected provider not found")
        if not selected_provider.enabled:
            raise HTTPException(status_code=409, detail="Selected provider is disabled")
    conversation = await db.get(Conversation, body.conversation_id) if body.conversation_id else None
    if body.conversation_id and not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if conversation and conversation.project_id != body.project_id:
        raise HTTPException(status_code=422, detail="Conversation and task must use the same project context")
    if not conversation:
        conversation = Conversation(project_id=body.project_id, title=redact_secrets(body.instruction[:80]))
        db.add(conversation)
        await db.flush()
    safe_instruction = redact_secrets(body.instruction)
    conversation.updated_at = models.now_utc()
    db.add(ConversationMessage(conversation_id=conversation.id, role="user", content=safe_instruction))
    task = Task(
        instruction=safe_instruction,
        project_id=body.project_id,
        conversation_id=conversation.id,
        requested_provider_id=body.provider_id,
        status="queued",
    )
    db.add(task)
    await db.commit()
    db.add(TaskEvent(task_id=task.id, kind="status", message="Task accepted and queued", data={}))
    await db.commit()
    start_task(task.id)
    return _task_json(task)


@app.get("/api/tasks/{task_id}")
async def get_task(task_id: str, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    task = await db.get(Task, task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    events = list((await db.scalars(select(TaskEvent).where(TaskEvent.task_id == task_id).order_by(TaskEvent.created_at))).all())
    return {**_task_json(task), "events": [_event_json(item) for item in events]}


@app.post("/api/tasks/{task_id}/cancel")
async def cancel_task(task_id: str, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    task = await db.get(Task, task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if task.status in {"completed", "failed", "cancelled"}:
        raise HTTPException(status_code=409, detail=f"Task is already {task.status}")
    if task.status == "awaiting_approval":
        pending = list((await db.scalars(select(Approval).where(Approval.task_id == task_id, Approval.status == "pending"))).all())
        for approval in pending:
            approval.status = "cancelled"
        task.status = "cancelled"
        task.error = "Cancelled by user while awaiting approval"
        db.add(TaskEvent(task_id=task.id, kind="status", message=task.error, data={}))
        if task.conversation_id:
            db.add(ConversationMessage(conversation_id=task.conversation_id, role="assistant", content=task.error))
        await db.commit()
        return {"id": task_id, "status": "cancelled"}
    event = TASK_CANCEL.get(task_id)
    if event:
        event.set()
    else:
        handle = TASK_HANDLES.get(task_id)
        if handle:
            handle.cancel()
    return {"id": task_id, "status": "cancellation_requested"}


@app.get("/api/tasks/{task_id}/events")
async def stream_task_events(task_id: str, _: str = Depends(require_auth)):
    async def stream():
        seen_ids = set()
        for _ in range(600):
            async with SessionLocal() as db:
                task = await db.get(Task, task_id)
                if not task:
                    yield "event: error\ndata: {\"detail\":\"Task not found\"}\n\n"
                    return
                events = list((await db.scalars(select(TaskEvent).where(TaskEvent.task_id == task_id).order_by(TaskEvent.created_at))).all())
                for event in events:
                    if event.id in seen_ids:
                        continue
                    seen_ids.add(event.id)
                    yield f"data: {json.dumps(_event_json(event))}\n\n"
                if task.status in {"completed", "failed", "cancelled"}:
                    return
            await asyncio.sleep(1)
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/providers")
async def list_providers(_: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    providers = list(
        (await db.scalars(select(ProviderConfig).order_by(ProviderConfig.created_at, ProviderConfig.id))).all()
    )
    return [_provider_json(item) for item in providers]


@app.post("/api/providers", status_code=201)
async def create_provider(body: ProviderInput, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    try:
        encrypted = encrypt_secret(body.api_key)
    except ValueError as exc:
        raise _http_error(exc) from exc
    if body.is_fallback:
        for item in (await db.scalars(select(ProviderConfig))).all():
            item.is_fallback = False
    provider = ProviderConfig(
        name=body.name,
        kind=body.kind,
        model=body.model,
        base_url=body.base_url.rstrip("/"),
        encrypted_api_key=encrypted,
        is_fallback=body.is_fallback,
    )
    db.add(provider)
    await db.commit()
    return _provider_json(provider)


@app.post("/api/providers/{provider_id}/test")
async def test_provider(provider_id: str, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    provider = await db.get(ProviderConfig, provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="Provider not found")
    try:
        result = await complete(
            provider.kind,
            decrypt_secret(provider.encrypted_api_key),
            provider.model,
            provider.base_url,
            "Reply with exactly OK.",
            "Connection test",
        )
    except (ProviderError, ValueError) as exc:
        raise _http_error(exc) from exc
    return {
        "connected": True,
        "text_generation": "passed",
        "model_id": provider.model,
        "model_response": result[0][:120],
        "input_tokens": result[1],
        "output_tokens": result[2],
    }


@app.post("/api/providers/{provider_id}/test/connectivity")
async def test_provider_connectivity(
    provider_id: str,
    _: str = Depends(require_auth),
    db: AsyncSession = Depends(get_db),
):
    provider = await db.get(ProviderConfig, provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="Provider not found")
    try:
        models = await list_models(
            provider.kind,
            decrypt_secret(provider.encrypted_api_key),
            provider.base_url,
        )
    except (ProviderError, ValueError) as exc:
        raise _http_error(exc) from exc
    return {
        "connected": True,
        "model_discovery": "passed",
        "available_model_count": len(models),
    }


@app.patch("/api/providers/{provider_id}")
async def update_provider(
    provider_id: str,
    enabled: bool | None = None,
    is_fallback: bool | None = None,
    model: str | None = Query(default=None, min_length=1, max_length=160),
    _: str = Depends(require_auth),
    db: AsyncSession = Depends(get_db),
):
    provider = await db.get(ProviderConfig, provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="Provider not found")
    model_validation = {"status": "not_requested"}
    if model is not None:
        model = model.strip()
        if not model:
            raise HTTPException(status_code=422, detail="Model ID cannot be empty")
        try:
            available_models = await list_models(
                provider.kind,
                decrypt_secret(provider.encrypted_api_key),
                provider.base_url,
            )
        except (ProviderError, ValueError) as exc:
            model_validation = {
                "status": "unverified",
                "detail": redact_secrets(str(exc)),
            }
        else:
            if model not in available_models:
                raise HTTPException(
                    status_code=422,
                    detail=f"Model {model!r} is not currently available for provider {provider.kind}",
                )
            model_validation = {"status": "verified"}
    if enabled is not None:
        provider.enabled = enabled
    if model is not None:
        provider.model = model
    if is_fallback:
        for item in (await db.scalars(select(ProviderConfig))).all():
            item.is_fallback = item.id == provider_id
    await db.commit()
    return {**_provider_json(provider), "model_validation": model_validation}


@app.get("/api/providers/{provider_id}/models")
async def provider_models(provider_id: str, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    provider = await db.get(ProviderConfig, provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="Provider not found")
    try:
        return {"models": await list_models(provider.kind, decrypt_secret(provider.encrypted_api_key), provider.base_url)}
    except (ProviderError, ValueError) as exc:
        raise _http_error(exc) from exc


@app.delete("/api/providers/{provider_id}", status_code=204)
async def delete_provider(provider_id: str, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    provider = await db.get(ProviderConfig, provider_id)
    if not provider:
        raise HTTPException(status_code=404, detail="Provider not found")
    await db.delete(provider)
    await db.commit()


@app.get("/api/skills")
async def skills(_: str = Depends(require_auth)):
    return discover_skills()


@app.get("/api/agents")
async def agents(_: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    provider_ready = await db.scalar(select(func.count()).select_from(ProviderConfig).where(ProviderConfig.enabled.is_(True))) > 0
    return [
        {"id": "main-planner", "name": "Main Planner Agent", "icon": "✳", "description": "Breaks requests into bounded steps, selects registered tools, and coordinates specialist analysis.", "available": provider_ready}
    ] + [
        {"id": key, "name": value["name"], "icon": value["icon"], "description": value["description"], "available": provider_ready}
        for key, value in SPECIALISTS.items()
    ]


@app.get("/api/plugins")
async def plugins(_: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    records = list((await db.scalars(select(PluginRecord).order_by(PluginRecord.name))).all())
    bundled = discover_bundled_plugins()
    combined = {
        item.name: _plugin_json(item)
        for item in records
    }
    for item in bundled:
        name = item["manifest"]["name"]
        combined.setdefault(name, {"manifest": item["manifest"], "enabled": False, "trusted": item["trusted"], "source": item["source"]})
    return list(combined.values())


@app.post("/api/plugins/validate")
async def validate_plugin(body: PluginInstallInput, _: str = Depends(require_auth)):
    try:
        manifest = validate_manifest(body.manifest)
        skills_package = validate_skill_package(body.skills)
        return {"valid": True, "manifest": manifest, "skill_count": len(skills_package), "executables_enabled": False}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/plugins", status_code=201)
async def install_plugin(body: PluginInstallInput, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    try:
        manifest = validate_manifest(body.manifest)
        skills_package = validate_skill_package(body.skills)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    existing = await db.scalar(select(PluginRecord).where(PluginRecord.name == manifest["name"]))
    if existing:
        raise HTTPException(status_code=409, detail="Plugin is already installed")
    skills_package = [
        {
            **skill,
            "instructions": redact_secrets(skill["instructions"]),
            "description": redact_secrets(str(skill.get("description", ""))),
        }
        for skill in body.skills
    ]
    record = PluginRecord(
        name=manifest["name"],
        version=manifest["version"],
        description=manifest["description"],
        manifest={**manifest, "skills_package": skills_package},
        enabled=False,
        trusted=False,
    )
    db.add(record)
    await db.commit()
    return _plugin_json(record)


@app.patch("/api/plugins/{plugin_id}")
async def update_plugin(plugin_id: str, enabled: bool, trusted: bool = False, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    plugin = await db.get(PluginRecord, plugin_id)
    if not plugin:
        raise HTTPException(status_code=404, detail="Installed plugin not found")
    plugin.enabled = enabled
    plugin.trusted = trusted if enabled else plugin.trusted
    await db.commit()
    return _plugin_json(plugin)


@app.delete("/api/plugins/{plugin_id}", status_code=204)
async def remove_plugin(plugin_id: str, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    plugin = await db.get(PluginRecord, plugin_id)
    if not plugin:
        raise HTTPException(status_code=404, detail="Installed plugin not found")
    await db.delete(plugin)
    await db.commit()


@app.get("/api/mcp")
async def list_mcp_servers(_: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    servers = list((await db.scalars(select(MCPServer).order_by(MCPServer.name))).all())
    return [_mcp_json(server) for server in servers]


@app.post("/api/mcp", status_code=201)
async def add_mcp_server(body: MCPInput, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    try:
        url = validate_server_url(body.url)
        encrypted = encrypt_secret(body.bearer_token) if body.bearer_token else None
    except ValueError as exc:
        raise _http_error(exc) from exc
    if await db.scalar(select(MCPServer).where(MCPServer.name == body.name)):
        raise HTTPException(status_code=409, detail="MCP server name already exists")
    server = MCPServer(name=body.name, url=url, encrypted_token=encrypted, enabled=False)
    db.add(server)
    await db.commit()
    return _mcp_json(server)


@app.get("/api/mcp/{server_id}/tools")
async def mcp_tools(server_id: str, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    server = await db.get(MCPServer, server_id)
    if not server:
        raise HTTPException(status_code=404, detail="MCP server not found")
    try:
        token = decrypt_secret(server.encrypted_token) if server.encrypted_token else None
        tools, session_id = await discover_tools(server.url, token)
    except Exception as exc:
        raise _http_error(exc) from exc
    server.tools_json = tools
    server.session_id = session_id
    await db.commit()
    return {"server": server.name, "protocol_version": "2025-03-26", "tools": tools}


@app.post("/api/mcp/{server_id}/call")
async def call_mcp_tool(server_id: str, body: MCPCallInput, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    if not body.confirmed:
        raise HTTPException(status_code=428, detail="Explicit user confirmation is required before executing an MCP tool")
    server = await db.get(MCPServer, server_id)
    if not server or not server.enabled:
        raise HTTPException(status_code=404, detail="Enabled MCP server not found")
    try:
        token = decrypt_secret(server.encrypted_token) if server.encrypted_token else None
        if not any(tool.get("name") == body.tool_name for tool in server.tools_json):
            raise HTTPException(status_code=404, detail="Tool has not been discovered from this server")
        validate_tool_arguments(
            next(tool.get("inputSchema", {}) for tool in server.tools_json if tool.get("name") == body.tool_name),
            body.arguments,
        )
        result = await rpc(
            server.url,
            "tools/call",
            {"name": body.tool_name, "arguments": body.arguments},
            token,
            server.session_id,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise _http_error(exc) from exc
    return {"server": server.name, "tool": body.tool_name, "result": result}


@app.patch("/api/mcp/{server_id}")
async def update_mcp_server(server_id: str, enabled: bool, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    server = await db.get(MCPServer, server_id)
    if not server:
        raise HTTPException(status_code=404, detail="MCP server not found")
    server.enabled = enabled
    await db.commit()
    return _mcp_json(server)


@app.delete("/api/mcp/{server_id}", status_code=204)
async def delete_mcp_server(server_id: str, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    server = await db.get(MCPServer, server_id)
    if not server:
        raise HTTPException(status_code=404, detail="MCP server not found")
    await db.delete(server)
    await db.commit()


@app.get("/api/github/status")
async def github_status(_: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    connection = await db.scalar(select(GitHubConnection).order_by(GitHubConnection.created_at.desc()))
    return {"connected": bool(connection), "login": connection.login if connection else None, "scopes": connection.scopes.split(",") if connection and connection.scopes else []}


@app.post("/api/github/connect")
async def github_connect(_: str = Depends(require_auth)):
    settings = get_settings()
    if not settings.github_client_id or not settings.github_client_secret:
        raise HTTPException(status_code=503, detail="Configure GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET")
    state = signed_state({"nonce": secrets.token_urlsafe(24)})
    query = urlencode({"client_id": settings.github_client_id, "redirect_uri": settings.github_redirect_uri, "scope": "read:user repo", "state": state})
    return {"authorization_url": f"https://github.com/login/oauth/authorize?{query}"}


@app.get("/api/github/callback")
async def github_callback(code: str, state: str):
    verify_state(state)
    settings = get_settings()
    async with httpx.AsyncClient(timeout=20, follow_redirects=False) as client:
        response = await client.post(
            "https://github.com/login/oauth/access_token",
            headers={"Accept": "application/json"},
            json={"client_id": settings.github_client_id, "client_secret": settings.github_client_secret, "code": code, "redirect_uri": settings.github_redirect_uri, "state": state},
        )
        data = response.json()
    if not response.is_success or "access_token" not in data:
        raise HTTPException(status_code=502, detail=f"GitHub OAuth exchange failed: {data.get('error_description', data.get('error', 'unknown error'))}")
    encrypted = encrypt_secret(data["access_token"])
    async with SessionLocal() as db:
        user = await github_request(encrypted, "GET", "/user")
        old = list((await db.scalars(select(GitHubConnection))).all())
        for connection in old:
            await db.delete(connection)
        db.add(GitHubConnection(login=user["login"], encrypted_token=encrypted, scopes=data.get("scope", "")))
        await db.commit()
    return RedirectResponse(f"{settings.frontend_url.rstrip('/')}/?github=connected")


@app.delete("/api/github/connection", status_code=204)
async def disconnect_github(_: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    await db.execute(delete(GitHubConnection))
    await db.commit()


@app.get("/api/github/repositories")
async def github_repositories(_: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    connection = await _github(db)
    try:
        repos = await github_request(connection.encrypted_token, "GET", "/user/repos?per_page=100&sort=updated")
    except Exception as exc:
        raise _http_error(exc) from exc
    return [{"full_name": item["full_name"], "private": item["private"], "description": item["description"], "default_branch": item["default_branch"], "html_url": item["html_url"], "permissions": item.get("permissions")} for item in repos]


@app.get("/api/github/repos/{owner}/{repo}")
async def github_repository(owner: str, repo: str, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    connection = await _github(db)
    try:
        return await github_request(connection.encrypted_token, "GET", f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}")
    except Exception as exc:
        raise _http_error(exc) from exc


@app.get("/api/github/repos/{owner}/{repo}/file")
async def github_file(owner: str, repo: str, path: str = Query(min_length=1), ref: str | None = None, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    if path.startswith("/") or "\\" in path or ".." in path.split("/"):
        raise HTTPException(status_code=400, detail="Path must be repository-relative")
    connection = await _github(db)
    query = f"?{urlencode({'ref': ref})}" if ref else ""
    try:
        result = await github_request(connection.encrypted_token, "GET", f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/contents/{quote(path, safe='/')}{query}")
        if result.get("type") != "file":
            raise HTTPException(status_code=400, detail="Path is not a file")
        result["decoded_content"] = base64.b64decode(result.get("content", "")).decode("utf-8", errors="replace")[:200000]
        result["untrusted_content"] = True
        return result
    except Exception as exc:
        raise _http_error(exc) from exc


@app.get("/api/github/search")
async def github_search(q: str = Query(min_length=1, max_length=200), _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    connection = await _github(db)
    try:
        return await github_request(connection.encrypted_token, "GET", f"/search/code?{urlencode({'q': q})}")
    except Exception as exc:
        raise _http_error(exc) from exc


@app.get("/api/github/repos/{owner}/{repo}/pulls")
async def github_pulls(owner: str, repo: str, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    connection = await _github(db)
    try:
        return await github_request(connection.encrypted_token, "GET", f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/pulls?state=all&per_page=50")
    except Exception as exc:
        raise _http_error(exc) from exc


@app.get("/api/github/repos/{owner}/{repo}/pulls/{number}/review")
async def github_pull_review(owner: str, repo: str, number: int, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    connection = await _github(db)
    try:
        pull, files = await asyncio.gather(
            github_request(connection.encrypted_token, "GET", f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/pulls/{number}"),
            github_request(connection.encrypted_token, "GET", f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/pulls/{number}/files?per_page=100"),
        )
    except Exception as exc:
        raise _http_error(exc) from exc
    return {
        "number": pull["number"],
        "title": pull["title"],
        "state": pull["state"],
        "merged": pull.get("merged", False),
        "mergeable": pull.get("mergeable"),
        "html_url": pull["html_url"],
        "files": [
            {
                "filename": item["filename"],
                "status": item["status"],
                "additions": item["additions"],
                "deletions": item["deletions"],
                "patch": item.get("patch", "")[:20000],
                "untrusted": True,
            }
            for item in files
        ],
    }


@app.post("/api/github/proposals", status_code=201)
async def github_proposal(body: GitHubProposalInput, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    if body.action in {"put_file", "delete_file"} and (not body.path or body.path.startswith("/") or "\\" in body.path or ".." in body.path.split("/")):
        raise HTTPException(status_code=422, detail="A safe repository-relative path is required")
    if body.action == "put_file" and body.content is None:
        raise HTTPException(status_code=422, detail="File content is required")
    if body.action == "create_branch" and not body.base:
        raise HTTPException(status_code=422, detail="Base branch is required to create a branch")
    if body.action == "create_pull_request" and (not body.title or not body.base):
        raise HTTPException(status_code=422, detail="Pull request title and base branch are required")
    payload = body.model_dump(exclude_none=True)
    if any(redact_secrets(str(value)) != str(value) for value in (payload.get("content"), payload.get("body")) if value is not None):
        raise HTTPException(status_code=422, detail="Remove credential-like values from GitHub proposal content")
    approval = Approval(action=body.action, target=f"{body.owner}/{body.repo}:{body.branch}", payload=payload)
    db.add(approval)
    await db.commit()
    return {"id": approval.id, "status": approval.status, "target": approval.target, "proposed_changes": payload, "requires_approval": True}


@app.get("/api/approvals")
async def list_approvals(_: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    records = list((await db.scalars(select(Approval).order_by(Approval.created_at.desc()).limit(100))).all())
    return [_approval_json(item) for item in records]


@app.post("/api/approvals/{approval_id}/execute")
async def execute_approval(approval_id: str, confirmed: bool = False, _: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    if not confirmed:
        raise HTTPException(status_code=428, detail="Explicit confirmation is required")
    approval = await db.get(Approval, approval_id)
    if not approval:
        raise HTTPException(status_code=404, detail="Approval not found")
    if approval.status != "pending":
        raise HTTPException(status_code=409, detail=f"Approval is already {approval.status}")
    payload = approval.payload
    connection = None
    server = None
    if approval.action == "mcp_call":
        server = await db.get(MCPServer, payload["server_id"])
        if not server or not server.enabled:
            raise HTTPException(status_code=404, detail="Enabled MCP server for this approval was not found")
        if not any(tool.get("name") == payload["tool_name"] for tool in server.tools_json):
            raise HTTPException(status_code=409, detail="MCP tool is no longer present in the discovered server schema")
    else:
        connection = await _github(db)
    approval.status = "executing"
    await db.commit()
    owner, repo, branch = payload.get("owner"), payload.get("repo"), payload.get("branch")
    try:
        if approval.action == "mcp_call":
            token = decrypt_secret(server.encrypted_token) if server.encrypted_token else None
            result = await rpc(
                server.url,
                "tools/call",
                {"name": payload["tool_name"], "arguments": payload["arguments"]},
                token,
                server.session_id,
            )
            if result.get("isError"):
                raise RuntimeError("MCP server reported that tool execution failed")
        elif approval.action == "create_branch":
            owner_path, repo_path = quote(owner, safe=""), quote(repo, safe="")
            base_ref = quote(payload["base"], safe="/")
            source = await github_request(connection.encrypted_token, "GET", f"/repos/{owner_path}/{repo_path}/git/ref/heads/{base_ref}")
            result = await github_request(connection.encrypted_token, "POST", f"/repos/{owner_path}/{repo_path}/git/refs", {"ref": f"refs/heads/{branch}", "sha": source["object"]["sha"]})
        elif approval.action in {"put_file", "delete_file"}:
            endpoint = f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/contents/{quote(payload['path'], safe='/')}"
            existing = None
            try:
                existing = await github_request(connection.encrypted_token, "GET", f"{endpoint}?{urlencode({'ref': branch})}")
            except GitHubError as exc:
                if "HTTP 404" not in str(exc):
                    raise
            contents = {
                "message": payload.get("message") or f"{'Update' if existing else 'Add'} {payload['path']}",
                "branch": branch,
            }
            if existing:
                contents["sha"] = existing["sha"]
            if approval.action == "put_file":
                contents["content"] = base64.b64encode(payload["content"].encode()).decode()
                result = await github_request(connection.encrypted_token, "PUT", endpoint, contents)
            else:
                if not existing:
                    raise HTTPException(status_code=404, detail="Cannot delete a file that does not exist on the target branch")
                result = await github_request(connection.encrypted_token, "DELETE", endpoint, contents)
        elif approval.action == "create_pull_request":
            result = await github_request(
                connection.encrypted_token,
                "POST",
                f"/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/pulls",
                {"title": payload["title"], "head": branch, "base": payload["base"], "body": payload.get("body", "")},
            )
        else:
            raise HTTPException(status_code=400, detail="Unsupported GitHub action")
    except HTTPException as exc:
        approval.status = "failed"
        approval.result = {"error": redact_secrets(str(exc.detail))}
        if approval.task_id:
            task = await db.get(Task, approval.task_id)
            if task:
                task.status = "failed"
                task.error = redact_secrets(str(exc.detail))[:1000]
                db.add(TaskEvent(task_id=task.id, kind="error", message=task.error, data={}))
                if task.conversation_id:
                    db.add(ConversationMessage(conversation_id=task.conversation_id, role="assistant", content=f"Task failed: {task.error}"))
        await db.commit()
        raise
    except Exception as exc:
        approval.status = "failed"
        approval.result = {"error": redact_secrets(str(exc))[:500]}
        if approval.task_id:
            task = await db.get(Task, approval.task_id)
            if task:
                task.status = "failed"
                task.error = redact_secrets(str(exc))[:1000]
                db.add(TaskEvent(task_id=task.id, kind="error", message=task.error, data={}))
                if task.conversation_id:
                    db.add(ConversationMessage(conversation_id=task.conversation_id, role="assistant", content=f"Task failed: {task.error}"))
        await db.commit()
        raise _http_error(exc) from exc
    approval.status = "executed"
    if approval.action == "mcp_call":
        serialized = redact_secrets(json.dumps(result, ensure_ascii=False))
        safe_result = json.loads(serialized) if len(serialized) <= 20000 else {"truncated": True, "preview": serialized[:19900]}
        task = await db.get(Task, approval.task_id) if approval.task_id else None
        if task:
            task.status = "completed"
            task.result = f"Approved MCP tool {payload['tool_name']} returned: {serialized[:12000]}"
            if task.conversation_id:
                db.add(
                    ConversationMessage(
                        conversation_id=task.conversation_id,
                        role="assistant",
                        content=task.result,
                    )
                )
            db.add(
                TaskEvent(
                    task_id=task.id,
                    kind="tool_result",
                    message=f"Approved MCP tool {payload['tool_name']} completed",
                    data={"result": safe_result},
                )
            )
        approval.result = {"verified": True, "result": safe_result}
    else:
        approval.result = {
            "html_url": result.get("html_url"),
            "sha": result.get("commit", {}).get("sha") or result.get("object", {}).get("sha"),
            "number": result.get("number"),
            "verified": bool(result.get("html_url") or result.get("commit") or result.get("object")),
        }
        if approval.task_id:
            task = await db.get(Task, approval.task_id)
            if task:
                task.status = "completed"
                task.result = f"Approved GitHub {approval.action} completed on {approval.target}; verified result: {json.dumps(approval.result)}"
                db.add(TaskEvent(task_id=task.id, kind="tool_result", message="Approved GitHub change completed", data=approval.result))
                if task.conversation_id:
                    db.add(ConversationMessage(conversation_id=task.conversation_id, role="assistant", content=task.result[:12000]))
    await db.commit()
    return _approval_json(approval)


@app.get("/api/usage")
async def usage(_: str = Depends(require_auth), db: AsyncSession = Depends(get_db)):
    tasks = list((await db.scalars(select(Task).order_by(Task.created_at.desc()).limit(500))).all())
    return {
        "tasks": len(tasks),
        "completed": sum(task.status == "completed" for task in tasks),
        "failed": sum(task.status == "failed" for task in tasks),
        "input_tokens": sum(task.input_tokens for task in tasks),
        "output_tokens": sum(task.output_tokens for task in tasks),
        "activity": [_task_json(task) for task in tasks[:20]],
    }


def _project_json(project: Project) -> dict:
    return {"id": project.id, "name": project.name, "description": project.description, "instructions": project.instructions, "github_repo": project.github_repo, "created_at": project.created_at}


def _task_json(task: Task) -> dict:
    return {
        "id": task.id,
        "project_id": task.project_id,
        "conversation_id": task.conversation_id,
        "instruction": task.instruction,
        "status": task.status,
        "plan": task.plan,
        "result": task.result,
        "error": task.error,
        "requested_provider_id": task.requested_provider_id,
        "requested_model_id": task.requested_model_id,
        "provider_id": task.provider_id,
        "model_id": task.model_id,
        "input_tokens": task.input_tokens,
        "output_tokens": task.output_tokens,
        "created_at": task.created_at,
        "updated_at": task.updated_at,
    }


def _conversation_json(conversation: Conversation) -> dict:
    return {"id": conversation.id, "project_id": conversation.project_id, "title": conversation.title, "created_at": conversation.created_at, "updated_at": conversation.updated_at}


def _message_json(message: ConversationMessage) -> dict:
    return {"id": message.id, "role": message.role, "content": message.content, "created_at": message.created_at}


def _event_json(event: TaskEvent) -> dict:
    return {"id": event.id, "kind": event.kind, "message": event.message, "data": event.data, "created_at": event.created_at}


def _provider_json(provider: ProviderConfig) -> dict:
    return {
        "id": provider.id,
        "name": provider.name,
        "kind": provider.kind,
        "model": provider.model,
        "base_url": redact_secrets(provider.base_url),
        "enabled": provider.enabled,
        "is_fallback": provider.is_fallback,
        "has_key": bool(provider.encrypted_api_key),
    }


def _note_json(note: ProjectNote) -> dict:
    return {"id": note.id, "project_id": note.project_id, "title": note.title, "content": note.content, "created_at": note.created_at}


def _plugin_json(plugin: PluginRecord) -> dict:
    return {"id": plugin.id, "manifest": {key: value for key, value in plugin.manifest.items() if key != "skills_package"}, "enabled": plugin.enabled, "trusted": plugin.trusted, "source": "installed"}


def _mcp_json(server: MCPServer) -> dict:
    return {"id": server.id, "name": server.name, "url": server.url, "enabled": server.enabled, "has_token": bool(server.encrypted_token), "status": "discovered" if server.tools_json else "configured", "tool_count": len(server.tools_json or [])}


def _approval_json(approval: Approval) -> dict:
    return {"id": approval.id, "action": approval.action, "target": approval.target, "payload": approval.payload, "status": approval.status, "result": approval.result, "task_id": approval.task_id, "created_at": approval.created_at}


app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets", check_dir=False), name="assets")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(WEB_DIR / "index.html")
