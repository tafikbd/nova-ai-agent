const state = {
  token: localStorage.getItem("nova-token") || "",
  base: localStorage.getItem("nova-api-url") || "",
  projects: [],
  providers: [],
  currentTask: null,
};
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const API = () => (state.base || location.origin).replace(/\/+$/, "");
let toastTimer;

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}
function when(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? "—" : date.toLocaleString();
}
function toast(message, error = false) {
  const node = $("#toast");
  node.textContent = message;
  node.classList.toggle("error", error);
  node.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => node.classList.add("hidden"), 4500);
}
async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  headers.set("Authorization", `Bearer ${state.token}`);
  if (options.body && !(options.body instanceof FormData)) headers.set("Content-Type", "application/json");
  let response;
  try {
    response = await fetch(`${API()}${path}`, { ...options, headers });
  } catch (error) {
    throw new Error(`Could not connect to NOVA API at ${API()}: ${error.message}`);
  }
  const text = await response.text();
  let data;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!response.ok) {
    const reason = typeof data === "object" && data ? data.detail || data.message : data;
    throw new Error(reason || `Request failed (${response.status})`);
  }
  return data;
}
function jsonBody(value) { return JSON.stringify(value); }
function formValues(form) { return Object.fromEntries(new FormData(form).entries()); }
function setSelect(select, rows, label, empty = "Select a project") {
  if (!select) return;
  const prior = select.value;
  select.innerHTML = `<option value="">${esc(empty)}</option>` + rows.map((row) => `<option value="${esc(row.id)}">${esc(label(row))}</option>`).join("");
  if (rows.some((row) => row.id === prior)) select.value = prior;
}
function statusPill(status) { return `<span class="status-pill ${esc(status)}">${esc(String(status || "unknown").replaceAll("_", " "))}</span>`; }
function go(page) {
  const target = $(`#section-${page}`);
  if (!target) return;
  $$(".page-section").forEach((section) => section.classList.add("hidden"));
  target.classList.remove("hidden");
  $$(".nav-link").forEach((item) => item.classList.toggle("active", item.dataset.nav === page));
  $("#page-title").textContent = $(".nav-link.active")?.textContent.trim() || page;
  $(".sidebar").classList.remove("open");
  loadPage(page).catch((error) => toast(error.message, true));
}
async function loadPage(page) {
  const loaders = {
    dashboard: loadDashboard, workspace: loadWorkspace, projects: loadProjects,
    github: loadGitHub, tasks: loadTasks, agents: loadAgents, plugins: loadPlugins,
    skills: loadSkills, mcp: loadMCP, models: loadProviders, memory: loadMemory,
    usage: loadUsage, security: loadSecurity, settings: loadSettings,
  };
  if (loaders[page]) await loaders[page]();
}
function showApp() {
  $("#login").classList.add("hidden");
  $("#app").classList.remove("hidden");
  $("#connection-status").textContent = "API connected";
  go("dashboard");
}
async function validateSession() {
  if (!state.token) return false;
  try {
    await api("/api/dashboard");
    return true;
  } catch {
    return false;
  }
}

$("#login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const token = $("#api-token").value.trim();
  const base = $("#api-url").value.trim().replace(/\/+$/, "");
  const error = $("#login-error");
  error.textContent = "";
  state.token = token;
  state.base = base;
  try {
    await api("/api/dashboard");
    localStorage.setItem("nova-token", token);
    if (base) localStorage.setItem("nova-api-url", base);
    else localStorage.removeItem("nova-api-url");
    showApp();
  } catch (reason) {
    state.token = "";
    error.textContent = reason.message;
  }
});
$("#api-token").value = state.token;
$("#api-url").value = state.base;
$("#settings-api-url").value = state.base;
if (state.token) validateSession().then((ok) => ok ? showApp() : (state.token = "", localStorage.removeItem("nova-token")));
$("#logout").addEventListener("click", () => $("#clear-session").click());
$("#clear-session").addEventListener("click", () => {
  localStorage.removeItem("nova-token");
  state.token = "";
  $("#app").classList.add("hidden");
  $("#login").classList.remove("hidden");
});
$("#settings-form").addEventListener("submit", (event) => {
  event.preventDefault();
  state.base = $("#settings-api-url").value.trim().replace(/\/+$/, "");
  if (state.base) localStorage.setItem("nova-api-url", state.base);
  else localStorage.removeItem("nova-api-url");
  toast("API base URL saved for this browser.");
});
$("#navigation").addEventListener("click", (event) => {
  const button = event.target.closest("[data-nav]");
  if (button) go(button.dataset.nav);
});
document.body.addEventListener("click", (event) => {
  const button = event.target.closest("[data-go]");
  if (button) go(button.dataset.go);
});
$("#mobile-menu").addEventListener("click", () => $(".sidebar").classList.toggle("open"));

async function loadDashboard() {
  const data = await api("/api/dashboard");
  const cards = [
    ["Projects", data.projects, "▤", "Created in this workspace"],
    ["All tasks", data.tasks, "◷", `${data.active_tasks} currently active`],
    ["Enabled models", data.providers, "⏣", "Configured model providers"],
    ["Enabled plugins", data.plugins, "◈", `GitHub ${data.github_connected ? "connected" : "not connected"}`],
  ];
  $("#dashboard-metrics").innerHTML = cards.map(([name, value, icon, note]) => `<div class="metric-card"><div class="metric-top">${esc(name)}<span class="metric-icon">${icon}</span></div><div class="metric-value">${Number(value)}</div><div class="metric-note">${esc(note)}</div></div>`).join("");
  $("#recent-tasks").innerHTML = data.recent_tasks.length ? data.recent_tasks.map((task) => `<button class="list-row task-open" data-id="${esc(task.id)}"><span class="row-main"><span class="row-title">${esc(task.instruction)}</span><span class="row-sub">${esc(when(task.created_at))}</span></span>${statusPill(task.status)}</button>`).join("") : `<div class="empty-state">No tasks recorded yet. Start one from AI Workspace.</div>`;
  $$(".task-open", $("#recent-tasks")).forEach((row) => row.addEventListener("click", () => inspectTask(row.dataset.id)));
}
async function loadProjects() {
  state.projects = await api("/api/projects");
  $("#project-list").innerHTML = state.projects.length ? state.projects.map((project) => `<article class="project-card"><h3>${esc(project.name)}</h3><p>${esc(project.description || "No description provided.")}</p><p>${esc(project.instructions || "No agent instructions configured.")}</p><div class="card-footer"><small>${esc(project.github_repo || "No GitHub repository linked")}</small><div class="row-actions"><button class="text-button project-memory" data-id="${esc(project.id)}">Memory</button><button class="text-button project-delete" data-id="${esc(project.id)}">Delete</button></div></div></article>`).join("") : `<div class="empty-state span-two">No projects yet. Create one to retain project-specific instructions and notes.</div>`;
  const options = state.projects.map((item) => ({ id: item.id, name: item.name }));
  setSelect($("#task-project"), options, (item) => item.name, "No project selected");
  setSelect($("#memory-project"), options, (item) => item.name, "Choose a project");
  $$(".project-memory").forEach((button) => button.addEventListener("click", () => { $("#memory-project").value = button.dataset.id; go("memory"); }));
  $$(".project-delete").forEach((button) => button.addEventListener("click", async () => {
    if (!confirm("Delete this project and its project notes?")) return;
    try { await api(`/api/projects/${button.dataset.id}`, { method: "DELETE" }); toast("Project deleted."); await loadProjects(); }
    catch (error) { toast(error.message, true); }
  }));
}
$("#project-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const data = formValues(form);
  try {
    await api("/api/projects", { method: "POST", body: jsonBody(data) });
    form.reset(); toast("Project created."); await loadProjects();
  } catch (error) { toast(error.message, true); }
});

async function loadWorkspace() {
  await Promise.all([loadProjects(), loadProviders(), loadConversations()]);
}
async function loadConversations() {
  const projectId = $("#task-project").value;
  const query = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
  const conversations = await api(`/api/conversations${query}`);
  setSelect($("#task-conversation"), conversations, (item) => `${item.title} · ${when(item.updated_at)}`, "New conversation");
  if ($("#task-conversation").value) await loadConversationMessages();
}
async function loadConversationMessages() {
  const id = $("#task-conversation").value;
  if (!id) {
    $("#conversation-history").classList.add("empty-state");
    $("#conversation-history").innerHTML = "Select or create a conversation to view its history.";
    return;
  }
  const messages = await api(`/api/conversations/${id}/messages`);
  $("#conversation-history").classList.remove("empty-state");
  $("#conversation-history").innerHTML = messages.length ? messages.map((message) => `<div class="list-row"><span class="row-main"><span class="row-title">${esc(message.role === "user" ? "You" : "NOVA")}</span><span class="row-sub">${esc(when(message.created_at))}</span><div class="note-content">${esc(message.content)}</div></span></div>`).join("") : `<div class="empty-state">No messages in this conversation yet.</div>`;
}
$("#task-project").addEventListener("change", () => loadConversations().catch((error) => toast(error.message, true)));
$("#task-conversation").addEventListener("change", () => loadConversationMessages().catch((error) => toast(error.message, true)));
$("#new-conversation").addEventListener("click", async () => {
  const title = prompt("Name this conversation:");
  if (!title?.trim()) return;
  try {
    const conversation = await api("/api/conversations", { method: "POST", body: jsonBody({ title: title.trim(), project_id: $("#task-project").value || null }) });
    await loadConversations();
    $("#task-conversation").value = conversation.id;
    await loadConversationMessages();
  } catch (error) { toast(error.message, true); }
});
$("#delete-conversation").addEventListener("click", async () => {
  const id = $("#task-conversation").value;
  if (!id) return toast("Select a conversation to delete.", true);
  if (!confirm("Delete this conversation and its stored messages? Task records remain, but the conversation link will be removed.")) return;
  try {
    await api(`/api/conversations/${id}`, { method: "DELETE" });
    await loadConversations();
    toast("Conversation and messages deleted.");
  } catch (error) { toast(error.message, true); }
});
$("#task-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const instruction = $("#task-instruction").value.trim();
  if (!instruction) return;
  $("#current-task-status").textContent = "Submitting task…";
  $("#task-result").classList.add("hidden");
  try {
    const task = await api("/api/tasks", { method: "POST", body: jsonBody({
      instruction,
      project_id: $("#task-project").value || null,
      conversation_id: $("#task-conversation").value || null,
      provider_id: $("#task-provider").value || null,
    }) });
    state.currentTask = task.id;
    await loadConversations();
    $("#task-conversation").value = task.conversation_id || "";
    await loadConversationMessages();
    $("#task-plan").innerHTML = `<div class="empty-state">Task queued. Waiting for the planner…</div>`;
    await watchTask(task.id);
  } catch (error) { $("#current-task-status").textContent = error.message; toast(error.message, true); }
});
async function watchTask(id) {
  for (let attempt = 0; attempt < 310; attempt += 1) {
    try {
      const task = await api(`/api/tasks/${id}`);
      renderTask(task);
      if (["completed", "failed", "cancelled", "awaiting_approval"].includes(task.status)) {
        if (task.conversation_id && $("#task-conversation").value === task.conversation_id) await loadConversationMessages();
        return;
      }
    } catch (error) { $("#current-task-status").textContent = error.message; return; }
    await new Promise((resolve) => setTimeout(resolve, 1200));
  }
}
function renderTask(task) {
  const route = task.model_id
    ? `Provider ${task.provider_id} · model ${task.model_id}`
    : `Requested provider ${task.requested_provider_id || "default"}`;
  $("#current-task-status").innerHTML = `${statusPill(task.status)} <span class="row-sub">${esc(route)}${task.error ? ` · ${esc(task.error)}` : ""}</span>`;
  const plan = Array.isArray(task.plan) ? task.plan : [];
  const events = task.events || [];
  $("#task-plan").innerHTML = plan.length ? plan.map((step, index) => {
    const related = events.filter((item) => item.data?.step === index + 1);
    return `<div class="plan-step"><span class="step-index">${index + 1}</span><div class="step-body"><div class="step-title">${esc(step.title || "Execution step")}</div><div class="step-detail">${esc(step.reason || step.tool || "Analysis")}${related.length ? ` · ${esc(related.map((item) => item.message).join(" → "))}` : ""}</div></div></div>`;
  }).join("") : `<div class="empty-state">Waiting for plan creation.</div>`;
  const result = $("#task-result");
  if (task.result || task.error || events.length) {
    result.classList.remove("hidden");
    result.innerHTML = `<strong>Execution log</strong><br>${events.map((item) => `${esc(when(item.created_at))} · ${esc(item.kind)} · ${esc(item.message)}`).join("<br>")}${task.status === "awaiting_approval" ? `<hr><button class="button primary" data-go="github">Review pending tool approval</button>` : ""}${task.result ? `<hr><strong>Result</strong><br>${esc(task.result)}` : ""}${task.error ? `<hr><strong class="error-text">Task error</strong><br>${esc(task.error)}` : ""}${!["completed", "failed", "cancelled", "awaiting_approval"].includes(task.status) ? `<hr><button class="button secondary cancel-task">Cancel task</button>` : ""}`;
    $(".cancel-task", result)?.addEventListener("click", async () => {
      try { await api(`/api/tasks/${task.id}/cancel`, { method: "POST" }); toast("Cancellation requested."); }
      catch (error) { toast(error.message, true); }
    });
  }
}
async function inspectTask(id) {
  go("workspace");
  try { const task = await api(`/api/tasks/${id}`); state.currentTask = id; renderTask(task); }
  catch (error) { toast(error.message, true); }
}
async function loadTasks() {
  const tasks = await api("/api/tasks");
  $("#task-list").innerHTML = tasks.length ? tasks.map((task) => `<button class="list-row task-open" data-id="${esc(task.id)}"><span class="row-main"><span class="row-title">${esc(task.instruction)}</span><span class="row-sub">${esc(when(task.created_at))} · ${Number(task.input_tokens) + Number(task.output_tokens)} model-reported tokens${task.model_id ? ` · ${esc(task.model_id)}` : ""}</span></span>${statusPill(task.status)}</button>`).join("") : `<div class="empty-state">No tasks have been submitted.</div>`;
  $$(".task-open", $("#task-list")).forEach((row) => row.addEventListener("click", () => inspectTask(row.dataset.id)));
}

async function loadProviders() {
  state.providers = await api("/api/providers");
  $("#provider-list").innerHTML = state.providers.length ? state.providers.map((provider) => `<div class="list-row"><span class="row-main"><span class="row-title">${esc(provider.name)}</span><span class="row-sub">${esc(provider.kind)} · ${esc(provider.model)} · credential ${provider.has_key ? "stored" : "missing"} ${provider.is_fallback ? "· fallback" : ""}</span></span>${statusPill(provider.enabled ? "enabled" : "disabled")}<span class="row-actions"><button class="button secondary provider-connectivity" data-id="${esc(provider.id)}">Test API</button><button class="button secondary provider-test" data-id="${esc(provider.id)}">Test text</button>${["groq", "openai", "openai-compatible", "anthropic", "gemini"].includes(provider.kind) ? `<button class="text-button provider-models" data-id="${esc(provider.id)}" data-model="${esc(provider.model)}">Choose model</button><select class="provider-model hidden" data-id="${esc(provider.id)}" aria-label="Available models"></select><button class="text-button provider-model-save hidden" data-id="${esc(provider.id)}">Save model</button>` : ""}<button class="text-button provider-toggle" data-id="${esc(provider.id)}" data-enabled="${provider.enabled}">${provider.enabled ? "Disable" : "Enable"}</button><button class="text-button provider-delete" data-id="${esc(provider.id)}">Delete</button></span></div>`).join("") : `<div class="empty-state">No provider configured. Add one above. Credentials are encrypted by the backend.</div>`;
  setSelect($("#task-provider"), state.providers.filter((item) => item.enabled), (item) => `${item.name} — ${item.model}`, "Default enabled provider");
  $$(".provider-connectivity").forEach((button) => button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      const result = await api(`/api/providers/${button.dataset.id}/test/connectivity`, { method: "POST" });
      toast(`API connected; ${result.available_model_count} models discovered.`);
    } catch (error) { toast(error.message, true); }
    finally { button.disabled = false; }
  }));
  $$(".provider-test").forEach((button) => button.addEventListener("click", async () => {
    button.disabled = true;
    try { const result = await api(`/api/providers/${button.dataset.id}/test`, { method: "POST" }); toast(`Connected. Provider replied: ${result.model_response}`); }
    catch (error) { toast(error.message, true); }
    finally { button.disabled = false; }
  }));
  $$(".provider-models").forEach((button) => button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      const { models } = await api(`/api/providers/${button.dataset.id}/models`);
      const select = $(`.provider-model[data-id="${CSS.escape(button.dataset.id)}"]`);
      select.innerHTML = models.map((model) => `<option value="${esc(model)}">${esc(model)}</option>`).join("");
      if (models.includes(button.dataset.model)) select.value = button.dataset.model;
      select.classList.remove("hidden");
      $(`.provider-model-save[data-id="${CSS.escape(button.dataset.id)}"]`).classList.remove("hidden");
    } catch (error) { toast(error.message, true); }
    finally { button.disabled = false; }
  }));
  $$(".provider-model-save").forEach((button) => button.addEventListener("click", async () => {
    const select = $(`.provider-model[data-id="${CSS.escape(button.dataset.id)}"]`);
    try {
      const updated = await api(`/api/providers/${button.dataset.id}?model=${encodeURIComponent(select.value)}`, { method: "PATCH" });
      toast(updated.model_validation?.status === "verified" ? "Provider model validated and updated." : `Model updated but not verified: ${updated.model_validation?.detail || "model discovery is unavailable"}.`);
      await loadProviders();
    } catch (error) { toast(error.message, true); }
  }));
  $$(".provider-toggle").forEach((button) => button.addEventListener("click", async () => {
    try { await api(`/api/providers/${button.dataset.id}?enabled=${button.dataset.enabled !== "true"}`, { method: "PATCH" }); await loadProviders(); }
    catch (error) { toast(error.message, true); }
  }));
  $$(".provider-delete").forEach((button) => button.addEventListener("click", async () => {
    if (!confirm("Delete this provider configuration and its encrypted API key?")) return;
    try { await api(`/api/providers/${button.dataset.id}`, { method: "DELETE" }); await loadProviders(); }
    catch (error) { toast(error.message, true); }
  }));
}
$("#provider-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const values = formValues(form);
  values.is_fallback = form.elements.is_fallback.checked;
  try {
    await api("/api/providers", { method: "POST", body: jsonBody(values) });
    form.reset(); toast("Provider credentials stored encrypted."); await loadProviders();
  } catch (error) { toast(error.message, true); }
});

async function loadGitHub() {
  const status = await api("/api/github/status");
  $("#github-status").textContent = status.connected ? `Connected as ${status.login}. Granted scopes: ${status.scopes.join(", ") || "not reported"}.` : "Not connected. Configure a GitHub OAuth App on the backend, then authorize access.";
  $("#github-connect").classList.toggle("hidden", status.connected);
  $("#github-disconnect").classList.toggle("hidden", !status.connected);
  if (status.connected) await Promise.all([loadRepositories(), loadApprovals()]);
  else $("#repo-list").textContent = "Connect GitHub to load repositories.";
}
$("#github-connect").addEventListener("click", async () => {
  try { const result = await api("/api/github/connect", { method: "POST" }); location.href = result.authorization_url; }
  catch (error) { toast(error.message, true); }
});
$("#github-disconnect").addEventListener("click", async () => {
  if (!confirm("Disconnect GitHub and remove the encrypted OAuth token?")) return;
  try { await api("/api/github/connection", { method: "DELETE" }); toast("GitHub disconnected."); await loadGitHub(); }
  catch (error) { toast(error.message, true); }
});
$("#refresh-repos").addEventListener("click", () => loadRepositories().catch((error) => toast(error.message, true)));
async function loadRepositories() {
  const repos = await api("/api/github/repositories");
  $("#repo-list").innerHTML = repos.length ? repos.map((repo) => `<div class="list-row"><span class="row-main"><span class="row-title"><a class="repo-link" target="_blank" rel="noopener noreferrer" href="${esc(repo.html_url)}">${esc(repo.full_name)}</a></span><span class="row-sub">${repo.private ? "Private" : "Public"} · ${esc(repo.default_branch)}${repo.description ? ` · ${esc(repo.description)}` : ""}</span></span></div>`).join("") : `<div class="empty-state">GitHub returned no accessible repositories.</div>`;
}
$("#github-inspect-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const values = formValues(event.currentTarget);
  const [owner, repo] = values.repository.split("/");
  if (!owner || !repo) return toast("Use owner/repository format.", true);
  try {
    const file = await api(`/api/github/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/file?path=${encodeURIComponent(values.path)}${values.ref ? `&ref=${encodeURIComponent(values.ref)}` : ""}`);
    $("#github-inspect-result").textContent = file.decoded_content;
    $("#github-inspect-result").classList.remove("hidden");
  } catch (error) { toast(error.message, true); }
});
$("#pulls-button").addEventListener("click", async () => {
  const [owner, repo] = $("#github-inspect-form").elements.repository.value.split("/");
  if (!owner || !repo) return toast("Enter repository as owner/repository.", true);
  try {
    const pulls = await api(`/api/github/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/pulls`);
    $("#github-pull-list").innerHTML = pulls.length ? pulls.map((item) => `<div class="list-row"><span class="row-main"><span class="row-title">#${Number(item.number)} · ${esc(item.title)}</span><span class="row-sub">${esc(item.state)} · ${item.merged ? "merged" : "not merged"}</span></span><button class="button secondary pull-review" data-number="${Number(item.number)}">Review changes</button></div>`).join("") : `<div class="empty-state">No pull requests found.</div>`;
    $$(".pull-review").forEach((button) => button.addEventListener("click", async () => {
      try {
        const review = await api(`/api/github/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/pulls/${button.dataset.number}/review`);
        $("#github-inspect-result").textContent = JSON.stringify(review, null, 2);
        $("#github-inspect-result").classList.remove("hidden");
      } catch (error) { toast(error.message, true); }
    }));
  } catch (error) { toast(error.message, true); }
});
$("#github-search-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = event.currentTarget.elements.query.value.trim();
  try {
    const data = await api(`/api/github/search?q=${encodeURIComponent(query)}`);
    $("#github-search-results").innerHTML = data.items?.length ? data.items.map((item) => `<div class="list-row"><span class="row-main"><span class="row-title">${esc(item.repository?.full_name || "")}/${esc(item.path)}</span><span class="row-sub">${esc(item.name)}</span></span><a class="text-button" target="_blank" rel="noopener noreferrer" href="${esc(item.html_url)}">Open</a></div>`).join("") : `<div class="empty-state">GitHub search returned no matches.</div>`;
  } catch (error) { toast(error.message, true); }
});
$("#github-proposal-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const values = formValues(event.currentTarget);
  const [owner, repo] = values.repository.split("/");
  if (!owner || !repo) return toast("Use owner/repository format.", true);
  const payload = {
    action: values.action, owner, repo, branch: values.branch, path: values.path || null,
    content: values.content || null, message: values.message || null, base: values.base || null,
    title: values.action === "create_pull_request" ? values.message : null, body: values.body || null,
  };
  try {
    const proposal = await api("/api/github/proposals", { method: "POST", body: jsonBody(payload) });
    toast(`Proposal ${proposal.id} created. Review it before execution.`);
    await loadApprovals();
  } catch (error) { toast(error.message, true); }
});
async function loadApprovals() {
  const approvals = await api("/api/approvals");
  const html = approvals.length ? approvals.map((item) => `<div class="list-row"><span class="row-main"><span class="row-title">${esc(item.action.replaceAll("_", " "))} · ${esc(item.target)}</span><span class="row-sub">${esc(when(item.created_at))} · ${esc(JSON.stringify(item.payload))}</span></span>${statusPill(item.status)}${item.status === "pending" ? `<button class="button primary approval-run" data-id="${esc(item.id)}">Review &amp; execute</button>` : ""}</div>`).join("") : `<div class="empty-state">No GitHub write proposals.</div>`;
  $("#approval-list").innerHTML = html;
  $("#security-approvals").innerHTML = html;
  $$(".approval-run").forEach((button) => button.addEventListener("click", async () => {
    const proposal = approvals.find((item) => item.id === button.dataset.id);
    if (!proposal) return;
    const reviewed = confirm(`Review proposed ${proposal.action} in ${proposal.target}:\n\n${JSON.stringify(proposal.payload, null, 2)}\n\nExecute this exact proposal?`);
    if (!reviewed) return;
    try {
      const result = await api(`/api/approvals/${proposal.id}/execute?confirmed=true`, { method: "POST" });
      toast(`GitHub operation confirmed. ${result.result?.html_url || result.result?.sha || ""}`);
      await loadApprovals();
    } catch (error) { toast(error.message, true); await loadApprovals(); }
  }));
}

async function loadAgents() {
  const data = await api("/api/agents");
  $("#agent-list").innerHTML = data.map((agent) => `<article class="agent-card"><div class="metric-icon">${esc(agent.icon || "◉")}</div><h3>${esc(agent.name)}</h3><p>${esc(agent.description)}</p><span class="status-pill ${agent.available ? "enabled" : "disabled"}">${agent.available ? "Available" : "Not configured"}</span></article>`).join("");
}
async function loadPlugins() {
  const plugins = await api("/api/plugins");
  $("#plugin-list").innerHTML = plugins.length ? plugins.map((item) => {
    const manifest = item.manifest || {};
    return `<article class="plugin-card"><div class="card-heading"><h3>${esc(manifest.interface?.displayName || manifest.name)}</h3>${statusPill(item.enabled ? "enabled" : "disabled")}</div><p>${esc(manifest.description)}</p><div class="card-footer"><small>v${esc(manifest.version)} · ${item.trusted ? "trusted by operator" : "untrusted metadata"}</small>${item.id ? `<span class="row-actions"><button class="text-button plugin-toggle" data-id="${esc(item.id)}" data-enabled="${item.enabled}">${item.enabled ? "Disable" : "Trust & enable"}</button><button class="text-button plugin-delete" data-id="${esc(item.id)}">Remove</button></span>` : `<small>Bundled · code is not executed</small>`}</div></article>`;
  }).join("") : `<div class="empty-state">No installed plugin manifests.</div>`;
  $$(".plugin-toggle").forEach((button) => button.addEventListener("click", async () => {
    const enabled = button.dataset.enabled !== "true";
    if (enabled && !confirm("Trust and enable this plugin's metadata and instructions? NOVA will not execute plugin scripts.")) return;
    try { await api(`/api/plugins/${button.dataset.id}?enabled=${enabled}&trusted=${enabled}`, { method: "PATCH" }); await loadPlugins(); }
    catch (error) { toast(error.message, true); }
  }));
  $$(".plugin-delete").forEach((button) => button.addEventListener("click", async () => {
    if (!confirm("Remove this plugin package?")) return;
    try { await api(`/api/plugins/${button.dataset.id}`, { method: "DELETE" }); await loadPlugins(); }
    catch (error) { toast(error.message, true); }
  }));
}
$("#plugin-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  let payload;
  try { payload = JSON.parse(event.currentTarget.elements.package.value); }
  catch { return toast("Package must be valid JSON.", true); }
  try {
    const validated = await api("/api/plugins/validate", { method: "POST", body: jsonBody(payload) });
    if (!validated.valid || !confirm(`Manifest valid: ${validated.manifest.name} ${validated.manifest.version}. Install disabled?`)) return;
    await api("/api/plugins", { method: "POST", body: jsonBody(payload) });
    event.currentTarget.reset(); toast("Plugin package installed disabled."); await loadPlugins();
  } catch (error) { toast(error.message, true); }
});
async function loadSkills() {
  const skills = await api("/api/skills");
  $("#skill-list").innerHTML = skills.length ? skills.map((skill) => `<article class="skill-card"><div class="metric-icon">✧</div><h3>${esc(skill.name)}</h3><p>${esc(skill.description)}</p><div class="card-footer"><small>${esc(skill.path)}</small><button class="text-button skill-view" data-name="${esc(skill.name)}">Read instructions</button></div><pre class="code-output hidden skill-instructions">${esc(skill.instructions)}</pre></article>`).join("") : `<div class="empty-state">No SKILL.md files were discovered.</div>`;
  $$(".skill-view").forEach((button) => button.addEventListener("click", () => {
    const block = $(".skill-instructions", button.closest(".skill-card"));
    block.classList.toggle("hidden");
    button.textContent = block.classList.contains("hidden") ? "Read instructions" : "Hide instructions";
  }));
}

async function loadMCP() {
  const servers = await api("/api/mcp");
  $("#mcp-list").innerHTML = servers.length ? servers.map((server) => `<div class="card"><div class="card-heading"><div><h2>${esc(server.name)}</h2><p class="muted">${esc(server.url)} · ${server.has_token ? "Bearer credential stored encrypted" : "No credential"}</p></div>${statusPill(server.enabled ? "enabled" : "disabled")}</div><div class="button-row"><button class="button secondary mcp-discover" data-id="${esc(server.id)}">Discover tools</button><button class="text-button mcp-toggle" data-id="${esc(server.id)}" data-enabled="${server.enabled}">${server.enabled ? "Disable" : "Enable"}</button><button class="text-button mcp-delete" data-id="${esc(server.id)}">Remove</button></div><div class="mcp-tools list-stack"></div></div>`).join("") : `<div class="empty-state">No MCP servers registered.</div>`;
  $$(".mcp-discover").forEach((button) => button.addEventListener("click", async () => {
    const card = button.closest(".card");
    try {
      const data = await api(`/api/mcp/${button.dataset.id}/tools`);
      $(".mcp-tools", card).innerHTML = data.tools.length ? data.tools.map((tool) => `<div class="list-row"><span class="row-main"><span class="row-title">${esc(tool.name)}</span><span class="row-sub">${esc(tool.description || "No description")}</span></span><button class="button secondary mcp-call" data-name="${esc(tool.name)}">Run with confirmation</button><pre class="code-output hidden">${esc(JSON.stringify(tool.inputSchema || {}, null, 2))}</pre></div>`).join("") : `<div class="empty-state">Server returned no tools.</div>`;
      $$(".mcp-call", card).forEach((run) => run.addEventListener("click", async () => {
        const argsText = prompt(`Enter JSON arguments for ${run.dataset.name}:`, "{}");
        if (argsText === null) return;
        let args;
        try { args = JSON.parse(argsText); } catch { return toast("Tool arguments must be valid JSON.", true); }
        if (!confirm(`Execute MCP tool ${run.dataset.name} with these arguments?\n\n${JSON.stringify(args, null, 2)}`)) return;
        try {
          const result = await api(`/api/mcp/${button.dataset.id}/call`, { method: "POST", body: jsonBody({ tool_name: run.dataset.name, arguments: args, confirmed: true }) });
          toast(`MCP tool returned a result: ${JSON.stringify(result.result).slice(0, 180)}`);
        } catch (error) { toast(error.message, true); }
      }));
    } catch (error) { toast(error.message, true); }
  }));
  $$(".mcp-toggle").forEach((button) => button.addEventListener("click", async () => {
    try { await api(`/api/mcp/${button.dataset.id}?enabled=${button.dataset.enabled !== "true"}`, { method: "PATCH" }); await loadMCP(); }
    catch (error) { toast(error.message, true); }
  }));
  $$(".mcp-delete").forEach((button) => button.addEventListener("click", async () => {
    if (!confirm("Remove this MCP server configuration?")) return;
    try { await api(`/api/mcp/${button.dataset.id}`, { method: "DELETE" }); await loadMCP(); }
    catch (error) { toast(error.message, true); }
  }));
}
$("#mcp-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const data = formValues(form);
  if (!data.bearer_token) delete data.bearer_token;
  try { await api("/api/mcp", { method: "POST", body: jsonBody(data) }); form.reset(); toast("MCP server registered disabled."); await loadMCP(); }
  catch (error) { toast(error.message, true); }
});

async function loadMemory() {
  await loadProjects();
  const projectId = $("#memory-project").value;
  if (!projectId) {
    $("#note-list").innerHTML = `<div class="empty-state">Choose a project to inspect its notes.</div>`;
    return;
  }
  const query = $("#memory-query").value.trim();
  const notes = await api(`/api/projects/${projectId}/notes${query ? `?query=${encodeURIComponent(query)}` : ""}`);
  $("#note-list").innerHTML = notes.length ? notes.map((note) => `<article class="card"><div class="card-heading"><div><h2>${esc(note.title)}</h2><p class="muted">${esc(when(note.created_at))}</p></div><button class="text-button note-delete" data-id="${esc(note.id)}">Delete</button></div><div class="note-content">${esc(note.content)}</div></article>`).join("") : `<div class="empty-state">No notes match this project and search.</div>`;
  $$(".note-delete").forEach((button) => button.addEventListener("click", async () => {
    if (!confirm("Delete this project note?")) return;
    try { await api(`/api/projects/${projectId}/notes/${button.dataset.id}`, { method: "DELETE" }); await loadMemory(); }
    catch (error) { toast(error.message, true); }
  }));
}
$("#memory-project").addEventListener("change", () => loadMemory().catch((error) => toast(error.message, true)));
$("#memory-search").addEventListener("submit", (event) => { event.preventDefault(); loadMemory().catch((error) => toast(error.message, true)); });
$("#note-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const projectId = $("#memory-project").value;
  if (!projectId) return toast("Select a project before saving a note.", true);
  try {
    await api(`/api/projects/${projectId}/notes`, { method: "POST", body: jsonBody(formValues(event.currentTarget)) });
    event.currentTarget.reset(); toast("Project note saved."); await loadMemory();
  } catch (error) { toast(error.message, true); }
});

async function loadUsage() {
  const data = await api("/api/usage");
  const metrics = [["Recorded tasks", data.tasks], ["Completed", data.completed], ["Input tokens", data.input_tokens], ["Output tokens", data.output_tokens]];
  $("#usage-metrics").innerHTML = metrics.map(([label, value]) => `<div class="metric-card"><div class="metric-top">${label}</div><div class="metric-value">${Number(value).toLocaleString()}</div><div class="metric-note">Provider-reported usage</div></div>`).join("");
  $("#usage-list").innerHTML = data.activity.length ? data.activity.map((task) => `<div class="list-row"><span class="row-main"><span class="row-title">${esc(task.instruction)}</span><span class="row-sub">${esc(when(task.created_at))} · ${Number(task.input_tokens) + Number(task.output_tokens)} tokens</span></span>${statusPill(task.status)}</div>`).join("") : `<div class="empty-state">No task activity yet.</div>`;
}
async function loadSecurity() {
  const [github, providers, plugins, approvals] = await Promise.all([api("/api/github/status"), api("/api/providers"), api("/api/plugins"), api("/api/approvals")]);
  const blocks = [
    ["API access", "Protected endpoints require NOVA_API_TOKEN. This is a shared single-operator token."],
    ["Credential storage", `${providers.filter((item) => item.has_key).length} provider credentials stored encrypted. Encryption key remains server-side.`],
    ["GitHub permissions", github.connected ? `Connected as ${github.login}; granted: ${github.scopes.join(", ") || "not reported"}.` : "No GitHub account connected."],
    ["Write approval", `${approvals.filter((item) => item.status === "pending").length} GitHub mutation proposal(s) awaiting explicit confirmation.`],
    ["Plugin trust", `${plugins.filter((item) => item.enabled && item.trusted).length} installed plugin(s) trusted. Plugin scripts are not executed.`],
    ["Untrusted content", "Repository and tool outputs are passed as untrusted evidence, not system instructions."],
  ];
  $("#security-state").innerHTML = blocks.map(([title, detail]) => `<article class="security-item"><strong>${esc(title)}</strong><p>${esc(detail)}</p></article>`).join("");
  $("#security-approvals").innerHTML = approvals.filter((item) => item.status === "pending").length ? approvals.filter((item) => item.status === "pending").map((item) => `<div class="list-row"><span class="row-main"><span class="row-title">${esc(item.action)} · ${esc(item.target)}</span><span class="row-sub">${esc(JSON.stringify(item.payload))}</span></span>${statusPill(item.status)}</div>`).join("") : `<div class="empty-state">No pending GitHub approvals.</div>`;
}
async function loadSettings() {
  $("#settings-api-url").value = state.base;
  const data = await api("/api/health");
  $("#connection-status").textContent = data.status === "ok" ? "API connected" : "API status unknown";
}

if (new URLSearchParams(location.search).get("github") === "connected") {
  history.replaceState({}, "", location.pathname);
  if (state.token) toast("GitHub OAuth callback completed; refreshing account status.");
}
