"use strict";

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

const state = {
  chats: [],
  chat: null,          // the open chat, with its messages; null: a new one
  attachments: [],     // of the message being written: {name, kind, url, id, error}
  live: new Map(),     // chat id -> {message, status}, replies being received
  health: null,
  query: "",           // what the list of chats is searched for
  jump: null,          // id of the message to show once its chat is open
  presets: [],
  settings: null,
};

// ---------------------------------------------------------------- server

async function api(path, options = {}) {
  if (options.json !== undefined) {
    options = { method: "POST", ...options, headers: { "Content-Type": "application/json" }, body: JSON.stringify(options.json) };
  }
  let response;
  try {
    response = await fetch(path, options);
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new Error("The server can't be reached");
  }
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch { /* not JSON */ }
    throw new Error(detail);
  }
  return response;
}
const getJSON = async (path, options) => (await api(path, options)).json();

async function* events(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buffer += value;
    const parts = buffer.split("\n\n");
    buffer = parts.pop();
    for (const part of parts) if (part.startsWith("data: ")) yield JSON.parse(part.slice(6));
  }
}

function notify(message) {
  $("notice").textContent = message || "";
  $("notice").hidden = !message;
}

// ---------------------------------------------------------------- model status

let pollTimer;
async function pollHealth() {
  clearTimeout(pollTimer);
  const status = $("status");
  try {
    const h = state.health = await getJSON("/api/health");
    const mock = h.engine === "mock" ? " (mock, no real model)" : "";
    status.textContent = h.status || (h.loaded ? `${h.loaded} loaded${mock}` : h.error ? "The model failed to load" : `${h.model}: not loaded${mock}`);
    status.title = h.error || `Model: ${h.model}\nContext: ${h.context.toLocaleString()} tokens`;
    status.className = `status ${h.error && !h.loaded ? "err" : h.loaded ? "ok" : ""}`;
    $("unload").disabled = !h.loaded;
  } catch (e) {
    state.health = null;
    status.textContent = "offline";
    status.title = e.message;
    status.className = "status err";
  }
  const working = ["preparing", "loading"].includes(state.health?.state);
  pollTimer = setTimeout(pollHealth, document.hidden ? 15000 : working ? 1000 : 4000);
}

async function unload() {
  const button = $("unload"), status = $("status");
  button.disabled = true;
  clearTimeout(pollTimer);
  status.textContent = "Unloading the model…";
  try {
    const { unloaded, vram } = await getJSON("/api/unload", { method: "POST" });
    status.textContent = (unloaded.length ? `Unloaded ${unloaded.join(", ")}` : "No model was loaded")
      + (vram ? `: ${vram.free_gb} of ${vram.total_gb} GB VRAM free` : "");
    status.className = "status";
  } catch (e) {
    status.textContent = e.message;
    status.className = "status err";
  }
  pollTimer = setTimeout(pollHealth, 4000);
}

// ---------------------------------------------------------------- list of chats

async function loadChats() {
  const query = state.query;
  const { chats } = await getJSON(`/api/chats?${new URLSearchParams({ q: query })}`);
  if (query !== state.query) return;  // typed on meanwhile
  state.chats = chats;
  renderChats();
}

let searchTimer;
function search(query) {
  clearTimeout(searchTimer);
  state.query = query.trim();
  searchTimer = setTimeout(() => loadChats().catch((e) => notify(e.message)), state.query ? 200 : 0);
}

function age(seconds) {
  const days = Math.floor((new Date().setHours(0, 0, 0, 0) - new Date(seconds * 1000).setHours(0, 0, 0, 0)) / 86400000 + 0.5);
  return days <= 0 ? "Today" : days === 1 ? "Yesterday" : days < 7 ? "This week" : days < 31 ? "This month" : "Older";
}

function renderChats() {
  const items = [];
  let group = null;
  for (const chat of state.chats) {
    if (!state.query && age(chat.updated) !== group) {
      group = age(chat.updated);
      items.push(el("li", { className: "group", textContent: group }));
    }
    const open = el("a", { href: `#${chat.id}`, className: "title", textContent: chat.title, title: chat.title });
    if (chat.id === state.chat?.id) open.setAttribute("aria-current", "page");
    if (chat.running || state.live.has(chat.id)) open.prepend(el("span", { className: "spinner", title: "Writing a reply" }), " ");
    if (chat.match) {
      open.append(el("span", { className: "snippet", textContent: chat.match.snippet }));
      open.addEventListener("click", () => {
        state.jump = chat.match.message_id;
        if (chat.id === state.chat?.id) { toggleSidebar(false); jump(); }
      });
    }
    const save = el("a", { href: `/api/chats/${chat.id}/export`, download: "", className: "link", textContent: "Export", title: "Download this chat as Markdown" });
    const rename = el("button", { type: "button", className: "link", textContent: "Rename", onclick: () => renameChat(chat, item) });
    const remove = el("button", { type: "button", className: "link danger", textContent: "Delete", onclick: () => deleteChat(chat) });
    const item = el("li", { className: "chat" }, open, el("span", { className: "tools" }, save, rename, remove));
    items.push(item);
  }
  if (!items.length) items.push(el("li", { className: "empty", textContent: state.query ? "No chat has these words." : "Your chats appear here." }));
  $("chats").replaceChildren(...items);
}

function renameChat(chat, item) {
  const input = el("input", { type: "text", value: chat.title, maxLength: 200 });
  input.setAttribute("aria-label", "Chat title");
  let done = false;
  const finish = async (save) => {
    if (done) return;
    done = true;
    const title = input.value.trim();
    try {
      if (save && title && title !== chat.title) {
        await api(`/api/chats/${chat.id}`, { method: "PATCH", json: { title } });
        if (state.chat?.id === chat.id) setTitle(title);
      }
      await loadChats();
    } catch (e) { notify(e.message); renderChats(); }
  };
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") finish(true);
    if (e.key === "Escape") finish(false);
  });
  input.addEventListener("blur", () => finish(true));
  item.replaceChildren(input);
  input.focus();
  input.select();
}

async function deleteChat(chat) {
  if (!confirm(`Delete "${chat.title}"? This can't be undone.`)) return;
  try {
    await api(`/api/chats/${chat.id}`, { method: "DELETE" });
    if (state.chat?.id === chat.id) location.hash = "";
    await loadChats();
  } catch (e) { notify(e.message); }
}

function setTitle(title) {
  document.title = title ? `${title} · Qwen Chat` : "Qwen Chat";
}

// ---------------------------------------------------------------- the open chat

async function openChat(id) {
  toggleSidebar(false);
  notify("");
  if (state.chat && state.chat.id === id) return;
  if (!id) {
    state.chat = null;
  } else {
    let chat;
    try {
      chat = await getJSON(`/api/chats/${encodeURIComponent(id)}`);
    } catch (e) {
      if (location.hash.slice(1) !== id) return;
      location.hash = "";
      return notify(e.message);
    }
    if (location.hash.slice(1) !== id) return;  // another chat was opened meanwhile
    state.chat = chat;
    const live = state.live.get(id);
    if (live) {
      const i = chat.messages.findIndex((m) => m.id === live.message.id);
      if (i >= 0) chat.messages[i] = live.message;
    } else if (chat.running) {
      receive(id, api(`/api/chats/${id}/stream`));
    }
  }
  setTitle(state.chat?.title);
  renderChats();
  renderMessages();
  if (state.jump) jump(); else scrollDown(true);
  if (matchMedia("(hover: hover)").matches) $("text").focus();
}

/** Scrolls to the message that a search found, which may be another version of one that is shown. */
async function jump() {
  const id = state.jump, find = () => $("messages").querySelector(`[data-id="${id}"]`);
  state.jump = null;
  if (!find()) await showVersion(id);
  const box = find();
  if (!box) return;
  following = false;
  box.scrollIntoView({ block: "center" });
  box.classList.add("found");
  setTimeout(() => box.classList.remove("found"), 2000);
}

async function showVersion(id) {
  const chatId = state.chat.id;
  try {
    const chat = await getJSON(`/api/chats/${chatId}/version`, { json: { message_id: id } });
    if (state.chat?.id !== chatId) return;
    state.chat = chat;
    following = false;
    renderMessages();
  } catch (e) { notify(e.message); }
}

const isRunning = () => Boolean(state.live.has(state.chat?.id) || state.chat?.running);

function renderMessages() {
  const messages = state.chat?.messages || [];
  $("messages").replaceChildren(...(messages.length ? messages.flatMap((m, i) => [...summaryOf(m), renderMessage(m, i)]) : [el("div", { className: "welcome" },
    el("h1", { textContent: "What can I help with?" }),
    el("p", { textContent: "Ask anything, or attach a picture, a video or a document and ask about it." }))]));
  renderComposer();
}

function summaryOf(message) {
  if (!message.summary) return [];
  return [el("details", { className: "summary" }, el("summary", { textContent: "The messages above were summarized to make room" }),
    el("div", { className: "text reply" }, ...Markdown.render(message.summary)))];
}

/** "‹ 2 of 3 ›", for a message that was edited or written again. */
function versions(message) {
  const ids = message.versions || [], at = ids.indexOf(message.id);
  if (ids.length < 2) return [];
  const step = (to, text, label) => {
    const button = el("button", { type: "button", className: "link", textContent: text, title: label, disabled: isRunning() || !(to in ids), onclick: () => showVersion(ids[to]) });
    button.setAttribute("aria-label", label);
    return button;
  };
  return [el("span", { className: "versions" }, step(at - 1, "‹", "Previous version"), ` ${at + 1} of ${ids.length} `, step(at + 1, "›", "Next version"))];
}

function editMessage(message, box) {
  const text = el("textarea", { value: message.content });
  text.setAttribute("aria-label", "Edit message");
  const cancel = () => box.replaceWith(renderMessage(message, state.chat.messages.indexOf(message)));
  const form = el("form", { className: "edit" }, text, el("div", { className: "row" },
    el("button", { type: "submit", className: "primary", textContent: "Send" }),
    el("button", { type: "button", className: "btn", textContent: "Cancel", onclick: cancel })));
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    notify("");
    const id = state.chat.id;
    try {
      await receive(id, api(`/api/chats/${id}/messages`, { json: {
        text: text.value, attachments: message.attachments.map((a) => a.id), edit_of: message.id, ...options() } }));
    } catch (err) { notify(err.message); }
  });
  text.addEventListener("keydown", (e) => {
    if (e.key === "Escape") cancel();
    if (isSend(e)) { e.preventDefault(); form.requestSubmit(); }
  });
  text.addEventListener("input", () => resize(text));
  box.querySelector(".bubble")?.remove();
  box.querySelector(".meta").remove();
  box.append(form);
  resize(text);
  text.focus();
}

function renderMessage(message, index) {
  const box = el("article", { className: `message ${message.role}` });
  box.dataset.id = message.id;
  if (message.role === "user") {
    if (message.attachments.length) box.append(el("div", { className: "media" }, ...message.attachments.map((a) => media(a, `/api/files/${a.id}`))));
    if (message.content) box.append(el("div", { className: "bubble", textContent: message.content }));
    const edit = el("button", { type: "button", className: "link edit-link", textContent: "Edit", hidden: isRunning(), onclick: () => editMessage(message, box) });
    box.append(el("div", { className: "meta" }, edit, ...versions(message)));
    return box;
  }
  const last = index === state.chat.messages.length - 1;
  const thinking = el("details", { className: "thinking" }, el("summary"), el("div", { className: "text" }));
  box.append(el("div", { className: "steps" }), thinking, el("div", { className: "text reply" }), el("div", { className: "progress" }));
  updateReply(box, message);
  if (message.status !== "running") box.append(...footer(message, last));
  return box;
}

/** Puts a reply's text in its place on the page. Called again and again while it is being written. */
function updateReply(box, message) {
  const running = message.status === "running";
  const thinking = box.querySelector(":scope > .thinking"), progress = box.querySelector(".progress"), steps = box.querySelector(".steps");
  message.steps.forEach((step, i) => {
    // Only what changed, so that opened details stay open.
    const state = JSON.stringify(step.calls.map((c) => c.result !== null));
    if (steps.children[i]?.dataset.state === state) return;
    const node = renderStep(step);
    node.dataset.state = state;
    if (steps.children[i]) steps.children[i].replaceWith(node); else steps.append(node);
  });
  thinking.hidden = !message.reasoning;
  if (message.reasoning) {
    thinking.querySelector("summary").textContent = running && !message.content ? "Thinking…" : "Thoughts";
    if (thinking.open) thinking.querySelector(".text").textContent = message.reasoning;
    thinking.ontoggle = () => { thinking.querySelector(".text").textContent = message.reasoning; };
  }
  box.querySelector(":scope > .reply").replaceChildren(...Markdown.render(message.content));
  const status = state.live.get(state.chat?.id)?.status;
  const waiting = message.steps.at(-1)?.calls.some((c) => c.result === null);  // for a tool, which has its own spinner
  progress.hidden = !running || waiting || Boolean(message.content && !status);
  progress.replaceChildren(el("span", { className: "spinner" }), ` ${status || (message.reasoning ? "" : "Reading…")}`);
}

/** What a reply did before it went on writing: its thoughts and the tools it used. */
function renderStep(step) {
  const out = el("div", { className: "step" });
  if (step.reasoning) out.append(el("details", { className: "thinking" }, el("summary", { textContent: "Thoughts" }), el("div", { className: "text", textContent: step.reasoning })));
  if (step.content) out.append(el("div", { className: "text reply" }, ...Markdown.render(step.content)));
  for (const call of step.calls) {
    const summary = el("summary", {}, ...(call.result === null ? [el("span", { className: "spinner" }), " "] : []), ...describeCall(call));
    out.append(el("details", { className: `tool ${call.error ? "failed" : ""}` }, summary, el("div", { className: "text", textContent: call.result ?? "" })));
  }
  return out;
}

function describeCall(call) {
  let given = {};
  try { given = JSON.parse(call.arguments || "{}") || {}; } catch { /* the model wrote it wrong, and the result says so */ }
  const strong = (text) => el("b", { textContent: String(text ?? "") });
  const failed = call.error ? " (failed)" : "";
  if (call.name === "web_search") return ["Web search: ", strong(given.query), failed];
  if (call.name === "read_page") return ["Page: ", strong(String(given.url ?? "").replace(/^https?:\/\//, "")), failed];
  if (call.name === "calculate") return ["Calculation: ", strong(given.expression), call.error || call.result === null ? failed : ` = ${call.result}`];
  return [`${call.name} `, failed];
}

function footer(message, last) {
  const out = [], s = message.stats;
  if (message.status === "error") out.push(el("div", { className: "error", textContent: message.error }));
  if (s.cut_off) out.push(el("div", { className: "warn", textContent: "The reply was cut off because it is too long." }));
  const meta = el("div", { className: "meta" });
  if (message.content) {
    meta.append(el("button", { type: "button", className: "link", textContent: "Copy", onclick: (e) => copy(message.content, e.target) }));
  }
  if (last) meta.append(el("button", { type: "button", className: "link", textContent: message.status === "error" ? "Try again" : "Regenerate", onclick: regenerate }));
  meta.append(...versions(message));
  if (message.status === "stopped") meta.append(el("span", { textContent: "Stopped" }));
  if (s.tokens) meta.append(el("span", { textContent: `${s.tokens.toLocaleString()} tokens at ${s.tokens_per_second} per second` }));
  const context = state.health?.context;
  if (last && s.context_used && context) meta.append(el("span", { textContent: `context ${Math.round(100 * s.context_used / context)}% full` }));
  if (meta.childElementCount) out.push(meta);
  return out;
}

function media(attachment, url) {
  if (attachment.kind === "document") {
    return el("a", { href: url, target: "_blank", rel: "noopener", className: "file" }, el("b", { textContent: attachment.name }), el("span", { textContent: attachment.note }));
  }
  if (attachment.kind === "video") return el("video", { src: url, controls: true, preload: "metadata", title: attachment.name });
  return el("a", { href: url, target: "_blank", rel: "noopener" }, el("img", { src: url, alt: attachment.name, title: attachment.name, loading: "lazy" }));
}

async function copy(text, button) {
  try {
    if (navigator.clipboard) {
      await navigator.clipboard.writeText(text);
    } else {  // pages on plain HTTP have no clipboard API
      const area = el("textarea", { value: text, className: "offscreen" });
      document.body.append(area);
      area.select();
      const copied = document.execCommand("copy");
      area.remove();
      if (!copied) throw new Error();
    }
    button.textContent = "Copied";
  } catch { button.textContent = "Couldn't copy"; }
  setTimeout(() => { button.textContent = "Copy"; }, 1500);
}

// Follow the text while it is written, unless the reader has scrolled up.
let following = true;
function scrollDown(force = false) {
  const box = $("scroller");
  if (force) following = true;
  if (following) box.scrollTop = box.scrollHeight;
}

// ---------------------------------------------------------------- sending and receiving

const options = () => ({ effort: $("effort").value, tools: $("tools").checked, utc_offset: -new Date().getTimezoneOffset() });
// On a phone, Enter is the only way to start a new line.
const isSend = (e) => e.key === "Enter" && !e.shiftKey && !e.isComposing && matchMedia("(hover: hover)").matches;

async function send() {
  const text = $("text").value, attachments = state.attachments;
  if (state.live.has(state.chat?.id) || (!text.trim() && !attachments.length)) return;
  if (attachments.some((a) => !a.id)) return notify("Wait for the attachments to upload, or remove the ones that failed.");
  notify("");
  $("send").disabled = true;
  try {
    let chat = state.chat;
    if (!chat) {
      chat = { ...await getJSON("/api/chats", { json: { preset_id: Number($("preset").value) || null } }), messages: [] };
      state.chat = chat;
      history.replaceState(null, "", `#${chat.id}`);
    }
    const reply = api(`/api/chats/${chat.id}/messages`, { json: { text, attachments: attachments.map((a) => a.id), ...options() } });
    await receive(chat.id, reply, () => {
      $("text").value = "";
      setAttachments([]);
      resize();
    });
  } catch (e) {
    notify(e.message);
  } finally {
    renderComposer();
  }
}

async function regenerate() {
  const id = state.chat.id;
  notify("");
  try {
    await receive(id, api(`/api/chats/${id}/regenerate`, { json: options() }));
  } catch (e) { notify(e.message); }
}

/** Shows a reply as it arrives. `accepted` runs once the server has taken the message. */
async function receive(chatId, request, accepted) {
  const live = { message: null, status: "" };
  let frame = 0;
  const draw = () => {
    frame = 0;
    const box = live.message && state.chat?.id === chatId && $("messages").querySelector(`[data-id="${live.message.id}"]`);
    if (box) { updateReply(box, live.message); scrollDown(); }
  };
  const response = await request;
  accepted?.();
  if (response.status === 204) return refresh(chatId);  // it finished just now
  try {
    for await (const event of events(response)) {
      if (event.type === "start") {
        live.message = event.message;
        live.status = event.status;
        state.live.set(chatId, live);
        await refresh(chatId);  // the user's message, the title and the order of the list
        if (state.chat?.id === chatId) scrollDown(true);
        pollHealth();
      } else if (event.type === "status") {
        live.status = event.text;
      } else if (event.type === "done") {
        live.message = event.message;
      } else if (event.type === "step") {
        live.message.steps.push(event.step);
        live.message.reasoning = live.message.content = "";
      } else if (event.type === "tool") {
        for (const step of live.message.steps) step.calls = step.calls.map((c) => c.id === event.call.id ? event.call : c);
      } else {
        live.message[event.type] += event.text;
      }
      frame ||= requestAnimationFrame(draw);
    }
  } catch { /* the connection broke: the server goes on writing, so pick it up again below */ }
  cancelAnimationFrame(frame);
  state.live.delete(chatId);
  if (live.message?.status === "running") {
    await new Promise((r) => setTimeout(r, 2000));
    try {
      return await receive(chatId, api(`/api/chats/${chatId}/stream`));
    } catch (e) { notify(`The connection was lost. Reload the page to see the rest of the reply. (${e.message})`); }
  }
  await refresh(chatId);
  pollHealth();
}

/** Reloads a chat that may have changed, if it is open, and the list. */
async function refresh(chatId) {
  try {
    if (state.chat?.id === chatId) {
      const chat = await getJSON(`/api/chats/${chatId}`);
      const live = state.live.get(chatId);
      if (live) chat.messages = chat.messages.map((m) => m.id === live.message.id ? live.message : m);
      if (state.chat?.id === chatId) {
        const open = [...$("messages").querySelectorAll("[data-id]")].flatMap((box) => [...box.querySelectorAll("details")].flatMap((d, i) => d.open ? [[box.dataset.id, i]] : []));
        state.chat = chat;
        setTitle(chat.title);
        renderMessages();
        for (const [id, i] of open) {
          const details = $("messages").querySelector(`[data-id="${id}"]`)?.querySelectorAll("details")[i];
          if (details) details.open = true;
        }
        scrollDown();
      }
    }
    await loadChats();
  } catch (e) { notify(e.message); }
}

async function stop() {
  $("stop").disabled = true;
  try {
    await api(`/api/chats/${state.chat.id}/stop`, { method: "POST" });
  } catch (e) { notify(e.message); }
  $("stop").disabled = false;
}

// ---------------------------------------------------------------- composer

function renderComposer() {
  const running = isRunning();
  $("send").hidden = running;
  $("send").disabled = false;
  $("stop").hidden = !running;
  renderPresetChoice();
}

function resize(text = $("text")) {
  text.style.height = "auto";
  text.style.height = `${text.scrollHeight + 2}px`;
}

function setAttachments(list) {
  for (const a of state.attachments) if (!list.includes(a)) URL.revokeObjectURL(a.url);
  state.attachments = list;
  $("attachments").hidden = !list.length;
  $("attachments").replaceChildren(...list.map((a) => {
    const remove = el("button", { type: "button", className: "btn", textContent: "×", onclick: () => setAttachments(state.attachments.filter((x) => x !== a)) });
    remove.setAttribute("aria-label", `Remove ${a.name}`);
    const preview = a.kind === "document" ? el("div", { className: "preview", textContent: a.name.split(".").pop().slice(0, 6).toUpperCase() }) : a.kind === "video" ? el("video", { src: a.url, muted: true, preload: "metadata" }) : el("img", { src: a.url, alt: a.name });
    return el("div", { className: `attachment ${a.error ? "failed" : a.id ? "" : "uploading"}`, title: a.error || a.name }, preview,
      el("span", { textContent: a.error || (a.id ? [a.name, a.note].filter(Boolean).join(", ") : "Uploading…") }), remove);
  }));
}

function attach(files) {
  notify("");
  for (const file of files) {
    // By name, as the server does it: to a browser, "a.ts" is a video.
    const kind = /\.(mp4|m4v|webm|mov|mkv)$/i.test(file.name) ? "video" : /\.(jpe?g|png|gif|webp|bmp)$/i.test(file.name) ? "image" : "document";
    const item = { name: file.name, kind, url: URL.createObjectURL(file) };
    setAttachments([...state.attachments, item]);
    const form = new FormData();
    form.append("file", file);
    getJSON("/api/files", { method: "POST", body: form })
      .then((saved) => { item.id = saved.id; item.note = saved.note; item.kind = saved.kind; })
      .catch((e) => { item.error = e.message; })
      .finally(() => { if (state.attachments.includes(item)) setAttachments([...state.attachments]); });
  }
}

// ---------------------------------------------------------------- presets and settings

async function loadPresets() {
  state.presets = (await getJSON("/api/presets")).presets;
  renderPresetChoice(true);
  renderPresets();
}

/** The choice under the message box: the open chat's preset, or for a new chat the default one until another is chosen. */
function renderPresetChoice(changed = false) {
  const choice = $("preset"), chatId = state.chat?.id ?? "";
  if (!changed && choice.dataset.chat === chatId) return;
  const before = choice.value, stays = !chatId && choice.dataset.chat === "" && state.presets.some((p) => String(p.id) === before);
  choice.dataset.chat = chatId;
  choice.replaceChildren(el("option", { value: "", textContent: "None" }), ...state.presets.map((p) => el("option", { value: p.id, textContent: p.name })));
  choice.value = chatId ? state.chat.preset_id ?? "" : stays ? before : state.presets.find((p) => p.default)?.id ?? "";
  if (choice.selectedIndex < 0) choice.value = "";
}

async function choosePreset() {
  if (!state.chat) return;
  const id = state.chat.id, preset_id = Number($("preset").value) || null;
  try {
    await api(`/api/chats/${id}`, { method: "PATCH", json: { preset_id } });
    if (state.chat?.id === id) state.chat.preset_id = preset_id;
  } catch (e) { notify(e.message); renderPresetChoice(true); }
}

function renderPresets() {
  $("presets").replaceChildren(...state.presets.map((p) => el("li", {},
    el("div", {}, el("b", { textContent: p.name }), p.default ? " (for new chats)" : "", el("div", { className: "preset-text", textContent: p.text })),
    el("button", { type: "button", className: "link", textContent: "Edit", onclick: () => editPreset(p) }))));
}

let edited = null;  // the preset in the form; null: a new one
function editPreset(preset) {
  edited = preset;
  $("preset-name").value = preset?.name ?? "";
  $("preset-text").value = preset?.text ?? "";
  $("preset-default").checked = preset?.default ?? false;
  $("delete-preset").hidden = !preset;
  $("preset-form").hidden = false;
  $("add-preset").hidden = true;
  $("preset-note").textContent = "";
  $("preset-name").focus();
}

function closePreset() {
  $("preset-form").hidden = true;
  $("add-preset").hidden = false;
  $("preset-note").textContent = "";
}

async function changePreset(path, options) {
  try {
    await api(path, options);
    await loadPresets();
    closePreset();
  } catch (e) { $("preset-note").textContent = e.message; }
}

function showSettings(settings) {
  state.settings = settings;
  $("searxng").value = settings.searxng_url;
  $("searxng-env").hidden = settings.searxng_url_from_env || !settings.searxng_url_in_env;
  $("tools-label").title = settings.searxng_url ? "Let the model search the web, read web pages and calculate"
    : "Let the model read web pages and calculate. For web search, set a SearXNG address in the settings.";
}

function searchNote(text, kind = "") {
  $("search-note").textContent = text;
  $("search-note").className = `note ${kind}`;
}

async function saveSearch(searxng_url) {
  try {
    showSettings(await getJSON("/api/settings", { method: "PATCH", json: { searxng_url } }));
    searchNote(state.settings.searxng_url ? "Saved." : "Saved. Web search is off.");
  } catch (e) { searchNote(e.message, "err"); }
}

async function testSearch() {
  $("test-search").disabled = true;
  searchNote("Searching…");
  try {
    await api("/api/settings/test-search", { json: { searxng_url: $("searxng").value } });
    searchNote("It works.", "ok");
  } catch (e) { searchNote(e.message, "err"); }
  $("test-search").disabled = false;
}

async function openSettings() {
  closePreset();
  searchNote("");
  try {
    showSettings(await getJSON("/api/settings"));
    await loadPresets();
  } catch (e) { searchNote(e.message, "err"); }
  $("settings").showModal();
}

// ---------------------------------------------------------------- page

function toggleSidebar(open) {
  document.body.classList.toggle("sidebar-open", open);
  $("menu").setAttribute("aria-expanded", String(open));
  $("backdrop").hidden = !open;
}

function setUp() {
  $("menu").addEventListener("click", () => toggleSidebar(!document.body.classList.contains("sidebar-open")));
  $("backdrop").addEventListener("click", () => toggleSidebar(false));
  $("unload").addEventListener("click", unload);
  $("stop").addEventListener("click", stop);
  $("new-chat").addEventListener("click", () => {
    if (location.hash) location.hash = ""; else openChat("");
  });
  addEventListener("hashchange", () => openChat(location.hash.slice(1)));
  document.addEventListener("visibilitychange", () => { if (!document.hidden) { pollHealth(); loadChats().catch(() => {}); } });

  const text = $("text");
  text.addEventListener("input", () => resize());
  text.addEventListener("keydown", (e) => {
    if (isSend(e)) { e.preventDefault(); send(); }
  });
  $("composer").addEventListener("submit", (e) => { e.preventDefault(); send(); });

  $("attach").addEventListener("click", () => $("file").click());
  $("file").addEventListener("change", (e) => { attach([...e.target.files]); e.target.value = ""; });
  text.addEventListener("paste", (e) => {
    if (e.clipboardData.files.length) { e.preventDefault(); attach([...e.clipboardData.files]); }
  });
  const main = $("main");
  main.addEventListener("dragover", (e) => {
    if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); main.classList.add("dropping"); }
  });
  main.addEventListener("dragleave", (e) => { if (!main.contains(e.relatedTarget)) main.classList.remove("dropping"); });
  main.addEventListener("drop", (e) => {
    main.classList.remove("dropping");
    if (e.dataTransfer.files.length) { e.preventDefault(); attach([...e.dataTransfer.files]); }
  });

  const effort = $("effort");
  try { effort.value = localStorage.getItem("effort") || "high"; } catch { /* storage is blocked */ }
  if (!effort.value) effort.value = "high";
  effort.addEventListener("change", () => { try { localStorage.setItem("effort", effort.value); } catch { /* same */ } });

  const tools = $("tools");
  try { tools.checked = localStorage.getItem("tools") !== "off"; } catch { /* same */ }
  tools.addEventListener("change", () => { try { localStorage.setItem("tools", tools.checked ? "on" : "off"); } catch { /* same */ } });
  $("preset").addEventListener("change", choosePreset);

  $("search").addEventListener("input", (e) => search(e.target.value));
  $("search").addEventListener("keydown", (e) => { if (e.key === "Escape") { e.target.value = ""; search(""); } });

  $("open-settings").addEventListener("click", openSettings);
  $("close-settings").addEventListener("click", () => $("settings").close());
  $("search-settings").addEventListener("submit", (e) => { e.preventDefault(); saveSearch($("searxng").value); });
  $("searxng-env").addEventListener("click", () => saveSearch(null));
  $("test-search").addEventListener("click", testSearch);
  $("add-preset").addEventListener("click", () => editPreset(null));
  $("cancel-preset").addEventListener("click", closePreset);
  $("delete-preset").addEventListener("click", () => {
    if (confirm(`Delete "${edited.name}"? Chats that use it go on without instructions.`)) changePreset(`/api/presets/${edited.id}`, { method: "DELETE" });
  });
  $("preset-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const json = { name: $("preset-name").value, text: $("preset-text").value, default: $("preset-default").checked };
    if (edited) changePreset(`/api/presets/${edited.id}`, { method: "PUT", json }); else changePreset("/api/presets", { json });
  });

  $("scroller").addEventListener("scroll", (e) => {
    following = e.target.scrollHeight - e.target.scrollTop - e.target.clientHeight < 60;
  });
  $("messages").addEventListener("click", (e) => {
    if (e.target.matches(".copy-code")) copy(e.target.closest(".code").querySelector("code").textContent, e.target);
  });

  pollHealth();
  loadChats().catch((e) => notify(e.message));
  loadPresets().catch((e) => notify(e.message));
  getJSON("/api/settings").then(showSettings).catch(() => {});
  if (location.hash.length > 1) openChat(location.hash.slice(1)); else renderMessages();
}

setUp();
