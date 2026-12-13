// SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Main screen (RUN-12, AC-25, AC-13, HIS-8): status, devices, input level, pause and Stop, running
// tasks, history chat and the text box (ARC-9).
"use strict";

(() => {
  const { t, api, el, time } = Tk;
  const $ = (id) => document.getElementById(id);

  const view = {
    state: "not_configured",
    paused: false,
    configured: false,
    missing: [],
    devices: { input: null, output: null },
    tasks: [],
    entries: [], // oldest first
    boundaries: [], // [{t, before}]
    searching: false,
    selected: new Set(),
    more: false,
  };
  let live = null;

  // --- status, devices, controls -----------------------------------------------------------------

  function renderStatus() {
    $("status-dot").className = "dot state-" + view.state;
    $("status-label").textContent = t("state." + view.state);
    const pause = $("pause");
    pause.textContent = t(view.paused ? "ui.resume" : "ui.pause");
    pause.disabled = !view.configured;
    const box = $("not-configured");
    box.hidden = view.configured;
    if (!view.configured) {
      const names = view.missing.map((kind) => t("component.kind." + kind)).join(", ");
      box.replaceChildren(t("ui.not_configured", { missing: names || "—" }) + " ",
        el("a", { href: "/settings#components", text: t("ui.go_components") }));
    }
  }

  function deviceText(device) {
    if (!device) return t("ui.device_none");
    const name = device.name || t("ui.device_none");
    return device.follows_default ? name + " (" + t("ui.windows_default") + ")" : name;
  }

  function renderDevices() {
    $("input-device").textContent = view.paused ? t("ui.audio.closed_paused") : deviceText(view.devices.input);
    $("output-device").textContent = deviceText(view.devices.output);
    $("output-warning").hidden = !(view.devices.output && view.devices.output.missing);
  }

  function renderLevel(db) {
    const meter = $("meter");
    const fill = $("meter-fill");
    if (db === null || db === undefined) {
      meter.classList.add("idle");
      meter.title = t("ui.level_idle");
      fill.style.width = "0%";
      meter.removeAttribute("aria-valuenow");
      return;
    }
    meter.classList.remove("idle");
    meter.title = t("ui.level") + ": " + db.toFixed(0) + " dBFS";
    const share = Math.max(0, Math.min(1, (db + 60) / 60));
    fill.style.width = (share * 100).toFixed(1) + "%";
    meter.setAttribute("aria-valuenow", db.toFixed(0));
  }

  function renderTasks() {
    const list = $("tasks");
    list.replaceChildren();
    for (const task of view.tasks) {
      const output = task.output && task.output.length ? el("pre", { class: "task-output", text: task.output.join("\n") }) : null;
      list.append(
        el("li", { class: "task" },
          el("div", { class: "task-head" },
            el("strong", { text: task.title }),
            el("span", { class: "muted", text: t("ui.task.started", { time: time(task.started_at) }) }),
            el("button", { type: "button", class: "small danger-outline", text: t("ui.task.stop"),
              onclick: () => api("POST", "/api/tasks/" + encodeURIComponent(task.task_id) + "/stop").catch(Tk.showError) })),
          output));
    }
    $("no-tasks").hidden = view.tasks.length > 0;
  }

  // --- history chat ------------------------------------------------------------------------------

  function answerText(entry) {
    if (entry.answer && entry.answer.length) return entry.answer.map((s) => s.text).join("");
    if (entry.standard) return t("response.code." + entry.standard);
    return "";
  }

  function statusNote(entry) {
    if (entry.answer_deleted) return t("ui.history.answer_deleted");
    if (entry.status === null) return t(entry.background ? "ui.history.running" : "ui.history.open");
    if (entry.status === "interrupted") return t("ui.history.interrupted");
    if (entry.status === "error" && entry.error) {
      const known = t("response.code." + entry.error);
      return t("ui.history.error", { error: known === "response.code." + entry.error ? entry.error : known });
    }
    return null;
  }

  function copyText(entry) {
    const request = [entry.title, entry.data || entry.phrase].filter(Boolean).join(": ");
    return [request, answerText(entry)].filter(Boolean).join("\n");
  }

  function entryNode(entry) {
    const closed = entry.status !== null;
    const check = el("input", { type: "checkbox", class: "select", title: t("ui.history.select"), "aria-label": t("ui.history.select") });
    check.checked = view.selected.has(entry.id);
    check.addEventListener("change", () => {
      if (check.checked) view.selected.add(entry.id);
      else view.selected.delete(entry.id);
      $("export").disabled = view.selected.size === 0;
    });
    const copy = el("button", { type: "button", class: "small", text: t("ui.history.copy") });
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(copyText(entry));
        copy.textContent = t("ui.history.copied");
        setTimeout(() => (copy.textContent = t("ui.history.copy")), 1500);
      } catch (error) {
        Tk.showError({ code: "clipboard" });
      }
    });
    const remove = (part) => api("DELETE", "/api/history/" + encodeURIComponent(entry.id) + "?part=" + part)
      .then((result) => result && loadHistory()).catch(Tk.showError);  // not only via the live message
    const meta = [time(entry.t, true), entry.title, entry.source === "text" ? t("ui.history.typed") : null].filter(Boolean).join(" · ");
    const requestText = entry.data || entry.phrase || "";
    const answer = answerText(entry);
    const note = statusNote(entry);
    return el("article", { class: "exchange", "data-id": entry.id },
      el("div", { class: "bubble request" },
        el("div", { class: "meta", text: meta }),
        requestText ? el("div", { class: "text", text: requestText }) : null),
      answer || note
        ? el("div", { class: "bubble answer" + (entry.status === "error" ? " failed" : "") },
            entry.t_answer ? el("div", { class: "meta", text: time(entry.t_answer) }) : null,
            answer ? el("div", { class: "text", text: answer }) : null,
            note ? el("div", { class: "note", text: note }) : null)
        : null,
      el("div", { class: "exchange-tools" },
        check,
        copy,
        closed && !entry.answer_deleted && (entry.answer.length || entry.standard)
          ? el("button", { type: "button", class: "small", text: t("ui.history.delete_answer"), onclick: () => remove("answer") })
          : null,
        closed ? el("button", { type: "button", class: "small danger-outline", text: t("ui.history.delete"), onclick: () => remove("request") }) : null));
  }

  function boundaryNode() {
    return el("div", { class: "boundary", role: "separator" }, el("span", { text: t("ui.history.boundary") }));
  }

  function renderChat(scrollToEnd) {
    const items = $("chat-items");
    const chat = $("chat");
    const nearEnd = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 80;
    items.replaceChildren();
    const before = new Map();
    let trailing = 0;
    if (!view.searching) {
      for (const b of view.boundaries) {
        if (b.before === null) trailing += 1;
        else before.set(b.before, true);
      }
    }
    for (const entry of view.entries) {
      if (before.has(entry.id)) items.append(boundaryNode());
      items.append(entryNode(entry));
    }
    if (trailing && view.entries.length) items.append(boundaryNode());
    const empty = $("chat-empty");
    empty.hidden = view.entries.length > 0;
    empty.textContent = t(view.searching ? "ui.history.none_found" : "ui.history.empty");
    $("older").hidden = !view.more || view.searching;
    $("export").disabled = view.selected.size === 0;
    if (scrollToEnd || nearEnd) chat.scrollTop = chat.scrollHeight;
  }

  async function loadHistory() {
    const page = await api("GET", "/api/history");
    view.entries = page.entries;
    view.boundaries = page.boundaries;
    view.more = page.entries.length >= 30;
    view.searching = false;
    renderChat(true);
  }

  async function loadOlder() {
    if (!view.entries.length) return;
    const chat = $("chat");
    const height = chat.scrollHeight;
    const page = await api("GET", "/api/history?before=" + encodeURIComponent(view.entries[0].id));
    view.entries = page.entries.concat(view.entries);
    view.boundaries = page.boundaries;
    view.more = page.entries.length >= 30;
    renderChat(false);
    chat.scrollTop = chat.scrollHeight - height;
  }

  async function onHistory(message) {
    if (view.searching) return; // the search result stays until "Show all"
    if (message.change === "cleared") {
      view.entries = [];
      view.boundaries = [];
      view.selected.clear();
      view.more = false;
    } else if (message.change === "boundary") {
      const page = await api("GET", "/api/history?limit=1");
      view.boundaries = page.boundaries;
    } else if (message.change === "deleted") {
      view.entries = view.entries.filter((e) => e.id !== message.entry_id);
      view.selected.delete(message.entry_id);
    } else if (message.entry) {
      const index = view.entries.findIndex((e) => e.id === message.entry.id);
      if (index >= 0) view.entries[index] = message.entry;
      else view.entries.push(message.entry);
    }
    renderChat(message.change === "added");
  }

  async function search(text) {
    if (!text.trim()) return loadHistory();
    const result = await api("GET", "/api/history/search?q=" + encodeURIComponent(text));
    view.entries = result.entries;
    view.searching = true;
    $("search-clear").hidden = false;
    renderChat(true);
  }

  async function exportSelected() {
    const ids = view.entries.map((e) => e.id).filter((id) => view.selected.has(id));
    if (!ids.length) return;
    const file = await api("POST", "/api/history/export", { ids });
    const url = URL.createObjectURL(new Blob([file.text], { type: "text/plain;charset=utf-8" }));
    const a = el("a", { href: url, download: file.filename || "tamakamo-history.txt" });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // --- text box (ARC-9) --------------------------------------------------------------------------

  async function loadCommands(available) {
    const form = $("text-form");
    form.hidden = !available;
    if (!available) return;
    const { commands } = await api("GET", "/api/commands/list");
    const select = $("text-command");
    const current = select.value;
    select.replaceChildren(...commands.map((c) => el("option", { value: c.id, text: c.title })));
    // a typed request is most often a question; Echo is mainly a microphone test
    select.value = current || (commands.some((c) => c.id === "question") ? "question" : commands[0]?.id || "");
  }

  // --- start -------------------------------------------------------------------------------------

  async function refresh() {
    const state = await api("GET", "/api/state");
    Object.assign(view, { state: state.state, paused: state.paused, configured: state.configured,
      missing: state.missing, devices: state.devices });
    $("setup-notice").hidden = state.wizard_done !== false; // FRS-1: resume the unfinished wizard
    renderStatus();
    renderDevices();
    await loadCommands(state.text_input);
    await loadHistory();
  }

  function wantLevel() {
    live.want("level", { type: "level", on: !document.hidden });
  }

  Tk.start(async () => {
    $("pause").addEventListener("click", () =>
      api("POST", "/api/listening", { paused: !view.paused }).then((r) => { view.paused = r.paused; renderStatus(); }).catch(Tk.showError));
    $("stop").addEventListener("click", () => api("POST", "/api/cancel").catch(Tk.showError));
    $("older").addEventListener("click", () => loadOlder().catch(Tk.showError));
    $("new-dialog").addEventListener("click", () =>
      api("POST", "/api/history/new_dialog").then((result) => result && loadHistory()).catch(Tk.showError));
    $("clear").addEventListener("click", () =>
      api("POST", "/api/history/clear").then((result) => result && onHistory({ change: "cleared" })).catch(Tk.showError));
    $("export").addEventListener("click", () => exportSelected().catch(Tk.showError));
    $("search-form").addEventListener("submit", (event) => {
      event.preventDefault();
      search($("search").value).catch(Tk.showError);
    });
    $("search-clear").addEventListener("click", () => {
      $("search").value = "";
      $("search-clear").hidden = true;
      loadHistory().catch(Tk.showError);
    });
    $("text-form").addEventListener("submit", (event) => {
      event.preventDefault();
      const input = $("text-input");
      api("POST", "/api/text", { command_id: $("text-command").value, text: input.value })
        .then(() => (input.value = ""))
        .catch(Tk.showError);
    });
    renderLevel(null);
    await refresh();
    live = Tk.connect({
      open: () => refresh().catch(Tk.showError),
      state: (m) => { view.state = m.state; view.paused = m.paused; renderStatus(); renderDevices(); },
      devices: (m) => { view.devices = { input: m.input, output: m.output }; renderDevices(); },
      tasks: (m) => { view.tasks = m.tasks; renderTasks(); },
      level: (m) => renderLevel(m.db),
      history: (m) => onHistory(m).catch(Tk.showError),
      language: async () => {
        await Tk.loadStrings();
        renderStatus();
        renderDevices();
        renderTasks();
        renderChat(false);
      },
    });
    wantLevel();
    document.addEventListener("visibilitychange", wantLevel);
  });
})();
