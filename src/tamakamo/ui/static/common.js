// SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Shared by the pages: session token, API calls with two-step confirmation (SEC-4), interface strings
// (LNG-10) and the live connection. Every text from the app is inserted as text, never as HTML.
"use strict";

const Tk = (() => {
  // The session token arrives only in the address the app opens (#token=…). The page keeps it in the
  // tab's session storage and takes it out of the address bar at once, also when it appears later
  // without a reload; links between the pages never carry it (SEC-4).
  const TOKEN_KEY = "tamakamo.token";
  let token = null;
  function takeToken() {
    const found = new URLSearchParams(location.hash.slice(1)).get("token");
    if (!found) return false;
    token = found;
    sessionStorage.setItem(TOKEN_KEY, token);
    history.replaceState(null, "", location.pathname + location.search);
    return true;
  }
  if (!takeToken()) token = sessionStorage.getItem(TOKEN_KEY);
  window.addEventListener("hashchange", takeToken);

  let strings = {};
  let language = "en";

  class ApiError extends Error {
    constructor(status, code, body) {
      super(String(code));
      this.status = status;
      this.code = code;
      this.body = body || null;
    }
  }

  function t(key, values) {
    let text = Object.prototype.hasOwnProperty.call(strings, key) ? strings[key] : key;
    if (values) {
      for (const [name, value] of Object.entries(values)) text = text.split("{" + name + "}").join(String(value));
    }
    return text;
  }

  async function api(method, path, body, confirmId) {
    const headers = { "X-Tamakamo-Token": token || "" };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (confirmId) headers["X-Tamakamo-Confirm"] = confirmId;
    const response = await fetch(path, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: "no-store",
      credentials: "omit",
    });
    const type = response.headers.get("Content-Type") || "";
    const json = type.startsWith("application/json") ? await response.json() : null;
    if (response.status === 409 && json && json.confirm) {
      const ok = await confirmDialog(json.effect);
      return ok ? api(method, path, body, json.confirm) : null;
    }
    if (!response.ok) throw new ApiError(response.status, (json && json.error) || response.status, json);
    if (json !== null) return json;
    const disposition = response.headers.get("Content-Disposition") || "";
    const match = /filename="([^"]+)"/.exec(disposition);
    const filename = match ? match[1] : null;
    if (type.startsWith("text/plain")) return { text: await response.text(), filename };
    return { blob: await response.blob(), filename };
  }

  function confirmDialog(effect) {
    const dialog = document.getElementById("confirm-dialog");
    dialog.querySelector(".effect").textContent = effect;
    return new Promise((resolve) => {
      const done = (value) => {
        dialog.removeEventListener("close", onClose);
        resolve(value);
      };
      const onClose = () => done(dialog.returnValue === "ok");
      dialog.addEventListener("close", onClose);
      dialog.returnValue = "";
      dialog.showModal();
    });
  }

  async function loadStrings(requested) {
    const query = requested ? "?language=" + encodeURIComponent(requested) : "";
    const result = await api("GET", "/api/locales" + query);
    strings = result.strings;
    language = result.language;
    document.documentElement.lang = language;
    applyStrings(document);
  }

  function applyStrings(root) {
    root.querySelectorAll("[data-i18n]").forEach((node) => (node.textContent = t(node.dataset.i18n)));
    root.querySelectorAll("[data-i18n-placeholder]").forEach((node) => (node.placeholder = t(node.dataset.i18nPlaceholder)));
    root.querySelectorAll("[data-i18n-title]").forEach((node) => (node.title = t(node.dataset.i18nTitle)));
    root.querySelectorAll("[data-i18n-label]").forEach((node) => node.setAttribute("aria-label", t(node.dataset.i18nLabel)));
    if (document.body.dataset.titleKey) document.title = t(document.body.dataset.titleKey) + " — Tamakamo";
  }

  // Live connection with automatic reconnection; the page rereads its state after every reconnect.
  // The server sends "alive" every 15 s: a connection silent for 45 s is dead even if the browser still
  // calls it open, so the page reconnects (and rereads) instead of showing stale data.
  const SILENT_MS = 45000;
  function connect(handlers) {
    let socket = null;
    let delay = 500;
    let wanted = {};
    let lastHeard = Date.now();
    const banner = document.getElementById("connection");
    setInterval(() => {
      if (socket && socket.readyState === WebSocket.OPEN && Date.now() - lastHeard > SILENT_MS) socket.close();
    }, 5000);
    const open = () => {
      socket = new WebSocket("ws://" + location.host + "/ws", ["tamakamo", "token." + token]);
      socket.onopen = () => {
        delay = 500;
        lastHeard = Date.now();
        banner.hidden = true;
        for (const message of Object.values(wanted)) socket.send(JSON.stringify(message));
        if (handlers.open) handlers.open();
      };
      socket.onmessage = (event) => {
        lastHeard = Date.now();
        const message = JSON.parse(event.data);
        const handler = handlers[message.type];
        if (handler) handler(message);
      };
      socket.onclose = () => {
        banner.hidden = false;
        setTimeout(open, delay);
        delay = Math.min(delay * 2, 5000);
      };
    };
    open();
    return {
      // A standing request, sent again after each reconnect (for example the level subscription).
      want(key, message) {
        wanted[key] = message;
        if (socket && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
      },
    };
  }

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [name, value] of Object.entries(attrs || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (name === "class") node.className = value;
      else if (name === "text") node.textContent = value;
      else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
      else node.setAttribute(name, value === true ? "" : value);
    }
    for (const child of children) if (child !== null && child !== undefined) node.append(child);
    return node;
  }

  function time(iso, withDate) {
    if (!iso) return "";
    const date = new Date(iso);
    const options = withDate
      ? { year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }
      : { hour: "2-digit", minute: "2-digit" };
    return date.toLocaleString(language, options);
  }

  function link(path) {
    return path + "#token=" + encodeURIComponent(token || "");
  }

  function showError(error) {
    const box = document.getElementById("error");
    if (!box) return;
    box.textContent = t("ui.error", { code: error && error.code !== undefined ? error.code : "?" });
    if (error && error.code === "not_configured") {  // listening has no models yet: say which
      const names = ((error.body && error.body.missing) || []).map((kind) => t("component.kind." + kind)).join(", ");
      box.textContent = t("ui.error.not_configured", { missing: names || "—" });
    }
    box.hidden = false;
    setTimeout(() => (box.hidden = true), 6000);
  }

  // Wiring shared by the pages: strings, the missing-token notice, the confirmation dialog buttons.
  async function start(page) {
    await loadStrings();
    document.querySelectorAll("a[data-page]").forEach((a) => {
      a.href = a.dataset.page;  // plain: in this tab the page has the token already
      const newTab = (event) => {  // only a new tab needs it, and removes it from its address at once
        event.preventDefault();
        window.open(link(a.dataset.page), "_blank", "noopener");
      };
      a.addEventListener("click", (event) => { if (event.ctrlKey || event.metaKey || event.shiftKey) newTab(event); });
      a.addEventListener("auxclick", (event) => { if (event.button === 1) newTab(event); });
    });
    const dialog = document.getElementById("confirm-dialog");
    dialog.querySelector(".ok").addEventListener("click", () => dialog.close("ok"));
    dialog.querySelector(".cancel").addEventListener("click", () => dialog.close("cancel"));
    if (!token) {
      document.getElementById("no-token").hidden = false;
      document.querySelector("main").hidden = true;
      return;
    }
    try {
      await page();
    } catch (error) {
      showError(error);
    }
  }

  return { t, api, loadStrings, applyStrings, connect, el, time, link, showError, start, language: () => language };
})();
