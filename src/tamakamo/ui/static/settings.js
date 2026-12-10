// SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Settings pages (FRS-14): General, Audio, Wake phrase, Hotkeys, History, Log, System check, About.
// One section shows at a time; each reads its state from the app whenever it is shown.
"use strict";

(() => {
  const { t, api, el, time } = Tk;
  const $ = (id) => document.getElementById(id);
  let live = null;
  let current = "general";
  let lastAudio = null;

  function flash(id) {
    const node = $(id);
    node.hidden = false;
    setTimeout(() => (node.hidden = true), 1500);
  }

  function deviceText(device) {
    if (!device) return t("ui.device_none");
    return device.follows_default ? device.name + " (" + t("ui.windows_default") + ")" : device.name;
  }

  function download(file) {
    const blob = file.blob || new Blob([file.text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = el("a", { href: url, download: file.filename || "tamakamo.txt" });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // --- General -----------------------------------------------------------------------------------

  async function loadGeneral() {
    const general = await api("GET", "/api/general");
    const select = $("ui-language");
    select.replaceChildren(...general.languages.map((l) => el("option", { value: l.code, text: l.name })));
    select.value = general.language;
    await loadAutostart();
  }

  async function loadAutostart() {
    const state = await api("GET", "/api/autostart");
    const text = $("autostart-state");
    const toggle = $("autostart-toggle");
    const windows = $("autostart-windows");
    if (!state.available) {
      text.textContent = t("ui.autostart.unavailable");
      toggle.hidden = windows.hidden = true;
      return;
    }
    text.textContent = state.enabled ? t("ui.autostart.on") : t(state.reason ? "ui.autostart.reason." + state.reason : "ui.autostart.off");
    toggle.hidden = false;
    toggle.textContent = t(state.enabled ? "ui.autostart.turn_off" : "ui.autostart.turn_on");
    toggle.dataset.enabled = state.enabled ? "1" : "";
    windows.hidden = state.reason !== "disabled_by_user";
  }

  async function setLanguage(language) {
    await api("PUT", "/api/general", { language });
    await Tk.loadStrings(language);
    await loaders[current]();
    flash("language-saved");
  }

  // --- Audio -------------------------------------------------------------------------------------

  function fillDevices(select, autoLabel, devices, setting) {
    const options = [el("option", { value: "auto", text: autoLabel })];
    for (const name of devices) options.push(el("option", { value: name, text: name }));
    if (setting !== "auto" && !devices.includes(setting)) {
      options.push(el("option", { value: setting, text: t("ui.audio.not_connected", { device: setting }) }));
    }
    select.replaceChildren(...options);
    select.value = setting;
  }

  function renderAudio(a) {
    lastAudio = a;
    fillDevices($("input-device"), t("ui.audio.automatic"), a.input.devices, a.input.setting);
    $("input-current").textContent = t("ui.audio.in_use", { device: deviceText(a.input.current) });
    $("bluetooth-warning").hidden = !a.input.bluetooth;
    fillDevices($("output-device"), t("ui.audio.default_output"), a.output.devices, a.output.setting);
    $("output-current").textContent = t("ui.audio.in_use", { device: deviceText(a.output.current) });
    $("audio-output-missing").hidden = !(a.output.current && a.output.current.missing);
    $("echo-enabled").checked = a.echo.setting === "speex";
    $("echo-state").textContent = a.echo.active
      ? t("ui.audio.echo_active", { delay: Math.round(a.echo.delay_ms) })
      : t(a.echo.failed ? "ui.audio.echo_failed" : "ui.audio.echo_off");
    $("other-mode").value = a.other_apps.mode;
    $("duck-level").value = Math.round(a.other_apps.duck_level * 100);
    $("duck-value").textContent = Math.round(a.other_apps.duck_level * 100) + " %";
    $("duck-row").hidden = a.other_apps.mode === "none";
    const error = $("other-error");
    error.hidden = !a.other_apps.last_error;
    error.textContent = a.other_apps.last_error ? t("ui.audio.other_error", { error: a.other_apps.last_error }) : "";
  }

  async function loadAudio() {
    renderAudio(await api("GET", "/api/audio"));
  }

  async function saveAudio(change) {
    renderAudio(await api("PUT", "/api/audio", change));
    flash("audio-saved");
  }

  function renderLevel(db) {
    const meter = $("audio-meter");
    const fill = meter.querySelector(".meter-fill");
    meter.classList.toggle("idle", db === null || db === undefined);
    fill.style.width = db === null || db === undefined ? "0%" : (Math.max(0, Math.min(1, (db + 60) / 60)) * 100).toFixed(1) + "%";
  }

  // --- Wake phrase ---------------------------------------------------------------------------------

  function renderSamples(samples, listening) {
    const list = $("sample-list");
    list.replaceChildren(...samples.map((s) =>
      el("li", { class: "row" },
        el("span", { text: time(s.created, true) + " · " + t("ui.wake.seconds", { seconds: s.seconds.toFixed(1) }) }),
        el("span", { class: "row-tools" },
          el("button", { type: "button", class: "small", text: t("ui.wake.play"), disabled: !listening,
            onclick: () => api("POST", "/api/wake/samples/" + encodeURIComponent(s.id) + "/play").catch(Tk.showError) }),
          el("button", { type: "button", class: "small danger-outline", text: t("ui.history.delete"),
            onclick: () => api("DELETE", "/api/wake/samples/" + encodeURIComponent(s.id))
              .then((r) => renderSamples(r.samples, listening)).catch(Tk.showError) })))));
    $("no-samples").hidden = samples.length > 0;
    $("delete-samples").disabled = !listening || samples.length === 0;
  }

  async function loadWake() {
    const w = await api("GET", "/api/wake");
    const phrase = $("wake-phrase");
    if (document.activeElement !== phrase) phrase.value = w.phrase;
    $("wake-not-listening").hidden = w.listening;
    $("record").disabled = !w.listening;
    $("check").disabled = !w.listening;
    renderSamples(w.samples, w.listening);
  }

  async function record() {
    const button = $("record");
    const status = $("record-status");
    button.disabled = true;
    status.textContent = t("ui.wake.speak_now");
    status.className = "status-line active";
    try {
      const r = await api("POST", "/api/wake/samples/record");
      status.className = "status-line " + (r.sample ? "good" : "bad");
      status.textContent = r.sample
        ? t("ui.wake.saved", { seconds: r.speech_s.toFixed(1) })
        : t("ui.wake.refused." + r.reason);
      renderSamples(r.samples, true);
    } catch (error) {
      status.textContent = "";
      Tk.showError(error);
    } finally {
      button.disabled = false;
    }
  }

  async function check() {
    const seconds = 20;
    const button = $("check");
    const status = $("check-status");
    button.disabled = true;
    status.className = "status-line active";
    let left = seconds;
    status.textContent = t("ui.wake.checking", { seconds: left });
    const timer = setInterval(() => {
      left = Math.max(0, left - 1);
      status.textContent = t("ui.wake.checking", { seconds: left });
    }, 1000);
    try {
      const r = await api("POST", "/api/wake/check", { seconds });
      status.className = "status-line " + (r.reason ? "bad" : "good");
      status.textContent = r.reason ? t("ui.wake.refused." + r.reason) : t("ui.wake.check_result", { count: r.triggers });
    } catch (error) {
      status.textContent = "";
      Tk.showError(error);
    } finally {
      clearInterval(timer);
      button.disabled = false;
    }
  }

  // --- Hotkeys -----------------------------------------------------------------------------------

  const KEY_NAMES = { Space: "Space", Enter: "Enter", Tab: "Tab", Backspace: "Backspace", Pause: "Pause", Insert: "Insert",
    Delete: "Delete", Home: "Home", End: "End", PageUp: "PageUp", PageDown: "PageDown", ArrowLeft: "Left", ArrowUp: "Up",
    ArrowRight: "Right", ArrowDown: "Down" };

  function combination(event) {
    const parts = [];
    if (event.ctrlKey) parts.push("Ctrl");
    if (event.altKey) parts.push("Alt");
    if (event.shiftKey) parts.push("Shift");
    if (event.metaKey) parts.push("Win");
    const code = event.code || "";
    let key = null;
    if (/^Key[A-Z]$/.test(code)) key = code.slice(3);
    else if (/^Digit[0-9]$/.test(code)) key = code.slice(5);
    else if (/^F([1-9]|1[0-9]|2[0-4])$/.test(code)) key = code;
    else if (KEY_NAMES[code]) key = KEY_NAMES[code];
    return key ? parts.concat(key).join("+") : null;
  }

  async function loadHotkeys() {
    const h = await api("GET", "/api/hotkeys");
    $("hotkeys-unavailable").hidden = h.available;
    const rows = $("hotkey-rows");
    rows.replaceChildren(...h.actions.map((item) => {
      const input = el("input", { type: "text", readonly: true, value: item.combination, class: "hotkey",
        "aria-label": t("ui.hotkeys.action." + item.action), title: t("ui.hotkeys.press") });
      input.addEventListener("keydown", (event) => {
        if (event.key === "Tab") return;
        event.preventDefault();
        const value = combination(event);
        if (value) input.value = value;
      });
      const active = item.active && item.active.toLowerCase() === item.combination.toLowerCase();
      const save = el("button", { type: "button", text: t("ui.save"), disabled: !h.available });
      save.addEventListener("click", async () => {
        try {
          await api("PUT", "/api/hotkeys", { action: item.action, combination: input.value });
          $("hotkeys-status").textContent = t("ui.saved");
          $("hotkeys-status").className = "status-line good";
          await loadHotkeys();
        } catch (error) {
          $("hotkeys-status").className = "status-line bad";
          $("hotkeys-status").textContent = t("ui.hotkeys.refused." + error.code, { combination: input.value });
        }
      });
      return el("div", { class: "field hotkey-row" },
        el("label", { text: t("ui.hotkeys.action." + item.action) }),
        el("div", { class: "text-row" }, input, save),
        el("p", { class: "hint", text: active ? t("ui.hotkeys.active") : t("ui.hotkeys.inactive") }));
    }));
    $("hotkeys-restore").disabled = !h.available;
  }

  // --- History settings ------------------------------------------------------------------------------

  async function loadHistorySettings() {
    const h = await api("GET", "/api/history/settings");
    $("history-enabled").checked = h.enabled;
    $("history-disk").checked = h.save_to_disk;
    $("history-limit").value = h.max_entries;
    $("history-stored").textContent = t("ui.history_settings.stored", { count: h.stored });
  }

  async function saveHistorySettings() {
    const limit = parseInt($("history-limit").value, 10);
    const result = await api("PUT", "/api/history/settings", {
      enabled: $("history-enabled").checked, save_to_disk: $("history-disk").checked, max_entries: limit });
    if (result === null) return loadHistorySettings(); // cancelled
    await loadHistorySettings();
    flash("history-saved");
  }

  // --- Log ---------------------------------------------------------------------------------------

  function logDetails(record) {
    if (record.kind === "log") return record.message || "";
    const rest = Object.entries(record).filter(([k]) => !["seq", "t", "kind"].includes(k) && record[k] !== null);
    return rest.map(([k, v]) => k + "=" + (typeof v === "object" ? JSON.stringify(v) : v)).join("  ");
  }

  async function loadLog() {
    const { records } = await api("GET", "/api/logs?limit=300");
    $("log-rows").replaceChildren(...records.reverse().map((r) =>
      el("tr", { class: r.level === "WARNING" || r.level === "ERROR" ? "warn-row" : null },
        el("td", { class: "num", text: typeof r.t === "number" ? r.t.toFixed(1) + " s" : "" }),
        el("td", { text: r.kind === "log" ? (r.level || "") + " " + (r.logger || "").replace("tamakamo.", "") : r.kind }),
        el("td", { class: "details", text: logDetails(r) }))));
  }

  // --- System check --------------------------------------------------------------------------------

  async function loadSystem() {
    const s = await api("GET", "/api/system");
    const items = s.items.map((item) => {
      const values = item.values || {};
      const facts = Object.entries(values).map(([k, v]) => k + ": " + v).join(" · ");
      return el("li", { class: "row system-row" },
        el("span", { class: "badge status-" + item.status, text: t("system.status." + item.status) }),
        el("div", {},
          el("div", { class: "row-title", text: t("system.item." + item.id) }),
          facts ? el("div", { class: "hint", text: facts }) : null,
          item.advice ? el("div", { class: "advice", text: t(item.advice, values) }) : null));
    });
    if (s.gpu) {
      items.push(el("li", { class: "row system-row" }, el("span", { class: "badge status-ok", text: "GPU" }),
        el("div", { class: "hint", text: [s.gpu.name, s.gpu.arch, "driver " + s.gpu.driver,
          s.gpu.vram_free_mib + " / " + s.gpu.vram_total_mib + " MiB"].join(" · ") })));
    }
    $("system-items").replaceChildren(...items);
  }

  // --- About -------------------------------------------------------------------------------------

  function link(url, text) {
    return url ? el("a", { href: url, target: "_blank", rel: "noopener noreferrer", text: text || url }) : el("span", { text: text || "" });
  }

  async function loadAbout() {
    const a = await api("GET", "/api/about");
    $("about-app").replaceChildren(
      el("strong", { text: a.app.name + " " + a.app.version }),
      document.createTextNode(" · " + t("ui.about.licence", { licence: a.app.licence }) + " · "),
      link(a.app.source, t("ui.about.source")),
      document.createTextNode(" · Python " + a.python));
    $("about-libraries").replaceChildren(...a.libraries.map((lib) =>
      el("tr", {}, el("td", {}, link(lib.url, lib.name)), el("td", { text: lib.version || "" }), el("td", { text: lib.licence || "" }))));
    const models = $("about-models");
    models.replaceChildren(...(a.models.length ? a.models.map((m) =>
      el("div", { class: "model" },
        el("div", {}, el("strong", { text: m.id }), document.createTextNode(" · " + t("component.kind." + m.kind) + " · " + m.licence + " · "),
          link(m.source, t("ui.about.model_source"))),
        m.model_card ? el("details", {}, el("summary", { text: "MODEL_CARD" }), el("pre", { text: m.model_card })) : null))
      : [el("p", { class: "muted", text: t("ui.about.no_models") })]));
    const speex = $("about-speexdsp");
    speex.hidden = !a.speexdsp;
    speex.querySelector("pre").textContent = a.speexdsp || "";
  }

  // --- sections ------------------------------------------------------------------------------------

  const loaders = { general: loadGeneral, audio: loadAudio, wake: loadWake, hotkeys: loadHotkeys,
    history: loadHistorySettings, log: loadLog, system: loadSystem, about: loadAbout };

  function show(section) {
    if (!loaders[section]) section = "general";
    current = section;
    for (const name of Object.keys(loaders)) $(name).hidden = name !== section;
    document.querySelectorAll("#side-nav a").forEach((a) => a.classList.toggle("active", a.dataset.section === section));
    if (live) live.want("level", { type: "level", on: section === "audio" && !document.hidden });
    loaders[section]().catch(Tk.showError);
  }

  Tk.start(async () => {
    $("ui-language").addEventListener("change", (e) => setLanguage(e.target.value).catch(Tk.showError));
    $("autostart-toggle").addEventListener("click", (e) =>
      api("PUT", "/api/autostart", { enabled: !e.target.dataset.enabled }).then(loadAutostart).catch(Tk.showError));
    $("autostart-windows").addEventListener("click", () => api("POST", "/api/autostart/windows_settings").catch(Tk.showError));
    $("input-device").addEventListener("change", (e) => saveAudio({ input_device: e.target.value }).catch(Tk.showError));
    $("output-device").addEventListener("change", (e) => saveAudio({ output_device: e.target.value }).catch(Tk.showError));
    $("output-test").addEventListener("click", () => api("POST", "/api/audio/preview").catch(Tk.showError));
    $("echo-enabled").addEventListener("change", (e) =>
      saveAudio({ echo_canceller: e.target.checked ? "speex" : "none" }).catch(Tk.showError));
    $("other-mode").addEventListener("change", (e) => saveAudio({ other_apps: { mode: e.target.value } }).catch(Tk.showError));
    $("duck-level").addEventListener("input", (e) => ($("duck-value").textContent = e.target.value + " %"));
    $("duck-level").addEventListener("change", (e) =>
      saveAudio({ other_apps: { duck_level: parseInt(e.target.value, 10) / 100 } }).catch(Tk.showError));
    $("wake-phrase-save").addEventListener("click", () =>
      api("PUT", "/api/wake", { phrase: $("wake-phrase").value }).then(loadWake).catch(Tk.showError));
    $("record").addEventListener("click", () => record());
    $("delete-samples").addEventListener("click", () => api("POST", "/api/wake/samples/delete_all").then(loadWake).catch(Tk.showError));
    $("check").addEventListener("click", () => check());
    $("hotkeys-restore").addEventListener("click", () => api("POST", "/api/hotkeys/restore").then(loadHotkeys).catch(Tk.showError));
    $("history-save").addEventListener("click", () => saveHistorySettings().catch(Tk.showError));
    $("log-refresh").addEventListener("click", () => loadLog().catch(Tk.showError));
    $("system-refresh").addEventListener("click", () => loadSystem().catch(Tk.showError));
    $("diagnostics").addEventListener("click", () => api("POST", "/api/diagnostics/export").then(download).catch(Tk.showError));

    window.addEventListener("hashchange", () => show(location.hash.slice(1)));
    document.addEventListener("visibilitychange", () => {
      if (live) live.want("level", { type: "level", on: current === "audio" && !document.hidden });
      if (!document.hidden && (current === "general" || current === "audio")) loaders[current]().catch(Tk.showError);
    });
    live = Tk.connect({
      open: () => loaders[current]().catch(Tk.showError),
      level: (m) => renderLevel(m.db),
      devices: () => { if (current === "audio") loadAudio().catch(Tk.showError); },
      language: async () => {
        await Tk.loadStrings();
        await loaders[current]();
      },
    });
    show(location.hash.slice(1));
  });
})();
