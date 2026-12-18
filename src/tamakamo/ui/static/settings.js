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
    if (!device || !device.name) return t("ui.device_none");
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
    const windows = $("autostart-windows");
    $("autostart-label").hidden = !state.available;
    $("autostart-check").checked = !!state.enabled;
    if (!state.available) {
      text.textContent = t("ui.autostart.unavailable");
      windows.hidden = true;
      return;
    }
    text.textContent = state.enabled ? t("ui.autostart.on") : t(state.reason ? "ui.autostart.reason." + state.reason : "ui.autostart.off");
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
    const names = (a.missing || []).map((kind) => t("component.kind." + kind)).join(", ");
    $("audio-unconfigured").hidden = a.configured;  // without models nothing opens the microphone (FRS-12)
    $("audio-unconfigured-text").textContent = t("ui.audio.not_configured", { missing: names || "—" });
    $("mic-check").disabled = !a.configured;
    $("audio-paused").hidden = !a.paused || !a.configured;  // the microphone is closed: no level, no check, any device
    fillDevices($("input-device"), t("ui.audio.automatic"), a.input.devices, a.input.setting);
    $("input-current").textContent = !a.configured ? t("ui.audio.closed_unconfigured")
      : a.paused ? t("ui.audio.closed_paused")  // closed: the choice applies on resume
      : t("ui.audio.in_use", { device: deviceText(a.input.current) });
    $("bluetooth-warning").hidden = !a.input.bluetooth;
    fillDevices($("output-device"), t("ui.audio.default_output"), a.output.devices, a.output.setting);
    $("output-current").textContent = t("ui.audio.in_use", { device: deviceText(a.output.current) });
    $("audio-output-missing").hidden = !(a.output.current && a.output.current.missing);
    renderEcho(a);
    $("other-mode").value = a.other_apps.mode;
    $("duck-level").value = Math.round(a.other_apps.duck_level * 100);
    $("duck-value").textContent = Math.round(a.other_apps.duck_level * 100) + " %";
    $("duck-row").hidden = a.other_apps.mode === "none";
    const error = $("other-error");
    error.hidden = !a.other_apps.last_error;
    error.textContent = a.other_apps.last_error ? t("ui.audio.other_error", { error: a.other_apps.last_error }) : "";
  }

  // RUN-11: the global switch, and below it the choice for the output device in use.
  function renderEcho(a) {
    const enabled = a.echo.setting === "speex";
    const device = a.echo_device;
    const known = !!(device && device.name);
    $("echo-enabled").checked = enabled;
    $("echo-device-row").hidden = !enabled || !known;
    if (known) {
      $("echo-device-label").textContent = t("ui.audio.echo_for", { device: device.name });
      $("echo-device").replaceChildren(
        el("option", { value: "auto", text: t(device.automatic ? "ui.audio.echo_auto_on" : "ui.audio.echo_auto_off") }),
        el("option", { value: "on", text: t("ui.audio.echo_choice_on") }),
        el("option", { value: "off", text: t("ui.audio.echo_choice_off") }));
      $("echo-device").value = device.choice;
      $("echo-device").dataset.device = device.name;
    }
    let state = "ui.audio.echo_off";
    if (enabled && known && !device.on) state = "ui.audio.echo_device_off";
    else if (a.echo.failed) state = "ui.audio.echo_failed";
    else if (a.echo.active) state = known && device.delay_ms !== null ? "ui.audio.echo_measured" : "ui.audio.echo_active";
    else if (enabled && !a.configured) state = null;  // not listening yet: the notice above says why
    $("echo-state").textContent = state ? t(state, { delay: known ? Math.round(device.delay_ms) : 0 }) : "";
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
    if (!w.listening) {
      const names = (w.missing || []).map((kind) => t("component.kind." + kind)).join(", ");
      $("wake-not-listening").textContent = t("ui.wake.not_configured", { missing: names || "—" });
    }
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
      if (wizardMode) await refreshWizard();
    } catch (error) {
      status.textContent = "";
      Tk.showError(error);
    } finally {
      button.disabled = false;
    }
  }

  async function micCheck() {  // FRS-3: "say something", on the raw microphone
    const button = $("mic-check");
    const status = $("mic-check-status");
    button.disabled = true;
    status.textContent = t("ui.audio.mic_check_speak");
    status.className = "status-line active";
    try {
      const r = await api("POST", "/api/audio/check");
      status.className = "status-line " + (r.reason ? "bad" : "good");
      status.textContent = r.reason
        ? t("ui.audio.mic_check." + r.reason)
        : t("ui.audio.mic_check.ok", { level: Math.round(r.level_db) });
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

  // --- download review (DL-2): nothing downloads before "Download" ---------------------------------

  function bytes(n) {
    if (n === null || n === undefined) return "—";
    if (n >= 1024 ** 3) return (n / 1024 ** 3).toFixed(1) + " GB";
    if (n >= 1024 ** 2) return Math.round(n / 1024 ** 2) + " MB";
    return Math.max(1, Math.round(n / 1024)) + " KB";
  }

  function licenceBadge(c) {
    return el("span", { class: "badge small-badge " + (c.needs_confirmation ? "status-warning" : "status-ok"),
      title: c.licence_source || "", text: (c.licence_spdx || t("license.class." + c.licence_class)) });
  }

  let plan = { ids: [], confirmed: [] };

  async function reviewDownload(ids) {
    plan = { ids, confirmed: [] };
    await renderPlan();
    $("plan-dialog").showModal();
  }

  async function renderPlan() {
    const p = await api("POST", "/api/components/plan", { ids: plan.ids, confirmed: plan.confirmed });
    $("plan-rows").replaceChildren(...p.items.map((c) => el("tr", {},
      el("td", {}, el("div", { class: "name", text: c.id }), el("div", { class: "sub", text: t("component.kind." + c.kind) })),
      el("td", { class: "num", text: bytes(c.download_bytes) }),
      el("td", {}, licenceBadge(c)),
      el("td", { class: "sub", text: c.hosts.join(", ") }))));
    const confirm = $("plan-confirm");
    const marked = p.items.filter((c) => c.needs_confirmation);
    confirm.replaceChildren(...marked.map((c) => {
      const box = el("input", { type: "checkbox" });
      box.checked = plan.confirmed.includes(c.id);
      box.addEventListener("change", () => {
        plan.confirmed = box.checked ? plan.confirmed.concat(c.id) : plan.confirmed.filter((x) => x !== c.id);
        renderPlan().catch(Tk.showError);
      });
      return el("label", { class: "check" }, box,
        el("span", { text: t(c.kind === "gpu_runtime" ? "ui.plan.confirm_gpu" : "ui.plan.confirm_licence",
          { component: c.id, licence: t("license.class." + c.licence_class) }) }));
    }));
    $("plan-summary").textContent = t("ui.plan.summary", { download: bytes(p.download_bytes), needed: bytes(p.needed_bytes), free: bytes(p.free_bytes) });
    const problem = $("plan-problem");
    const blocking = p.ok ? null : p.reason;
    problem.hidden = !blocking || blocking === "needs_confirmation";
    problem.textContent = blocking ? t("ui.plan.reason." + blocking) : "";
    $("plan-download").disabled = !p.ok || p.items.length === 0;
  }

  async function startDownload() {
    const p = await api("POST", "/api/components/install", { ids: plan.ids, confirmed: plan.confirmed });
    if (!p.ok) {
      $("plan-problem").hidden = false;
      $("plan-problem").textContent = t("ui.plan.reason." + p.reason);
      return;
    }
    $("plan-dialog").close();
    await loaders[current]();
  }

  // --- Components (section 6.2) ------------------------------------------------------------------

  let componentsData = null;
  const selected = new Set();

  function myLanguages() {
    return languagesData ? new Set([languagesData.command, ...languagesData.data, ...languagesData.output]) : null;
  }

  function stateText(c) {
    if (c.state === "downloading" && c.total) return t("component.state.downloading") + " " + Math.floor((100 * c.done) / c.total) + " %";
    const text = t("component.state." + c.state);
    return c.error ? text + " · " + t("component.error." + c.error) : text;
  }

  function componentRow(c) {
    const box = el("input", { type: "checkbox", "aria-label": c.id });
    box.checked = selected.has(c.id);
    box.disabled = !c.available || c.state === "installed" || ["queued", "downloading", "verifying", "extracting"].includes(c.state);
    box.addEventListener("change", () => {
      if (box.checked) selected.add(c.id); else selected.delete(c.id);
      $("components-review").disabled = selected.size === 0;
    });
    const action = (name, label, cls) => el("button", { type: "button", class: "small " + (cls || ""), text: t(label),
      onclick: () => api("POST", "/api/components/" + encodeURIComponent(c.id) + "/" + name).then(loadComponents).catch(Tk.showError) });
    const actions = [];
    if (["queued", "downloading"].includes(c.state)) actions.push(action("pause", "ui.components.pause"), action("cancel", "ui.components.cancel", "danger-outline"));
    if (c.state === "paused") actions.push(action("resume", "ui.components.resume"), action("cancel", "ui.components.cancel", "danger-outline"));
    if (["installed", "damaged", "outdated"].includes(c.state)) {
      actions.push(action("verify", "ui.components.verify"));
      actions.push(el("button", { type: "button", class: "small danger-outline", text: t("ui.history.delete"),
        onclick: () => api("DELETE", "/api/components/" + encodeURIComponent(c.id)).then(loadComponents).catch(Tk.showError) }));
    }
    const names = c.languages.map((code) => t("language.name." + code) === "language.name." + code ? code : t("language.name." + code));
    let progress = null;
    if (c.state === "downloading" && c.total) {
      const bar = el("div", {});
      bar.style.width = ((100 * c.done) / c.total).toFixed(1) + "%";
      progress = el("div", { class: "progress" }, bar);
    }
    return el("tr", { "data-id": c.id },
      el("td", {}, box),
      el("td", {},
        el("div", { class: "name" }, document.createTextNode(c.id),
          c.recommended ? el("span", { class: "badge small-badge status-ok", text: t("ui.components.recommended") }) : null,
          !c.verified && c.languages.length ? el("span", { class: "badge small-badge status-warning", text: t("language.not_verified") }) : null),
        el("div", { class: "sub", text: [t("component.kind." + c.kind), names.join(", ")].filter(Boolean).join(" · ") })),
      el("td", { class: "num", text: bytes(c.download_bytes) }),
      el("td", {}, licenceBadge(c)),
      el("td", {}, el("div", { class: "sub", text: stateText(c) }), progress,
        actions.length ? el("div", { class: "actions" }, ...actions) : null));
  }

  function renderComponents() {
    const d = componentsData;
    const kinds = [...new Set(d.components.map((c) => c.kind))];
    const kindSelect = $("component-kind");
    const kind = kindSelect.value || "";
    kindSelect.replaceChildren(el("option", { value: "", text: t("ui.components.all_kinds") }),
      ...kinds.map((k) => el("option", { value: k, text: t("component.kind." + k) })));
    kindSelect.value = kinds.includes(kind) ? kind : "";
    const mine = $("component-mine").checked ? myLanguages() : null;
    const rows = d.components.filter((c) => (!kindSelect.value || c.kind === kindSelect.value) &&
      (!mine || c.languages.length === 0 || c.languages.some((l) => mine.has(l))));
    $("component-rows").replaceChildren(...rows.map(componentRow));
    $("components-review").disabled = selected.size === 0;
    const dir = $("models-dir");
    if (document.activeElement !== dir) dir.value = d.setting || d.models_dir;
    $("models-dir-info").textContent = t(d.latin ? "ui.components.models_dir_info" : "ui.components.models_dir_not_latin",
      { folder: d.models_dir, free: bytes(d.free_bytes) });
  }

  async function loadComponents() {
    if (!languagesData) languagesData = await api("GET", "/api/languages");
    componentsData = await api("GET", "/api/components");
    for (const id of [...selected]) {
      const c = componentsData.components.find((x) => x.id === id);
      if (!c || c.state === "installed") selected.delete(id);
    }
    renderComponents();
  }

  function onComponent(m) {
    if (!componentsData) return;
    const c = componentsData.components.find((x) => x.id === m.id);
    if (!c) return;
    if (m.state) { c.state = m.state; c.error = m.error || null; }
    if (m.total) { c.state = c.state === "queued" ? "downloading" : c.state; c.done = m.done; c.total = m.total; }
    if (current === "components") {
      const row = document.querySelector('#component-rows tr[data-id="' + CSS.escape(m.id) + '"]');
      if (row) row.replaceWith(componentRow(c));
    }
    if (m.state && current === "languages") loadLanguages().catch(Tk.showError);
  }

  // --- Languages (LNG-1 ... LNG-6, LNG-13) ---------------------------------------------------------

  let languagesData = null;

  async function saveLanguages(change) {
    const result = await api("PUT", "/api/languages", change);
    if (result === null) return loadLanguages(); // cancelled
    languagesData = result;
    renderLanguages();
    flash("languages-saved");
  }

  function languageRow(kind, code, index, list) {
    const l = languagesData;
    const option = l.options[kind].find((o) => o.code === code) || { verified: true };
    const tools = [];
    if (kind === "output") {
      const voices = l.voice_options[code] || [];
      const none = !l.voices[code];  // never show a voice as chosen when none is (LNG-6)
      const select = el("select", { "aria-label": t("ui.languages.voice") },
        ...(none ? [el("option", { value: "", text: t("ui.languages.no_voice_option") })] : []),
        ...voices.map((v) => el("option", { value: v.id, text: v.id + (v.installed ? "" : " · " + t("component.state.not_installed")) })));
      select.value = l.voices[code] || "";
      select.addEventListener("change", () => select.value && saveLanguages({ voices: { [code]: select.value } }).catch(Tk.showError));
      if (none) tools.push(el("span", { class: "badge small-badge status-warning", text: t("ui.languages.no_voice") }));
      const chosen = voices.find((v) => v.id === select.value);
      tools.push(select, el("button", { type: "button", class: "small", text: t("ui.responses.listen"), disabled: !(chosen && chosen.installed),
        onclick: () => api("POST", "/api/languages/voices/" + encodeURIComponent(select.value) + "/preview", { language: code }).catch(Tk.showError) }));
    }
    if (index > 0) tools.push(el("button", { type: "button", class: "small", text: t("ui.languages.make_primary"),
      onclick: () => saveLanguages({ [kind]: [code, ...list.filter((x) => x !== code)] }).catch(Tk.showError) }));
    if (list.length > 1) tools.push(el("button", { type: "button", class: "small danger-outline", text: t("ui.languages.remove"),
      onclick: () => saveLanguages({ [kind]: list.filter((x) => x !== code) }).catch(Tk.showError) }));
    return el("li", { class: "row lang-row" },
      el("span", {}, el("span", { class: "lang-name", text: l.names[code] || code }),
        index === 0 ? el("span", { class: "badge small-badge status-ok", text: t("ui.languages.primary") }) : null,
        option.verified ? null : el("span", { class: "badge small-badge status-warning", text: t("language.not_verified") })),
      el("span", { class: "row-tools" }, ...tools));
  }

  function fillAdd(select, kind, list) {
    const rest = languagesData.options[kind].filter((o) => !list.includes(o.code));
    select.replaceChildren(...rest.map((o) => el("option", { value: o.code, text: o.name + (o.verified ? "" : " · " + t("language.not_verified")) })));
    select.disabled = rest.length === 0;
    select.nextElementSibling.disabled = rest.length === 0;
  }

  function renderLanguages() {
    const l = languagesData;
    const command = $("lang-command");
    command.replaceChildren(...l.options.command.map((o) => el("option", { value: o.code,
      text: o.name + (o.verified ? "" : " · " + t("language.not_verified")) + (o.installed ? "" : " · " + t("component.state.not_installed")) })));
    command.value = l.command;
    $("lang-data").replaceChildren(...l.data.map((code, i) => languageRow("data", code, i, l.data)));
    $("lang-output").replaceChildren(...l.output.map((code, i) => languageRow("output", code, i, l.output)));
    fillAdd($("lang-data-add"), "data", l.data);
    fillAdd($("lang-output-add"), "output", l.output);
    const scripts = {};
    for (const code of l.output) for (const s of l.scripts[code] || []) (scripts[s] = scripts[s] || []).push(code);
    $("script-voices").replaceChildren(...Object.entries(scripts).map(([script, codes]) => {
      const select = el("select", { "aria-label": t("ui.languages.script." + script) },
        ...codes.map((code) => el("option", { value: code, text: l.names[code] || code })));
      select.value = l.script_voices[script] || codes[0];
      select.addEventListener("change", () =>
        saveLanguages({ script_voices: { ...l.script_voices, [script]: select.value } }).catch(Tk.showError));
      return el("div", { class: "range-row" }, el("span", { text: t("ui.languages.script." + script) }), select);
    }));
    $("script-voices-field").hidden = Object.keys(scripts).length === 0;
    const notes = [];
    if (!l.shipped.commands.includes(l.command)) notes.push(t("ui.languages.no_phrases", { language: l.names[l.command] || l.command }));
    const noResponses = l.output.filter((c) => !l.shipped.responses.includes(c));
    if (noResponses.length) notes.push(t("ui.languages.no_responses", { languages: noResponses.map((c) => l.names[c] || c).join(", ") }));
    $("lang-shipped").hidden = notes.length === 0;
    $("lang-shipped").textContent = notes.join(" ");
    $("lang-missing-field").hidden = l.missing.length === 0;
    $("lang-missing").replaceChildren(...l.missing.map((c) => el("li", { class: "row" },
      el("span", {}, el("span", { class: "lang-name", text: c.id }), el("span", { class: "hint", text: " · " + t("component.kind." + c.kind) })),
      el("span", { class: "num", text: bytes(c.download_bytes) }))));
  }

  async function loadLanguages() {
    languagesData = await api("GET", "/api/languages");
    renderLanguages();
  }

  // --- Commands (CMD-1 ... CMD-4, CMD-6, CMD-7, CMD-17) --------------------------------------------

  let commandsData = null;
  let editing = null; // {original_id, record}

  function langName(code) {
    if (!code) return "";
    const key = "language.name." + code;
    return t(key) === key ? code : t(key);
  }

  function findingText(f) {
    return t("ui.commands.finding." + f.code, { phrase: f.phrase, other: f.other_phrase || "", command: f.other_command || "",
      words: (f.words || []).join(", "), similarity: f.similarity !== null && f.similarity !== undefined ? Math.round(f.similarity * 100) + " %" : "" });
  }

  function renderFindings(list, errors, findings) {
    list.replaceChildren(
      ...errors.map((e) => el("li", { class: "error", text: e })),
      ...findings.map((f) => el("li", { class: f.level, text: findingText(f) })));
  }

  function readyText(code) {  // CMD-7: "no_voice:ru" names the language
    const [kind, language] = String(code).split(":");
    return t("ui.commands.ready." + kind, { language: language ? langName(language) : "" });
  }

  function commandsStatus(text, good) {
    const line = $("commands-status");
    line.className = "status-line " + (good ? "good" : "bad");
    line.textContent = text;
  }

  function commandRow(item) {
    const r = item.record;
    const language = commandsData.language;
    const phrases = ((r.phrases || {})[language]) || [];
    const enabled = r.enabled !== false;
    const toggle = el("button", { type: "button", class: "small", text: t(enabled ? "ui.commands.disable" : "ui.commands.enable"),
      onclick: () => api("PUT", "/api/commands/" + encodeURIComponent(r.id) + "/enabled", { enabled: !enabled }).then(loadCommands).catch(Tk.showError) });
    const tools = [el("button", { type: "button", class: "small", text: t("ui.commands.edit"), onclick: () => openEditor(r) }), toggle];
    if (!r.builtin) tools.push(el("button", { type: "button", class: "small danger-outline", text: t("ui.history.delete"),
      onclick: () => api("DELETE", "/api/commands/" + encodeURIComponent(r.id)).then(loadCommands).catch(Tk.showError) }));
    return el("div", { class: "command-row" + (enabled ? "" : " disabled") },
      el("div", { class: "command-head" },
        el("strong", { text: r.title || r.id }),
        r.builtin ? el("span", { class: "badge small-badge status-ok", text: t("ui.commands.builtin") }) : null,
        !enabled ? el("span", { class: "badge small-badge", text: t("ui.commands.disabled") }) : null,
        item.ready ? el("span", { class: "badge small-badge status-warning", title: readyText(item.ready), text: t("ui.commands.not_ready") }) : null,
        el("span", { class: "command-type", text: t("ui.commands.type_of", { type: t("ui.commands.type." + ((r.action || {}).type || "")) }) }),
        el("span", { class: "row-tools" }, ...tools)),
      el("div", { class: "chips" }, ...(phrases.length ? phrases.map((p) =>
        el("span", { class: "chip" + (item.single_word.includes(p) ? " single" : ""), title: item.single_word.includes(p) ? t("ui.commands.single_word") : "", text: p }))
        : [el("span", { class: "hint", text: t("ui.commands.ready.no_phrases") })])),
      item.ready ? el("p", { class: "warning-text", text: readyText(item.ready) }) : null);
  }

  function renderCommands() {
    const d = commandsData;
    $("commands-counts").textContent = t("ui.commands.counts", { commands: d.enabled, phrases: d.phrases, language: langName(d.language) });
    const many = $("commands-many");
    many.hidden = d.enabled < d.warn_from;
    many.textContent = t(d.enabled >= d.confirm_from - 1 ? "ui.commands.too_many" : "ui.commands.many", { count: d.enabled });
    $("commands-trap").hidden = d.trap_words;
    $("command-rows").replaceChildren(...d.commands.map(commandRow));
    $("test-voice").disabled = !d.voice_test;
  }

  async function loadCommands() {
    commandsData = await api("GET", "/api/commands");
    if (!languagesData) languagesData = await api("GET", "/api/languages");
    renderCommands();
    await loadScripts();
  }

  // --- Script registry (CMD-11 ... CMD-15) -----------------------------------------------------------

  let scriptsData = null;
  let editingScript = null;

  async function loadScripts() {
    scriptsData = await api("GET", "/api/scripts");
    $("script-rows").replaceChildren(...(scriptsData.scripts.length ? scriptsData.scripts.map(scriptRow)
      : [el("p", { class: "hint", text: t("ui.scripts.none") })]));
  }

  function scriptRow(s) {
    const tools = [el("button", { type: "button", class: "small", text: t("ui.commands.edit"), onclick: () => openScript(s) })];
    if (s.state === "changed") tools.unshift(el("button", { type: "button", class: "small", text: t("ui.scripts.confirm_again"),
      onclick: () => api("POST", "/api/scripts/" + encodeURIComponent(s.id) + "/confirm", {}).then(afterScripts).catch(scriptError) }));
    tools.push(el("button", { type: "button", class: "small danger-outline", text: t("ui.scripts.remove"),
      onclick: () => api("DELETE", "/api/scripts/" + encodeURIComponent(s.id)).then(afterScripts).catch(Tk.showError) }));
    return el("div", { class: "command-row" },
      el("div", { class: "command-head" },
        el("strong", { text: s.title }),
        s.state ? el("span", { class: "badge small-badge status-warning", text: t("ui.scripts.state." + s.state) }) : null,
        s.running ? el("span", { class: "badge small-badge status-ok", text: t("ui.scripts.running") }) : null,
        el("span", { class: "row-tools" }, ...tools)),
      el("p", { class: "command-line", text: s.command_line.map((part) => (/\s/.test(part) || !part ? '"' + part + '"' : part)).join(" ") }),
      el("p", { class: "hint", text: t("ui.scripts.summary", { data_via: t("ui.scripts.f.data_via." + s.data_via),
        output: t("ui.scripts.f.output." + s.output), seconds: s.timeout_s }) }),
      s.state ? el("p", { class: "hint", text: t("ui.scripts.state_hint." + s.state) }) : null,
      el("p", { class: "hint", text: s.used_by.length ? t("ui.scripts.used_by", { commands: s.used_by.join(", ") }) : t("ui.scripts.unused") }));
  }

  async function afterScripts(result) {
    if (result === null) return;  // the confirmation was cancelled
    await loadCommands();
  }

  function scriptError(error) {
    if (error.status === 409 && error.body && error.body.errors) {
      Tk.showError(new Error(error.body.errors.map((e) => t("ui.scripts.error." + e)).join("; ")));
      return;
    }
    Tk.showError(error);
  }

  function openScript(s) {
    editingScript = s ? s.id : null;
    $("script-dialog-title").textContent = s ? s.title : t("ui.scripts.register");
    $("sc-title").value = s ? s.title : "";
    $("sc-path").value = s ? s.path : "";
    $("sc-args").value = s ? s.args.join("\n") : "";
    $("sc-cwd").value = s && s.cwd ? s.cwd : "";
    $("sc-timeout").value = s ? s.timeout_s : 30;
    $("sc-data-via").value = s ? s.data_via : "stdin";
    $("sc-output").value = s ? s.output : "say";
    const outputs = commandsData ? commandsData.output_languages : [];
    fillSelect($("sc-language"), [["", t("ui.scripts.f.language_default")]].concat(outputs.map((c) => [c, langName(c)])),
      s && s.output_language ? s.output_language : "");
    $("sc-errors").replaceChildren();
    $("script-dialog").showModal();
  }

  async function saveScript() {
    const script = {
      title: $("sc-title").value.trim(), path: $("sc-path").value.trim(),
      args: $("sc-args").value.split("\n").map((a) => a.trim()).filter(Boolean),
      cwd: $("sc-cwd").value.trim() || null, timeout_s: parseFloat($("sc-timeout").value) || 0,
      data_via: $("sc-data-via").value, output: $("sc-output").value, output_language: $("sc-language").value || null,
    };
    let result;
    try {
      result = await api("POST", "/api/scripts/save", { script, original_id: editingScript });
    } catch (error) {
      if ((error.status === 422 || error.status === 409) && error.body && error.body.errors) {
        $("sc-errors").replaceChildren(...error.body.errors.map((e) => el("li", { class: "error", text: t("ui.scripts.error." + e) })));
        return;
      }
      throw error;
    }
    if (result === null) return;  // not confirmed: the dialog stays open
    $("script-dialog").close();
    await loadCommands();
  }

  function fillSelect(select, options, value) {
    select.replaceChildren(...options.map(([v, label]) => el("option", { value: v, text: label })));
    select.value = value;
  }

  function showFor(type) {
    document.querySelectorAll("#command-dialog .translate-only").forEach((n) => (n.hidden = type !== "llm.translate"));
    document.querySelectorAll("#command-dialog .llm-only").forEach((n) => (n.hidden = !type.startsWith("llm.") || type === "llm.translate"));
    const background = $("cmd-run").value === "background";
    document.querySelectorAll("#command-dialog .script-only").forEach((n) =>
      (n.hidden = type !== "script.run" || (n.classList.contains("background-only") && !background)));
  }

  function openEditor(record) {
    const d = commandsData;
    const r = JSON.parse(JSON.stringify(record || { title: "", enabled: true, phrases: {}, data: { mode: "required", language: "@primary" },
      action: { type: "llm.answer", params: {} }, output: { speak: true, show: true } }));
    editing = { original_id: record ? record.id : null, record: r };
    $("command-dialog-title").textContent = record ? (r.title || r.id) : t("ui.commands.new");
    $("cmd-title").value = r.title || "";
    const type = (r.action || {}).type || "llm.answer";
    fillSelect($("cmd-type"), (record ? [type] : d.types).map((v) => [v, t("ui.commands.type." + v)]), type);
    $("cmd-type").disabled = !!record;
    $("cmd-phrases").value = (((r.phrases || {})[d.language]) || []).join("\n");
    const data = r.data || {};
    $("cmd-data-mode").value = data.mode || "required";
    const dataOpts = [["@primary", t("ui.commands.primary", { language: langName(d.data_languages[0]) })], ["none", t("ui.commands.data.none")]]
      .concat(d.data_languages.map((c) => [c, langName(c)]));
    fillSelect($("cmd-data-language"), dataOpts, data.language || "@primary");
    $("cmd-max-seconds").value = data.max_seconds || "";
    const out = r.output || {};
    fillSelect($("cmd-answer-language"), [["", t("ui.commands.auto_answer")]].concat(d.output_languages.map((c) => [c, langName(c)])), out.language || "");
    const params = (r.action || {}).params || {};
    const sources = (languagesData ? languagesData.options.data.map((o) => o.code) : d.data_languages);
    const targets = (languagesData ? languagesData.options.output.map((o) => o.code) : d.output_languages);
    fillSelect($("cmd-from"), sources.map((c) => [c, langName(c)]), params.from || sources[0]);
    fillSelect($("cmd-to"), targets.map((c) => [c, langName(c)]), params.to || d.language);
    $("cmd-explain").checked = !!params.explain;
    $("cmd-history").value = String(params.history ?? (type === "llm.explain" ? 1 : 0));
    $("cmd-prompt").value = params.prompt || "";
    $("cmd-speak").checked = out.speak !== false;
    $("cmd-show").checked = out.show !== false;
    const scripts = (scriptsData ? scriptsData.scripts : []);  // CMD-26: a registered script and its run mode
    fillSelect($("cmd-script"), scripts.length ? scripts.map((s) => [s.id, s.title]) : [["", t("ui.commands.no_scripts")]],
      params.script || (scripts[0] ? scripts[0].id : ""));
    $("cmd-run").value = params.run || "foreground";
    $("cmd-if-running").value = params.if_running || "refuse";
    $("cmd-task-timeout").value = params.timeout_s || "";
    if (!record && type === "script.run") $("cmd-data-mode").value = "optional";
    showFor(type);
    $("cmd-findings").replaceChildren();
    $("cmd-suggestions").replaceChildren();
    $("cmd-suggest-status").textContent = "";
    $("cmd-suggest-row").hidden = d.builtin_set !== false;  // LNG-11: a command language without shipped phrases
    $("command-dialog").showModal();
  }

  function collectRecord() {
    const d = commandsData;
    const r = editing.record;
    const type = $("cmd-type").value;
    r.title = $("cmd-title").value.trim() || r.id || "";
    r.phrases = Object.assign({}, r.phrases || {}, { [d.language]: $("cmd-phrases").value.split("\n").map((p) => p.trim()).filter(Boolean) });
    const seconds = parseFloat($("cmd-max-seconds").value);
    r.data = { mode: $("cmd-data-mode").value, language: $("cmd-data-mode").value === "none" ? "none" : $("cmd-data-language").value };
    if (r.data.language === "none" && r.data.mode !== "none") r.data.language = "@primary";
    if (seconds > 0) r.data.max_seconds = seconds;
    const params = Object.assign({}, (r.action || {}).params || {});
    if (type === "llm.translate") {
      Object.assign(params, { from: $("cmd-from").value, to: $("cmd-to").value, explain: $("cmd-explain").checked });
      r.data.language = params.from;
    } else if (type.startsWith("llm.")) {
      params.history = parseInt($("cmd-history").value, 10);
      if (type === "llm.explain" && params.history < 1) params.history = 1;
    } else if (type === "script.run") {
      Object.assign(params, { script: $("cmd-script").value, run: $("cmd-run").value, if_running: $("cmd-if-running").value });
      const limit = parseFloat($("cmd-task-timeout").value);
      if (params.run === "background" && limit > 0) params.timeout_s = limit; else delete params.timeout_s;
    }
    const prompt = $("cmd-prompt").value.trim();
    if (type.startsWith("llm.") && type !== "llm.translate") { if (prompt) params.prompt = prompt; else delete params.prompt; }
    r.action = { type, params };
    const answer = type === "llm.translate" ? params.to : $("cmd-answer-language").value;
    r.output = Object.assign({}, r.output || {}, { speak: $("cmd-speak").checked, show: $("cmd-show").checked });
    if (answer) r.output.language = answer; else delete r.output.language;
    return r;
  }

  async function suggestPhrases() {  // LNG-11: the LLM proposes, CMD-3 checks, the user adds and saves
    const button = $("cmd-suggest");
    const status = $("cmd-suggest-status");
    button.disabled = true;
    status.className = "status-line active";
    status.textContent = t("ui.suggest.waiting");
    try {
      const r = await api("POST", "/api/commands/suggest", { record: collectRecord() });
      status.className = "status-line " + (r.error ? "bad" : "");
      status.textContent = r.error ? t("ui.suggest.error." + r.error) : t("ui.suggest.phrases_hint");
      $("cmd-suggestions").replaceChildren(...r.suggestions.map((s) => el("li", { class: s.refused ? "error" : "" },
        el("strong", { text: s.phrase }), " ",
        el("span", { class: "hint", text: "← " + s.source }), " ",
        s.refused ? el("span", { text: s.findings.filter((f) => f.level === "error").map(findingText).join("; ") })
          : el("button", { type: "button", class: "small", text: t("ui.suggest.use"), onclick: (e) => {
            const area = $("cmd-phrases");
            const lines = area.value.split("\n").map((p) => p.trim()).filter(Boolean);
            if (!lines.includes(s.phrase)) area.value = lines.concat([s.phrase]).join("\n");
            e.target.disabled = true;
          } }))));
    } catch (error) {
      status.textContent = "";
      Tk.showError(error);
    } finally {
      button.disabled = false;
    }
  }

  async function checkRecord() {
    const result = await api("POST", "/api/commands/check", { record: collectRecord() });
    renderFindings($("cmd-findings"), result.errors, result.findings);
    if (result.ready && !result.errors.length) $("cmd-findings").append(el("li", { class: "warning", text: readyText(result.ready) }));
    else if (!result.errors.length && !result.findings.length) $("cmd-findings").append(el("li", { class: "good", text: t("ui.commands.ready_ok") }));
  }

  async function saveRecord() {
    let result;
    try {
      result = await api("POST", "/api/commands/save", { record: collectRecord(), original_id: editing.original_id });
    } catch (error) {
      if (error.status === 422 && error.body) {
        renderFindings($("cmd-findings"), error.body.errors.map((e) => t("ui.commands.error." + e) === "ui.commands.error." + e ? e : t("ui.commands.error." + e)),
          error.body.findings);
        return;
      }
      throw error;
    }
    if (result === null) return; // too many: cancelled
    $("command-dialog").close();
    await loadCommands();
    if (result.ready) commandsStatus(t("ui.commands.saved_not_ready", { command: editing.record.title || result.command_id, reason: readyText(result.ready) }), false);
    else commandsStatus(t("ui.commands.saved"), true);
  }

  async function testText() {
    const r = await api("POST", "/api/commands/test/text", { text: $("test-text").value });
    showMatch(r, null);
  }

  function showMatch(r, heard) {
    const line = $("test-result");
    const title = (cid) => ((commandsData.commands.find((c) => c.record.id === cid) || {}).record || {}).title || cid;
    const parts = [];
    if (heard !== null) parts.push(t("ui.commands.heard", { text: heard.heard || "—", confidence: Math.round((heard.confidence || 0) * 100) }));
    parts.push(r.command_id ? t("ui.commands.matched", { command: title(r.command_id) }) : t("ui.commands.no_match"));
    if (r.nearest_command) parts.push(t("ui.commands.nearest", { command: title(r.nearest_command), phrase: r.nearest_phrase, similarity: Math.round(r.nearest_similarity * 100) }));
    line.className = "status-line " + (r.command_id ? "good" : "bad");
    line.textContent = parts.join(" ");
  }

  async function testVoice() {
    const button = $("test-voice");
    const line = $("test-result");
    button.disabled = true;
    line.className = "status-line active";
    line.textContent = t("ui.commands.say_now");
    try {
      const r = await api("POST", "/api/commands/test/voice");
      if (r.reason && !r.heard) {
        line.className = "status-line bad";
        line.textContent = t("ui.wake.refused." + r.reason);
      } else {
        showMatch(r, r);
      }
    } finally {
      button.disabled = false;
    }
  }

  // --- Translate wizard (CMD-6) --------------------------------------------------------------------

  let drafts = [];

  async function openTranslate() {
    if (!languagesData) languagesData = await api("GET", "/api/languages");
    const l = languagesData;
    fillSelect($("tr-from"), l.options.data.map((o) => [o.code, o.name]), l.options.data.find((o) => o.code !== l.command)?.code || l.command);
    fillSelect($("tr-to"), l.options.output.map((o) => [o.code, o.name]), l.command);
    $("tr-reverse").checked = false;
    $("tr-explain").checked = false;
    $("tr-drafts").replaceChildren();
    $("tr-status").textContent = "";
    $("tr-save").disabled = true;
    drafts = [];
    $("translate-dialog").showModal();
  }

  async function prepareTranslate() {
    const r = await api("POST", "/api/commands/translate/drafts", { from: $("tr-from").value, to: $("tr-to").value,
      reverse: $("tr-reverse").checked, explain: $("tr-explain").checked });
    drafts = r.drafts;
    const language = commandsData.language;
    $("tr-drafts").replaceChildren(...drafts.map((dr, i) => {
      const area = el("textarea", { rows: 2, class: "response-text", "aria-label": t("ui.commands.phrases") });
      area.value = ((dr.record.phrases || {})[language] || []).join("\n");
      const findings = el("ul", { class: "findings" });
      renderFindings(findings, dr.errors, dr.findings);
      const recheck = async () => {
        dr.record.phrases = { [language]: area.value.split("\n").map((p) => p.trim()).filter(Boolean) };
        const check = await api("POST", "/api/commands/check", { record: dr.record });
        renderFindings(findings, check.errors, check.findings);
      };
      area.addEventListener("change", () => recheck().catch(Tk.showError));
      const status = el("p", { class: "status-line" });
      const suggest = area.value ? null : el("button", { type: "button", class: "secondary small", text: t("ui.suggest.phrases"),
        onclick: async (e) => {  // LNG-11: no template fits this command language
          e.target.disabled = true;
          status.className = "status-line active";
          status.textContent = t("ui.suggest.waiting");
          try {
            const r = await api("POST", "/api/commands/suggest", { record: dr.record });
            const usable = r.suggestions.filter((x) => !x.refused).map((x) => x.phrase);
            status.className = "status-line " + (r.error || !usable.length ? "bad" : "");
            status.textContent = r.error ? t("ui.suggest.error." + r.error)
              : usable.length ? t("ui.translate.suggested") : t("ui.translate.none_usable");
            if (usable.length) { area.value = usable.join("\n"); await recheck(); }
          } catch (error) {
            status.textContent = "";
            Tk.showError(error);
          } finally {
            e.target.disabled = false;
          }
        } });
      const ready = dr.ready && dr.ready !== "no_phrases" ? el("p", { class: "warning-text", text: readyText(dr.ready) }) : null;
      return el("div", { class: "draft" }, el("strong", { text: dr.record.title }),
        el("p", { class: "hint", text: area.value ? t("ui.translate.from_template") : t("ui.translate.manual") }), area,
        suggest ? el("div", { class: "controls" }, suggest) : null, status, findings, ready);
    }));
    $("tr-save").disabled = drafts.length === 0;
  }

  async function saveTranslate() {
    const status = $("tr-status");
    const existing = new Set(commandsData.commands.map((c) => c.record.id));
    const notReady = [];
    for (const dr of drafts) {
      try {
        const saved = await api("POST", "/api/commands/save", { record: dr.record, original_id: existing.has(dr.record.id) ? dr.record.id : null });
        if (saved && saved.ready) notReady.push(t("ui.commands.saved_not_ready", { command: dr.record.title, reason: readyText(saved.ready) }));
      } catch (error) {
        status.className = "status-line bad";
        status.textContent = t("ui.translate.refused", { command: dr.record.title });
        return;
      }
    }
    $("translate-dialog").close();
    await loadCommands();
    if (notReady.length) commandsStatus(notReady.join(" "), false);
    else commandsStatus(t("ui.translate.saved"), true);
  }

  // --- LLM (LLM-1 ... LLM-6, LLM-12) ---------------------------------------------------------------

  function sizeText(bytes) {
    if (!bytes) return null;
    return (bytes / 1024 ** 3).toFixed(1) + " GB";
  }

  function renderLlm(l) {
    const state = l.available ? l.status.state : "not_running";
    const shown = state === "not_running" && l.available && !l.installed ? "not_found" : state;
    $("llm-dot").className = "dot " + (shown === "available" ? "state-idle" : "state-error");
    $("llm-state").textContent = t("ui.llm.state." + shown);
    $("llm-state-hint").textContent = shown === "available"
      ? (l.status.model_loaded ? t("ui.llm.loaded", { model: l.status.model_loaded }) : t("ui.llm.none_loaded"))
      : t("ui.llm.state_hint." + shown);
    const address = $("llm-address");
    if (document.activeElement !== address) address.value = l.address;
    $("llm-remote").hidden = l.local !== false;
    const select = $("llm-model");
    const options = [el("option", { value: "", text: t("ui.llm.no_model") })];
    for (const m of l.models || []) options.push(el("option", { value: m.id, text: m.title || m.id }));
    if (l.model && !(l.models || []).some((m) => m.id === l.model)) options.push(el("option", { value: l.model, text: l.model }));
    select.replaceChildren(...options);
    select.value = l.model;
    const chosen = (l.models || []).find((m) => m.id === l.model);
    $("llm-model-info").textContent = chosen
      ? [chosen.params, chosen.quantization, sizeText(chosen.size_bytes), t("ui.llm.max_context", { tokens: chosen.context }),
         chosen.loaded ? t("ui.llm.is_loaded") : null, chosen.reasoning ? t("ui.llm.reasoning") : null].filter(Boolean).join(" · ")
      : "";
    $("llm-reasoning").hidden = !l.reasoning_warning;
    const context = $("llm-context");
    if (document.activeElement !== context) context.value = l.context_length;
    $("llm-hint").checked = l.recognition_hint;
    $("llm-test").disabled = !l.available;
  }

  async function loadLlm() {
    renderLlm(await api("GET", "/api/llm"));
    const prompt = await api("GET", "/api/llm/prompt");
    $("llm-prompt").querySelector("pre").textContent = prompt.text;
  }

  async function testLlm() {
    const status = $("llm-test-status");
    const answer = $("llm-test-answer");
    $("llm-test").disabled = true;
    status.className = "status-line active";
    status.textContent = t("ui.llm.testing");
    answer.hidden = true;
    try {
      const r = await api("POST", "/api/llm/test");
      if (r.error) {
        status.className = "status-line bad";
        status.textContent = t("ui.llm.test_failed", { error: t("response.code." + r.error) }) + (r.hint ? " " + t(r.hint) : "");
      } else {
        status.className = "status-line good";
        status.textContent = t("ui.llm.test_ok", { first: r.first_piece_s, total: r.total_s, speed: r.chars_per_s ?? "—" });
        answer.textContent = r.text;
        answer.hidden = false;
      }
    } finally {
      $("llm-test").disabled = false;
    }
  }

  // --- Responses and cues (RSP-3 ... RSP-6) --------------------------------------------------------

  let responses = null;
  const responseSuggestions = {};  // language -> code -> text the LLM proposed (LNG-11), until saved

  function textOf(value) {
    return Array.isArray(value) ? value.join("\n") : value || "";
  }

  function renderResponses() {
    const r = responses;
    $("response-mode").value = r.mode;
    $("speak-reason").checked = r.speak_reason;
    const select = $("response-language");
    const current = select.value || r.languages[0];
    select.replaceChildren(...r.languages.map((code) => el("option", { value: code, text: t("language.name." + code) })));
    select.value = r.languages.includes(current) ? current : r.languages[0];
    const language = select.value;
    const suggested = responseSuggestions[language] || {};
    $("response-suggest-row").hidden = !(r.entries[language] || []).some((e) => e.text === null);
    const rows = (r.entries[language] || []).map((e) => {
      const area = el("textarea", { rows: Array.isArray(e.text) ? Math.min(4, e.text.length) : 1, class: "response-text",
        placeholder: t("ui.responses.no_text"), "aria-label": t("response.code." + e.code) });
      area.value = textOf(e.text);
      const proposal = e.text === null ? suggested[e.code] : undefined;
      if (proposal) area.value = proposal;
      const mode = el("select", { class: "response-mode", "aria-label": t("ui.responses.mode") },
        el("option", { value: "", text: t("ui.responses.mode.default") }),
        ...["words", "cue", "both"].map((m) => el("option", { value: m, text: t("ui.responses.mode." + m) })));
      mode.value = e.mode || "";
      const save = () => {
        const lines = area.value.split("\n").map((v) => v.trim()).filter(Boolean);
        const text = lines.length === 0 ? null : lines.length === 1 ? lines[0] : lines;
        api("PUT", "/api/responses/" + language + "/" + e.code, { text, mode: mode.value || null })
          .then((result) => { responses = result; renderResponses(); }).catch(Tk.showError);
      };
      area.addEventListener("change", save);
      mode.addEventListener("change", save);
      return el("div", { class: "response-row" + (e.edited ? " edited" : "") },
        el("div", { class: "response-head" },
          el("strong", { text: t("response.code." + e.code) }),
          el("span", { class: "response-code", text: e.code }),
          e.edited ? el("span", { class: "badge status-warning", text: t("ui.responses.edited") }) : null,
          proposal ? el("span", { class: "badge status-warning", text: t("ui.suggest.suggested") }) : null,
          el("span", { class: "row-tools" },
            mode,
            proposal ? el("button", { type: "button", class: "small", text: t("ui.suggest.save"), onclick: save }) : null,
            el("button", { type: "button", class: "small", text: t("ui.responses.listen"),
              onclick: () => api("POST", "/api/responses/" + language + "/" + e.code + "/preview").catch(Tk.showError) }),
            e.edited ? el("button", { type: "button", class: "small", text: t("ui.responses.restore"),
              onclick: () => api("POST", "/api/responses/" + language + "/" + e.code + "/restore")
                .then((result) => { responses = result; renderResponses(); }).catch(Tk.showError) }) : null)),
        area);
    });
    $("response-rows").replaceChildren(...rows);
  }

  function renderCues(c) {
    $("cue-volume").value = Math.round(c.volume * 100);
    $("cue-volume-value").textContent = Math.round(c.volume * 100) + " %";
    const sounds = c.sounds.shipped.map((s) => ({ value: s, text: t("ui.cues.sound." + s) }))
      .concat(c.sounds.user.map((s) => ({ value: s, text: s })));
    $("cue-rows").replaceChildren(...c.cues.map((cue) => {
      const select = el("select", { "aria-label": t("ui.cues.cue." + cue.name) },
        ...sounds.map((s) => el("option", { value: s.value, text: s.text })));
      select.value = cue.sound;
      select.addEventListener("change", () =>
        api("PUT", "/api/cues/" + cue.name, { sound: select.value }).then(renderCues).catch(Tk.showError));
      const toggle = cue.enabled === null ? el("span", { class: "hint", text: t("ui.cues.always") })
        : el("input", { type: "checkbox", "aria-label": t("ui.cues.enabled") });
      if (cue.enabled !== null) {
        toggle.checked = cue.enabled;
        toggle.addEventListener("change", () =>
          api("PUT", "/api/cues/" + cue.name, { enabled: toggle.checked }).then(renderCues).catch(Tk.showError));
      }
      return el("div", { class: "row cue-row" },
        el("label", { class: "check" }, toggle, el("span", { text: t("ui.cues.cue." + cue.name) })),
        el("span", { class: "row-tools" }, select,
          el("button", { type: "button", class: "small", text: t("ui.responses.listen"),
            onclick: () => api("POST", "/api/cues/" + cue.name + "/preview").catch(Tk.showError) })));
    }));
  }

  async function suggestResponses() {  // LNG-11
    const button = $("response-suggest");
    const status = $("response-suggest-status");
    const language = $("response-language").value;
    button.disabled = true;
    status.className = "status-line active";
    status.textContent = t("ui.suggest.waiting");
    try {
      const r = await api("POST", "/api/responses/suggest", { language });
      responseSuggestions[language] = Object.assign({}, responseSuggestions[language] || {}, r.suggestions);
      status.className = "status-line " + (r.error ? "bad" : "");
      status.textContent = r.error ? t("ui.suggest.error." + r.error) : t("ui.suggest.responses_hint");
      renderResponses();
    } catch (error) {
      status.textContent = "";
      Tk.showError(error);
    } finally {
      button.disabled = false;
    }
  }

  async function loadResponses() {
    responses = await api("GET", "/api/responses");
    renderResponses();
    renderCues(await api("GET", "/api/cues"));
  }

  async function uploadSound(file) {
    const status = $("cue-upload-status");
    if (!file) return;
    if (file.size > 1000000) {
      status.className = "status-line bad";
      status.textContent = t("ui.cues.upload_too_large");
      return;
    }
    const buffer = new Uint8Array(await file.arrayBuffer());
    let binary = "";
    for (let i = 0; i < buffer.length; i += 0x8000) binary += String.fromCharCode(...buffer.subarray(i, i + 0x8000));
    try {
      const r = await api("POST", "/api/cues/sounds", { name: file.name, data: btoa(binary) });
      status.className = "status-line good";
      status.textContent = t("ui.cues.uploaded", { name: r.saved });
      renderCues(await api("GET", "/api/cues"));
    } catch (error) {
      status.className = "status-line bad";
      status.textContent = t("ui.cues.upload_failed");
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

  // --- setup wizard (FRS-1 ... FRS-11): the settings sections in a fixed order ----------------------

  const wizardMode = location.pathname === "/wizard";
  const STEP_SECTION = { interface: "general", system: "system", audio: "audio", languages: "languages", components: "components",
    llm: "llm", wake: "wake", commands: "commands", check: "spoken-check", finish: "finish" };
  let wizard = null;
  let step = null;

  function renderWizard() {
    const list = $("wizard-steps");
    const index = wizard.steps.indexOf(step);
    const firstOpen = wizard.steps.find((s) => !wizard.completed.includes(s));
    list.replaceChildren(...wizard.steps.map((s, i) => {
      const done = wizard.completed.includes(s);
      const reachable = done || s === firstOpen || i <= index;
      const item = el("li", { class: [done ? "done" : "", s === step ? "current" : "", reachable && !done ? "reachable" : ""].join(" "),
        text: t("ui.wizard.step." + s) });
      if (reachable && s !== step) item.addEventListener("click", () => goStep(s));
      return item;
    }));
    $("wizard-back").disabled = index <= 0;
    $("wizard-skip").hidden = !wizard.skippable.includes(step);
    $("wizard-next").textContent = t(step === "finish" ? "ui.wizard.finish" : "ui.wizard.next");
    const reason = wizard.blocked[step];
    $("wizard-blocked").textContent = reason ? t("ui.wizard.blocked." + reason) : "";
    $("wizard-next").disabled = !!reason;
    const heading = $(STEP_SECTION[step]).querySelector("h2 [data-i18n]");
    if (heading) heading.textContent = t("ui.wizard.step." + step); // the step's own name in wizard mode
  }

  async function goStep(s) {
    step = s;
    renderWizard();
    show(STEP_SECTION[s]);
    window.scrollTo(0, 0);
  }

  async function nextStep(skip) {
    if (step === "finish") {
      await api("POST", "/api/wizard/finish");
      location.href = "/";
      return;
    }
    try {
      wizard = await api("PUT", "/api/wizard/step", { step, completed: true });
    } catch (error) {
      if (error.status === 409 && !skip) {
        wizard.blocked[step] = (error.body && error.body.reason) || "blocked";
        renderWizard();
        return;
      }
      throw error;
    }
    const index = wizard.steps.indexOf(step);
    await goStep(wizard.steps[Math.min(index + 1, wizard.steps.length - 1)]);
  }

  async function refreshWizard() {
    wizard = await api("GET", "/api/wizard");
    renderWizard();
  }

  async function startWizard() {
    document.body.classList.add("wizard");
    document.body.dataset.titleKey = "ui.wizard.title";
    Tk.applyStrings(document);
    $("wizard-nav").hidden = false;
    $("wizard-bar").hidden = false;
    wizard = await api("GET", "/api/wizard");
    await goStep(wizard.steps.find((s) => !wizard.completed.includes(s)) || wizard.steps[0]);
  }

  // --- spoken check (FRS-9): wake phrase -> command -> data -> answer -> speech ------------------------

  const STAGES = ["wake", "command", "data", "answer", "speech"];
  const checks = { echo: null, llm: null };
  let checkTarget = "echo";
  let checkCommands = null;

  function stageList(card, states) {
    card.querySelector(".stages").replaceChildren(...STAGES.map((s) =>
      el("li", { class: states[s] || "", text: t("ui.check.stage." + s) })));
  }

  function resetCheck(kind) {
    checks[kind] = { request_id: null, states: {}, passed: checks[kind] ? checks[kind].passed : false };
    const card = $("check-" + kind);
    stageList(card, {});
    card.querySelector(".status-line").textContent = "";
  }

  function checkStatus(kind, cls, text) {
    const line = $("check-" + kind).querySelector(".status-line");
    line.className = "status-line " + cls;
    line.textContent = text;
  }

  function failStage(kind, stage, text) {
    const c = checks[kind];
    c.states[stage] = "failed";
    stageList($("check-" + kind), c.states);
    checkStatus(kind, "bad", t("ui.check.failed_at", { stage: t("ui.check.stage." + stage) }) + " " + text);
  }

  async function loadCheck() {
    const [wake, cmds, state] = await Promise.all([api("GET", "/api/wake"), api("GET", "/api/commands"), api("GET", "/api/state")]);
    checkCommands = cmds;
    $("check-not-listening").hidden = state.configured;
    const phrase = (id) => {
      const c = cmds.commands.find((x) => x.record.id === id);
      return c ? (((c.record.phrases || {})[cmds.language] || [])[0] || id) : id;
    };
    const examples = (wizard && wizard.examples) || (await api("GET", "/api/wizard")).examples;
    $("check-echo").querySelector(".say").textContent = t("ui.check.say", { wake: wake.phrase, command: phrase("echo"), data: examples.echo });
    $("check-llm").querySelector(".say").textContent = t("ui.check.say", { wake: wake.phrase, command: phrase("question"), data: examples.question });
    for (const kind of ["echo", "llm"]) if (!checks[kind]) resetCheck(kind);
    stageList($("check-echo"), checks.echo.states);
    stageList($("check-llm"), checks.llm.states);
    checkTarget = checks.echo.passed ? "llm" : "echo";
  }

  function commandName(id) {
    const c = checkCommands && checkCommands.commands.find((x) => x.record.id === id);
    return (c && c.record.title) || id;
  }

  function commandType(id) {
    const c = checkCommands && checkCommands.commands.find((x) => x.record.id === id);
    return c ? (c.record.action || {}).type || "" : "";
  }

  function onCheckState(m) {
    if (current !== "spoken-check" || m.state !== "command_window") return;
    resetCheck(checkTarget);
    const c = checks[checkTarget];
    c.states.wake = "ok";
    c.states.command = "active";
    stageList($("check-" + checkTarget), c.states);
    checkStatus(checkTarget, "active", t("ui.check.listening"));
  }

  function onCheckRequest(m) {
    if (current !== "spoken-check") return;
    const kind = checkTarget;
    const c = checks[kind];
    if (m.kind === "received") {
      if (!c.states.wake) return; // not an attempt that started here
      c.request_id = m.request_id;
      if (m.aborted) return failStage(kind, "command", t("ui.check.aborted"));
      if (!m.command_id) return failStage(kind, "command", t("ui.check.not_recognised"));
      const wanted = kind === "echo" ? m.command_id === "echo" : commandType(m.command_id).startsWith("llm.");
      if (!wanted) return failStage(kind, "command", t("ui.check.other_command", { command: commandName(m.command_id) }));
      c.states.command = "ok";
      if (!m.data) return failStage(kind, "data", m.data_error ? t("response.code.recognition_failed") : t("response.code.no_data"));
      c.states.data = "ok";
      c.states.answer = "active";
      stageList($("check-" + kind), c.states);
      return;
    }
    if (m.request_id !== c.request_id) return;
    if (m.kind === "error") return failStage(kind, "answer", t("response.code." + m.code));
    if (m.kind === "done") { c.states.answer = "ok"; c.states.speech = "active"; }
    if (m.kind === "spoken" && c.states.answer === "ok") {
      c.states.speech = "ok";
      c.passed = true;
      $("check-" + kind).classList.add("passed");
      checkStatus(kind, "good", t("ui.check.passed"));
      if (kind === "echo") { checkTarget = "llm"; }
    }
    stageList($("check-" + kind), c.states);
  }

  // --- finish (FRS-10) ---------------------------------------------------------------------------------

  async function loadFinish() {
    const [hotkeys, history, autostart] = await Promise.all([api("GET", "/api/hotkeys"), api("GET", "/api/history/settings"),
      api("GET", "/api/autostart")]);
    const keys = hotkeys.actions.map((a) => t("ui.hotkeys.action." + a.action) + ": " + a.combination).join("; ");
    const hints = ["tray", "main", "hotkeys", "cues", "own_voice", "other_apps", "loud", "not_heard"];
    $("finish-hints").replaceChildren(...hints.map((h) => el("li", { class: "row", text: t("ui.finish.hint." + h, { keys }) })));
    $("finish-history-disk").checked = history.save_to_disk;
    $("finish-autostart-label").hidden = !autostart.available;
    $("finish-autostart").checked = !!autostart.enabled;
    $("finish-autostart-state").textContent = !autostart.available ? t("ui.autostart.unavailable")
      : autostart.enabled ? t("ui.autostart.on") : autostart.reason ? t("ui.autostart.reason." + autostart.reason) : "";
  }

  // --- sections ------------------------------------------------------------------------------------

  const loaders = { general: loadGeneral, audio: loadAudio, wake: loadWake, languages: loadLanguages, components: loadComponents, commands: loadCommands, llm: loadLlm, responses: loadResponses, hotkeys: loadHotkeys,
    history: loadHistorySettings, log: loadLog, system: loadSystem, about: loadAbout, "spoken-check": loadCheck, finish: loadFinish };

  function show(section) {
    if (!loaders[section]) section = "general";
    current = section;
    for (const name of Object.keys(loaders)) $(name).hidden = name !== section;
    document.querySelectorAll("#side-nav a").forEach((a) => a.classList.toggle("active", a.dataset.section === section));
    if (live) live.want("level", { type: "level", on: section === "audio" && !document.hidden });
    loaders[section]().catch(Tk.showError);
    if (wizardMode && section === "components" && languagesData) {
      for (const c of languagesData.missing) selected.add(c.id); // the profile's missing components, ready to review
    }
  }

  Tk.start(async () => {
    $("ui-language").addEventListener("change", (e) => setLanguage(e.target.value).catch(Tk.showError));
    $("autostart-check").addEventListener("change", (e) =>
      api("PUT", "/api/autostart", { enabled: e.target.checked }).then(loadAutostart).catch(Tk.showError));
    $("autostart-windows").addEventListener("click", () => api("POST", "/api/autostart/windows_settings").catch(Tk.showError));
    $("input-device").addEventListener("change", (e) => saveAudio({ input_device: e.target.value }).catch(Tk.showError));
    $("output-device").addEventListener("change", (e) => saveAudio({ output_device: e.target.value }).catch(Tk.showError));
    $("output-test").addEventListener("click", () => api("POST", "/api/audio/preview").catch(Tk.showError));
    $("mic-check").addEventListener("click", micCheck);
    $("audio-resume").addEventListener("click", () =>
      api("POST", "/api/listening", { paused: false }).then(loadAudio).catch(Tk.showError));
    $("echo-enabled").addEventListener("change", (e) =>
      saveAudio({ echo_canceller: e.target.checked ? "speex" : "none" }).catch(Tk.showError));
    $("echo-device").addEventListener("change", (e) =>
      saveAudio({ echo_device: { name: e.target.dataset.device, choice: e.target.value } }).catch(Tk.showError));
    $("other-mode").addEventListener("change", (e) => saveAudio({ other_apps: { mode: e.target.value } }).catch(Tk.showError));
    $("duck-level").addEventListener("input", (e) => ($("duck-value").textContent = e.target.value + " %"));
    $("duck-level").addEventListener("change", (e) =>
      saveAudio({ other_apps: { duck_level: parseInt(e.target.value, 10) / 100 } }).catch(Tk.showError));
    $("wake-phrase-save").addEventListener("click", () =>
      api("PUT", "/api/wake", { phrase: $("wake-phrase").value }).then(loadWake).catch(Tk.showError));
    $("record").addEventListener("click", () => record());
    $("delete-samples").addEventListener("click", () => api("POST", "/api/wake/samples/delete_all").then(loadWake).catch(Tk.showError));
    $("check").addEventListener("click", () => check());
    $("lang-command").addEventListener("change", (e) => saveLanguages({ command: e.target.value }).catch(Tk.showError));
    $("lang-data-add-button").addEventListener("click", () =>
      saveLanguages({ data: languagesData.data.concat($("lang-data-add").value) }).catch(Tk.showError));
    $("lang-output-add-button").addEventListener("click", () =>
      saveLanguages({ output: languagesData.output.concat($("lang-output-add").value) }).catch(Tk.showError));
    $("lang-download").addEventListener("click", () => reviewDownload(languagesData.missing.map((c) => c.id)).catch(Tk.showError));
    $("component-kind").addEventListener("change", () => renderComponents());
    $("component-mine").addEventListener("change", () => renderComponents());
    $("components-review").addEventListener("click", () => reviewDownload([...selected]).catch(Tk.showError));
    $("models-dir-save").addEventListener("click", async () => {
      try {
        await api("PUT", "/api/components/models_dir", { path: $("models-dir").value });
        $("models-dir-info").textContent = t("ui.components.models_dir_restart");
      } catch (error) {
        $("models-dir-info").textContent = t(error.code === "not_latin" ? "ui.components.not_latin" : "ui.components.bad_folder");
      }
    });
    $("plan-cancel").addEventListener("click", () => $("plan-dialog").close());
    $("command-new").addEventListener("click", () => openEditor(null));
    $("cmd-type").addEventListener("change", (e) => {
      if (!editing.original_id && e.target.value === "script.run") $("cmd-data-mode").value = "optional";  // a script may need no data
      showFor(e.target.value);
    });
    $("cmd-run").addEventListener("change", () => showFor($("cmd-type").value));
    $("script-new").addEventListener("click", () => openScript(null));
    $("sc-cancel").addEventListener("click", () => $("script-dialog").close());
    $("sc-save").addEventListener("click", () => saveScript().catch(Tk.showError));
    $("cmd-cancel").addEventListener("click", () => $("command-dialog").close());
    $("cmd-check").addEventListener("click", () => checkRecord().catch(Tk.showError));
    $("cmd-suggest").addEventListener("click", suggestPhrases);
    $("response-suggest").addEventListener("click", suggestResponses);
    $("cmd-save").addEventListener("click", () => saveRecord().catch(Tk.showError));
    $("commands-restore").addEventListener("click", () => api("POST", "/api/commands/restore").then(loadCommands).catch(Tk.showError));
    $("test-text-go").addEventListener("click", () => testText().catch(Tk.showError));
    $("test-text").addEventListener("keydown", (e) => { if (e.key === "Enter") testText().catch(Tk.showError); });
    $("test-voice").addEventListener("click", () => testVoice().catch(Tk.showError));
    $("translate-open").addEventListener("click", () => openTranslate().catch(Tk.showError));
    $("tr-prepare").addEventListener("click", () => prepareTranslate().catch(Tk.showError));
    $("tr-cancel").addEventListener("click", () => $("translate-dialog").close());
    $("tr-save").addEventListener("click", () => saveTranslate().catch(Tk.showError));
    $("plan-download").addEventListener("click", () => startDownload().catch(Tk.showError));
    $("llm-refresh").addEventListener("click", () => loadLlm().catch(Tk.showError));
    $("llm-address-save").addEventListener("click", () =>
      api("PUT", "/api/llm/address", { address: $("llm-address").value }).then((r) => r && renderLlm(r)).catch(Tk.showError));
    $("llm-model").addEventListener("change", (e) => api("PUT", "/api/llm", { model: e.target.value }).then(renderLlm).catch(Tk.showError));
    $("llm-context-save").addEventListener("click", () =>
      api("PUT", "/api/llm", { context_length: parseInt($("llm-context").value, 10) }).then(renderLlm).catch(Tk.showError));
    $("llm-hint").addEventListener("change", (e) =>
      api("PUT", "/api/llm", { recognition_hint: e.target.checked }).then(renderLlm).catch(Tk.showError));
    $("llm-test").addEventListener("click", () => testLlm().catch(Tk.showError));
    $("response-mode").addEventListener("change", (e) =>
      api("PUT", "/api/responses/settings", { mode: e.target.value }).then((r) => { responses = r; renderResponses(); }).catch(Tk.showError));
    $("speak-reason").addEventListener("change", (e) =>
      api("PUT", "/api/responses/settings", { speak_reason: e.target.checked }).then((r) => { responses = r; renderResponses(); }).catch(Tk.showError));
    $("response-language").addEventListener("change", () => renderResponses());
    $("cue-volume").addEventListener("input", (e) => ($("cue-volume-value").textContent = e.target.value + " %"));
    $("cue-volume").addEventListener("change", (e) =>
      api("PUT", "/api/cues", { volume: parseInt(e.target.value, 10) / 100 }).then(renderCues).catch(Tk.showError));
    $("cue-upload").addEventListener("change", (e) => uploadSound(e.target.files[0]).catch(Tk.showError));
    $("hotkeys-restore").addEventListener("click", () => api("POST", "/api/hotkeys/restore").then(loadHotkeys).catch(Tk.showError));
    $("history-save").addEventListener("click", () => saveHistorySettings().catch(Tk.showError));
    $("log-refresh").addEventListener("click", () => loadLog().catch(Tk.showError));
    $("system-refresh").addEventListener("click", () => loadSystem().catch(Tk.showError));
    $("diagnostics").addEventListener("click", () => api("POST", "/api/diagnostics/export").then(download).catch(Tk.showError));

    if (!wizardMode) window.addEventListener("hashchange", () => show(location.hash.slice(1)));
    $("wizard-back").addEventListener("click", () => goStep(wizard.steps[Math.max(0, wizard.steps.indexOf(step) - 1)]).catch(Tk.showError));
    $("wizard-next").addEventListener("click", () => nextStep(false).catch(Tk.showError));
    $("wizard-skip").addEventListener("click", () => nextStep(true).catch(Tk.showError));
    $("finish-autostart").addEventListener("change", (e) =>
      api("PUT", "/api/autostart", { enabled: e.target.checked }).then(loadFinish).catch(Tk.showError));
    $("finish-history-disk").addEventListener("change", async (e) => {
      const h = await api("GET", "/api/history/settings");
      await api("PUT", "/api/history/settings", { enabled: h.enabled, save_to_disk: e.target.checked, max_entries: h.max_entries });
    });
    document.addEventListener("visibilitychange", () => {
      if (live) live.want("level", { type: "level", on: current === "audio" && !document.hidden });
      if (!document.hidden && (current === "general" || current === "audio")) loaders[current]().catch(Tk.showError);
    });
    live = Tk.connect({
      open: () => loaders[current]().catch(Tk.showError),
      level: (m) => renderLevel(m.db),
      devices: () => { if (current === "audio") loadAudio().catch(Tk.showError); },
      component: (m) => { onComponent(m); if (wizardMode) refreshWizard().catch(Tk.showError); },
      state: (m) => { onCheckState(m); if (current === "audio" && lastAudio && lastAudio.paused !== m.paused) loadAudio().catch(Tk.showError); },
      request: (m) => onCheckRequest(m),
      language: async () => {
        await Tk.loadStrings();
        await loaders[current]();
      },
    });
    if (wizardMode) await startWizard();
    else show(location.hash.slice(1));
  });
})();
