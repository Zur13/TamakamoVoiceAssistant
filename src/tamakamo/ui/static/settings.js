// SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Settings pages (FRS-14). General: interface language without restart (LNG-10, AC-18) and autostart
// as Windows reports it each time the page is shown (INS-9, D25, AC-17).
"use strict";

(() => {
  const { t, api, el } = Tk;
  const $ = (id) => document.getElementById(id);

  async function loadGeneral() {
    const general = await api("GET", "/api/general");
    const select = $("ui-language");
    select.replaceChildren(...general.languages.map((l) => el("option", { value: l.code, text: l.name })));
    select.value = general.language;
  }

  async function loadAutostart() {
    const state = await api("GET", "/api/autostart");
    const text = $("autostart-state");
    const toggle = $("autostart-toggle");
    const windows = $("autostart-windows");
    if (!state.available) {
      text.textContent = t("ui.autostart.unavailable");
      toggle.hidden = true;
      windows.hidden = true;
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
    await loadAutostart();
    const saved = $("language-saved");
    saved.hidden = false;
    setTimeout(() => (saved.hidden = true), 1500);
  }

  Tk.start(async () => {
    $("ui-language").addEventListener("change", (event) => setLanguage(event.target.value).catch(Tk.showError));
    $("autostart-toggle").addEventListener("click", (event) => {
      const enabled = !event.target.dataset.enabled;
      api("PUT", "/api/autostart", { enabled }).then(loadAutostart).catch(Tk.showError);
    });
    $("autostart-windows").addEventListener("click", () => api("POST", "/api/autostart/windows_settings").catch(Tk.showError));
    await loadGeneral();
    await loadAutostart();
    // Autostart may be changed outside the app at any time: read it again whenever the page is shown.
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) loadAutostart().catch(Tk.showError);
    });
    Tk.connect({
      open: () => loadAutostart().catch(Tk.showError),
      language: async () => {
        await Tk.loadStrings();
        await loadGeneral();
        await loadAutostart();
      },
    });
  });
})();
