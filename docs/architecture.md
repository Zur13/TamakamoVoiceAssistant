# Tamakamo Voice Assistant: architecture of version 1

This document describes how version 1 (v1) of Tamakamo Voice Assistant ("the app") meets `requirements.md`. It fixes modules, contracts, data formats, settings, states, failure rules and security rules. Requirement IDs (INS-1, CMD-23 …), assumptions (A1 …), acceptance scenarios (AC-1 …) and terms come from the requirements. Decisions are numbered D1 … (section 2). Exact signatures of events and ports are fixed in the stage-0 contracts document (`docs/contracts/`, package `tamakamo.contracts`, version 1), which becomes normative when approved; section 5 then follows it. Once approved, this document is the development baseline.

## 1. Overview and context

The app is an offline voice assistant for Windows 11, written in Python 3.12, published under GPL-3.0-or-later. It waits for the wake phrase "Hey Tamakamo" (stressed tama-KA-mo), recognises a command phrase from a closed list, recognises the data spoken after it, runs the command's action (usually a request to a local LLM in LM Studio) and speaks the answer with Piper voices. It subtracts its own sound from the microphone signal, so the wake phrase can interrupt a sounding answer (barge-in), and lowers or pauses other apps' sound from the wake phrase until the request ends.

The app is one user process; child processes run only user scripts and the GPU probe. It is not a Windows service, because services run in session 0 and cannot interact with the user.

| Party | Interaction |
|---|---|
| User | Voice, cues, the main screen and settings pages in the default browser, tray icon, hotkeys |
| Windows | Shared-mode WASAPI capture; output to the output device the user set: the Windows default output device, following its changes, or a chosen device (FRS-3); per-application audio sessions and media transport controls of other apps (RUN-13); notification area; autostart; credential store; microphone permission; system language; power and audio-device notifications |
| Other applications | Share the microphone; one holding it exclusively makes it "busy", which the app shows without sound. Their sound (music, calls, sounds played by scripts) is not subtracted; during a request it is ducked or paused (RUN-13); remote speech in a call may trigger the wake detector |
| LM Studio | Local HTTP: model list, loading, streaming chat with `store:false`. The only LLM provider in v1 |
| Component sources | HTTPS, only after the user confirms: Hugging Face, GitHub, the Vosk and Piper hosts, PyPI (cuBLAS) |
| Repository `github.com/Zur13/TamakamoVoiceAssistant` | Sources and installer releases. The app never checks for updates |
| Scripts | Child processes; data on standard input or in an environment variable; output read line by line |

## 2. Key decisions

Each decision keeps at most one reason. D3, D14, D20 and D23 count as closed for the developer's machine; the checks in section 13.2 confirm them there.

| ID | Decision | Choice | Why |
|---|---|---|---|
| D1 | Architecture style | Core plus modules plus providers (ports and adapters). A module depends only on `contracts` and `core`; the composition root `app` injects port implementations. Events carry facts, ports carry calls. An import check enforces the rules | ARC-1 … ARC-6; abstractions only where a second implementation exists or is planned |
| D2 | Process model | One process with threads; modules are Python packages; child processes only for scripts and the GPU probe; events and contract objects are serialisable | Separate processes only for foreign code and for a probe that can hang |
| D3 | Packaging | Per-user installer with an embedded Python 3.12 and pinned wheels (`uv.lock`); no single-file executable. cuBLAS is the downloadable component `gpu_runtime`, not part of the installer. The speexdsp DLL is built by the project (MSVC, static runtime), ships in the installer and is loaded by full path | The user needs no Python (INS-1); single-file freezers trigger antivirus false positives |
| D4 | Project licence | GPL-3.0-or-later for the whole repository | `piper-tts` (GPL-3.0) runs in the app process |
| D5 | User interface | Local HTTP server and dependency-free pages in the default browser: the optional main screen (home page `/`: status, devices and input level, controls, running tasks, history chat) and the settings pages; events over WebSocket; tray icon (a click opens the main screen) and hotkeys in `platform` (A4). The pages never play sound | Proven in the prototype; the tray library stays replaceable |
| D6 | Settings format | YAML with schema validation and atomic write; on error the last valid version applies and the error is shown with its line; unknown keys are errors, except unknown command fields | Hand-editable (CMD-2) |
| D7 | Localisation | Files per language: `locales\<lang>.json` (interface, English fallback), `builtin\<lang>.yaml`, `responses\<lang>.yaml` (no fallback to another language). Interface in en and ru; built-in and response sets for en, ru, de, it, es, fr | A language is added by files (LNG-12, NFR-8) |
| D8 | Component catalog | A JSON catalog shipped with the app, built by a release script from the official source catalogs plus manual corrections. The app's own downloader checks size and SHA-256 of every file; library downloaders are never called | Source catalogs lack SHA-256 or licences; library downloaders do not verify integrity |
| D9 | Component state | `installed.json` in the models folder | It moves with the folder (INS-4) |
| D10 | Microphone | Shared WASAPI only, category not "communications", 16 kHz; device by full endpoint name or `auto`; watchdog and reopen; another app's exclusive capture is "microphone busy", shown without sound | Exclusive capture by another app silently ends a shared stream; levels differ between modes, so the mode never changes silently |
| D11 | Echo cancellation | `EchoStage` in `input` gets a copy of all app sound through `PlaybackReference` and calls an `echo_canceller` provider (`speex` or `none`). All placement logic lives in `EchoStage`: playback-start mark plus a stored offset per device pair; optional device timestamps allow a better method later without a contract change. A canceller failure never stops listening | Without it the wake phrase is rarely heard through speakers; Windows echo cancellation needs the "communications" category, which RUN-9 forbids |
| D12 | Audio pipeline | Provider kind `audio_pipeline`: reads `PipelineAudio`, emits `Request` objects, takes engines by `uses`, declares wizard steps by `capabilities`. v1: `phrase_command_data` | ARC-14: audio analysis is replaceable without touching other modules |
| D13 | Command recogniser | Provider `vosk`, a small model per command language with a grammar; the model stays loaded and a command change rebuilds only the recogniser; decision by whole-phrase match; CMD-24 guard | A rebuild takes milliseconds, a model load about half a second; Vosk does not always return `[unk]` for foreign speech |
| D14 | Data recogniser | Provider `faster_whisper`: GPU large-v3-turbo `int8_float16` or CPU small `int8`; GPU probe in a child process with CPU fallback; ctranslate2 pinned to 4.9.2; language set explicitly, one pass | Without cuBLAS the first recognition fails and a retry in the same process hangs; library queries cannot detect this |
| D15 | Command phrases | Stored per command language: `phrases: {en: [...], ru: [...]}`; built-in defaults from `builtin\<lang>.yaml` | A command language change loses nothing (LNG-9) |
| D16 | Actions | One action type interface and one execution contract; every type, built-ins included, in the action type registry; `ActionCall` carries the type id; built-in types run in process, scripts through `ProcessRunner` | A failing script cannot crash the app; a new type source needs no dispatcher change |
| D17 | Stop and replacement | `RequestTracker` in `commands` tracks request stages; `request.cancel` ends everything except background tasks (of its sources, only exit ends them); no queue: an accepted command replaces the unfinished answer and mutes, not ends, a running foreground script | Cancellation by request id keeps the dispatcher unaware of action types |
| D18 | Output pause and barge-in | The wake detector also listens while the app speaks; the wake phrase pauses voice output at once while LLM, synthesis and scripts continue; the end of the intake decides between replacement, stop and resume from the interrupted sentence | A false detection alone never destroys an answer |
| D19 | History | Module `history`, port `HistoryStore`, JSON Lines file, exchange limit, on by default (A11); only LLM exchanges enter the context of LLM commands, except the exchange "explain more" explains, which may come from any command (HIS-4) | The log is technical and text-free; history has other readers and privacy rules |
| D20 | LLM | Module `llm`: a service (provider and model choice, one request at a time, cancellation, context budget, `PromptBuilder`, `TagParser`) over `LlmProvider`; other modules use the LLM only through `LlmService` (LLM-11); v1 provider (A2): LM Studio native REST `/api/v1/*` with `store:false`, history as text in the request field `input` | Only the native chat endpoint has the reasoning switch |
| D21 | Service prompt | `PromptBuilder` builds one versioned, read-only service prompt of at most 600 tokens for all commands (LLM-14); its voice-assistant environment part is in every request | Rules every request needs, kept in one place |
| D22 | Language tags | `TagParser` splits answers by paired tags `<code>…</code>` into (language, text) segments; text without a matching tag gets a voice by script defaults (LNG-13); tags never reach the screen or history; the format is private to `TagParser` and the service prompt | Paired tags lose the least text; the alphabet cannot tell English from Italian, but it can tell Latin from Cyrillic when a model misses tags |
| D23 | Speech synthesis | Provider `piper` on `piper-tts`; one voice per output language | The working path to Piper voices |
| D24 | Standard responses and cues | The bus carries a response code; `ResponseCatalog` in `core` gives the text; output speaks it with the primary output voice, as words, cue or both, with a cue fallback; cues are played by the app's player | Texts change without code or restart; the fallback does not depend on the synthesiser (RSP-4) |
| D25 | Autostart | State read from the registry each time the settings page opens; external changes are shown, never corrected | The user may change it outside the app (INS-9) |
| D26 | Extension packages (deferred) | Zip package with an `extension.yaml` manifest, one confirmed installation path, actions in a separate process through `ActionTypeSource` (Appendix A) | The process is the trust boundary |
| D27 | Extension index (deferred) | Static JSON index in a public GitHub repository, read only on a user action | No server or accounts; no network without a click (SEC-1) |
| D28 | Script run modes | `script.run` takes `run` (`foreground`, `background`), `if_running` (`refuse`, `restart`) and, for background runs only, `timeout_s` in `action.params`. A background run ends its action stream with `done` once the process has started; `RequestTracker` then keeps it as a task (the script runner keeps its process) with its own Stop, which `request.cancel` reaches only on exit. At most one process per registered script | Long work such as playing music must survive new commands and "stop" and still stay visible and stoppable |
| D29 | Data length limit | Command field `data.max_seconds`, else the pipeline setting `data_max_seconds` (default 30 s), counted from the command decision; at the limit the pipeline closes the recording like a normal end of data | Background speech such as a TV never ends in silence |
| D30 | Other apps' sound | `app` drives the `OtherAudio` port of `platform` from `input.state`, request events, `speech.state` and output device changes. Duck: Core Audio per-session volumes on the Windows default output device and, if the app plays to another device, on that device too, except the app's own process. Pause: explicit pause and play through the Windows media transport controls, plus ducking for the rest. Original volumes go to `ducking.json` before the first change | Windows lowers other sounds only for streams of the "communications" category, which RUN-9 rules out |
| D31 | Output device | `audio.output_device`: `auto` (the Windows default output device, followed) or a full WASAPI endpoint name. One player in `output` plays all app sound on it through `AudioHost`. While a chosen device is missing the player uses the Windows default and the main screen and the Audio page warn; it returns when the device is listed again. Every switch resets the echo canceller | One device for all app sound keeps one playback reference and one microphone/output pair for the echo canceller |

## 3. Architecture

### 3.1 Modules and links

Nine modules have their own responsibility (ARC-1): `input`, `commands`, `history`, `llm`, `output`, `components`, `ui`, `platform`, `core`. Two are auxiliary: `contracts` (event objects and port protocols, no logic) and `app` (the composition root). There is no extensions module in v1 (A8). The log (in `core`) is not the history (module `history`).

Allowed imports (section 3.3):

```mermaid
flowchart TD
    app["app (composition root)"]
    subgraph features["Feature modules"]
        input
        commands
        history
        llm
        output
        components
        ui
        platform
    end
    core["core: settings, event bus, log, provider registry, consents, localisation, responses"]
    contracts["contracts: events, ports, descriptors, versions"]
    app --> features
    app --> core
    features --> core
    features --> contracts
    core --> contracts
```

A feature module never imports another feature module; only `app` imports `ui`, and nothing imports `app`.

Runtime links, wired by `app`. Solid arrows are events, from publisher to subscriber. Dotted arrows are ports, from the module that uses the port to the module that provides it.

```mermaid
flowchart LR
    input -- "request.received" --> commands
    commands -- "result events" --> output
    output -- "speech.state" --> input
    input -- "input.state" --> output
    commands -. "LlmService" .-> llm
    commands -. "HistoryStore" .-> history
    input -. "PhraseBook" .-> commands
    commands -. "PhraseChecker" .-> input
    input -. "PlaybackReference" .-> output
    input -. "AudioHost" .-> platform
    output -. "AudioHost" .-> platform
    commands -. "ProcessRunner" .-> platform
    input -. "ProcessRunner" .-> platform
    input -. "ComponentStore" .-> components
    output -. "ComponentStore" .-> components
    commands -. "ComponentStore" .-> components
    ui -. "admin services" .-> commands
    app -. "OtherAudio" .-> platform
```

Input and output do not know each other. `commands` knows nothing about audio (ARC-8), `llm` nothing about commands, `history` nothing about other modules.

### 3.2 Modules

| Module | Contents | Events: publishes / listens | Ports: provides / takes |
|---|---|---|---|
| `contracts` | Event objects, port protocols, provider descriptor, `LlmRequest`, `LlmDelta`, `ActionCall`, contract versions; no logic | — | — |
| `core` | Settings (schemas, migration, atomic write); event bus; log with its privacy policy; provider registry; consent store; contract version check; localisation; response catalog | `settings.changed` / — | `Settings`, `EventBus`, `ProviderRegistry`, `ConsentStore`, `ResponseCatalog`, `ResponseAdmin`, `LocaleAdmin` / — |
| `input` | Input sources `voice` and `text`; audio pipelines (v1 `phrase_command_data`); `EchoStage` and provider `speex`; audio source `wasapi`; raw-microphone level, samples, checks and diagnostic recording; listening pause; GPU probe of the data recogniser | `request.received`, `input.state` / `speech.state`, `request.cancel`, `commands.changed`, `power.state`, `audio.devices_changed`, `settings.changed`, `component.state` | `PhraseChecker`, `InputAdmin` / `PhraseBook`, `ComponentStore`, `ProviderRegistry`, `PlaybackReference`, `AudioHost`, `ProcessRunner` |
| `commands` | Command registry (phrases per language, data mode and length limit, validation, readiness, built-in commands); dispatcher; action type registry; built-in actions; `RequestTracker` with background tasks and the sounding answer of any command; history recording; sentence segmenter (a line break also ends a sentence, RUN-14); script registry and script runner (run modes, `if_running`, one process per registered script) | `result.*`, `action.*`, `commands.changed`, `request.stage`, `request.replaced`, `output.resume`, `request.finished`, `request.cancel {by: voice}`, `task.state` / `request.received`, `input.state`, `request.cancel`, `request.stage`, `speech.start`, `speech.end`, `speech.done`, `settings.changed`, `component.state` | `PhraseBook`, `CommandsAdmin` (also lists and stops running tasks) / `ActionTypeSource`, `HistoryStore`, `LlmService`, `PhraseChecker`, `ProcessRunner`, `ComponentStore` |
| `history` | Exchange store and file | `history.changed` / — | `HistoryStore`, `HistoryAdmin` / `Settings` |
| `llm` | LLM service, provider `lmstudio`, `PromptBuilder`, `TagParser` | `llm.first_token` / `request.cancel`, `request.replaced` | `LlmService`, `LlmAdmin` / `CredentialStore`, `ConsentStore`, `Settings` |
| `output` | Result router; speech sink (sentence queue, `SpeechTextCleaner` (RUN-14), voice per segment, synthesiser, player, cues, output pause and resume, deferred script errors of muted scripts and background tasks, RUN-10 mask); screen sink; standard responses. One player for all app sound, on the output device (`audio.output_device`, D31) | `speech.state`, `speech.start`, `speech.end`, `speech.done`, `request.stage` / `result.*`, `input.state`, `request.cancel`, `request.replaced`, `output.resume`, `request.stage`, `request.finished`, `settings.changed`, `audio.devices_changed`, `power.state`, `component.state` | `OutputAdmin`, `PlaybackReference` / `ComponentStore`, `ResponseCatalog`, `Settings`, `AudioHost` |
| `components` | Catalog; component set; download with resume; checks; safe unpacking; `installed.json`; licence classes; manual installation | `component.progress`, `component.state` / — | `ComponentStore`, `ComponentsAdmin`, `Downloader` / `SystemProbe` |
| `ui` | HTTP server, WebSocket, main screen (status, devices and input level, controls, running tasks, history chat), setup wizard, settings pages, forms from descriptors, token and origin checks, two-step confirmations | `request.cancel {by: ui}` / `app.state`, `task.state`, `history.changed` and the other events it shows | — / all `*Admin` services, `ProviderRegistry`, `EventBus`, `Autostart`, `Hotkeys`, `SystemProbe`, `OtherAudio` (last error only) |
| `platform` | Tray icon (a click opens the main screen; native exit confirmation); global hotkeys; autostart; credential store; single instance; system check; process launcher (no shell, Job object, limits); `AudioHost`, the only owner of PortAudio initialisation; other apps' audio sessions and media controls (`OtherAudio`, `ducking.json`); power and device notifications | `platform.command`, `power.state`, `audio.devices_changed` / `app.state`, `settings.changed` | `CredentialStore`, `SystemProbe`, `ProcessRunner`, `Tray`, `Hotkeys`, `Autostart`, `AudioHost`, `OtherAudio` / — |
| `app` | Ordered start-up; providers from settings; port wiring; application state and restarts; other apps' sound during a request (section 6.14); exit confirmation while background tasks run; maps `platform.command` to stop, listening pause, main screen, settings and exit | `app.state`, `request.cancel` (`by: key`, `exit`) / `input.state`, `request.stage`, `request.finished`, `speech.state`, `task.state`, `platform.command`, `power.state`, `settings.changed`, `audio.devices_changed`, `component.state` | — / all module entry points (`OtherAudio` and `Tray` included) |

### 3.3 Dependency rules

1. A module imports only `contracts`, `core` and its own code. A need for another module is a port in `contracts`, implemented by the providing module and injected by `app`.
2. Only `app` knows all modules and providers.
3. Only `app` imports `ui`; nothing imports `app`.
4. Windows API calls happen only in `platform`, other apps' audio sessions and media controls included; processes start only through `ProcessRunner` (ARC-12). Listed exceptions, also listed in the boundary check: native libraries loaded by full path with `ctypes` inside the provider that uses them, namely the speexdsp wrapper (`speex` in `input`), the cuBLAS loader of `faster_whisper` (it must run in the recognising process, the probe child included, before `ctranslate2` is imported) and `sherpa_runtime`, which loads the `onnxruntime.dll` shipped with sherpa-onnx before that package is imported: Windows has an older copy in System32, and a process that binds it crashes.
5. An exception at a port boundary becomes an error event or an error result; it never crosses the boundary.
6. No module imports extension code; a future extension is data plus a separate process.

An automated import check (candidate `import-linter`) enforces these rules in the build and has a deliberately failing case (ARC-2). All modules are tested without microphone and network (NFR-9).

### 3.4 Providers by kind

Every replaceable part is a provider of a kind (ARC-3). It describes itself without being started (ARC-4, section 5.3); the wizard and settings pages build their forms from the description (ARC-5).

| Kind | Port | v1 |
|---|---|---|
| `llm` | `LlmProvider` | `lmstudio` (a second provider is ARC-7, not in v1) |
| `audio_pipeline` | `AudioPipeline` | `phrase_command_data` |
| `data_recognizer` | `DataRecognizer` | `faster_whisper` |
| `synthesizer` | `Synthesizer` | `piper` |
| `wake_detector` | `WakeDetector` | `dtw` (user samples), `sherpa_kws` |
| `command_recognizer` | `CommandRecognizer` | `vosk` |
| `vad` | `Vad` | `silero` |
| `audio_source` | `AudioSource` | `wasapi`; `file` (replays a recording, for tests) |
| `echo_canceller` | `EchoCanceller` | `speex`; `none` |
| `input_source` | `InputSource` | `voice`; `text` (ARC-9) |
| `output_sink` | `OutputSink` | `speech`, `screen` |

The input source `voice` is `audio_source` + `EchoStage` + the selected `audio_pipeline`. The pipeline takes the engines named in `uses` from the registry and always ends an intake with a `Request`; how it found the command stays hidden (ARC-14). The source `text` yields the same request without audio. A new provider of an existing kind needs no change elsewhere; test providers and a contract test suite per kind check this (ARC-6, ARC-15).

Three ports that are not provider kinds are kept as abstractions on purpose: `HistoryStore` (an in-memory store serves tests and `save_to_disk: false`), `PlaybackReference` and `ActionTypeSource` (one implementation in v1, kept for extensions).

### 3.5 Extension paths

New providers and pipelines are contributions to the repository with a contract test suite (ARC-13); external provider packages come after v1. Action types, command templates and language packs from third parties are future extensions (Appendix A, A9). User commands and registered scripts need no code changes and are not extensions. The v1 groundwork is listed in Appendix A.

## 4. Data on disk and settings

### 4.1 Locations

| What | Where (default) | Contents |
|---|---|---|
| Program | `%LOCALAPPDATA%\Programs\Tamakamo\` | App, embedded interpreter, packages, `catalog\catalog.json`, `locales\`, `builtin\`, `responses\`, `sounds\` (cues), speexdsp DLL, documentation |
| Settings | `%APPDATA%\Tamakamo\` | `settings.yaml`, `commands.yaml`, `scripts.yaml`, `responses.yaml`, `wizard.json`, `wake_samples\`, `sounds\` (user cue sounds), user language files |
| History | `%APPDATA%\Tamakamo\history\history.jsonl` | Section 4.5 |
| Models | `components.models_dir`, default `%LOCALAPPDATA%\Tamakamo\models\` | A folder per component, `installed.json`, partial downloads `*.part`, `*.part.json` |
| Echo delay | `%LOCALAPPDATA%\Tamakamo\echo.json` | Offset and silence pad per microphone/output pair; owned by `EchoStage` |
| Ducking state | `%LOCALAPPDATA%\Tamakamo\ducking.json` | Original volumes of the ducked sessions and the paused media sessions while a request lasts; owned by `OtherAudio` in `platform`; deleted after restore (section 6.14) |
| Logs | `%LOCALAPPDATA%\Tamakamo\logs\` | Events and timings without request text; audio only with diagnostic recording on (SEC-2) |

Folder names are Latin without spaces; the models path must contain only Latin characters (INS-5). Uninstall (INS-6): the first checkbox removes the models; the second settings, commands, scripts, user cue sounds (`sounds\`), `echo.json` and `ducking.json`; the third `wake_samples\`, `history\` and `logs\`.

### 4.2 Settings

`settings.yaml` (D6) carries a format version and is migrated on upgrade (INS-7):

```yaml
version: 1
ui: {language: en}                  # en or ru (LNG-10); before the wizard: Windows language if en or ru, else en
languages:
  command: en                       # one command language (LNG-1)
  data: [en, ru, it]                # first = primary data language
  output: [en, ru, it]              # first = primary output language; voices the standard responses
  script_voices: {}                 # LNG-13: default voice for unmarked words of LLM answers per script, e.g. {latin: en, cyrillic: ru}; used after the answer language, the command's own default and the latest tag of that script; empty: that step is skipped
audio:
  input_device: auto                # microphone (FRS-3): auto = Windows default, followed; or {name: "<full WASAPI endpoint name>", hostapi: "Windows WASAPI"}
  output_device: auto               # FRS-3, D31: auto = Windows default output device, followed; or {name: "<full WASAPI endpoint name>", hostapi: "Windows WASAPI"}
  echo_canceller: speex             # speex or none (RUN-11)
  echo_devices: {}                  # RUN-11: by output device name, on or off; absent: by the device's type
  other_apps: {mode: duck, duck_level: 0.2}   # RUN-13: none, duck or pause; duck_level: share of their volume other apps keep
cues:                               # RUN-3: non-verbal sounds, all on by default
  volume: 0.5                       # common cue volume, relative to the answer volume
  listening:      {enabled: true, sound: tick}     # sound: a shipped sound name or a WAV file in %APPDATA%\Tamakamo\sounds\
  intake_closed:  {enabled: true, sound: click}
  not_recognized: {enabled: true, sound: low}
  stopped:        {enabled: true, sound: drop}
  response:       {sound: chime}                   # shared response cue; cannot be switched off (it carries a response)
hotkeys:                            # configurable defaults, checked for conflicts at implementation (FRS-15)
  stop: Ctrl+Alt+S                  # CMD-16
  pause_listening: Ctrl+Alt+M       # RUN-2
wake:
  phrase: "Hey Tamakamo"            # labels the samples and feeds RUN-10; may be empty for a custom phrase
input:
  pipeline: phrase_command_data     # any audio_pipeline provider (ARC-14)
  pipeline_settings:                # schema from the pipeline descriptor
    data_max_seconds: 30            # CMD-25: data length limit from the command decision; a command's data.max_seconds overrides it
    command_guard:                  # CMD-24; advanced; tuned at stage 5
      unk_copies: 4                 # at least 4
      trap_words: []                # added to the shipped list
      confidence: {single_word: 0.95, other: 0.8}
  engines: {vad: silero, wake_detector: [dtw, sherpa_kws], command_recognizer: vosk, data_recognizer: faster_whisper}
  engine_settings:
    data_recognizer: {device: auto, model: auto, compute_type: auto}   # DL-8; device gpu|cpu
output:
  voices:                           # catalog component id per output language (LNG-6)
    en: piper-en_US-<voice>-medium
    ru: piper-ru_RU-denis-medium
    it: {id: piper-it_IT-paola-medium, speaker: 0}   # speaker for multi-speaker voices
components:
  models_dir: '%LOCALAPPDATA%\Tamakamo\models'      # INS-4, INS-5
llm:
  provider: lmstudio
  model: "<provider model id>"
  settings: {address: "http://127.0.0.1:1234", context_length: 8192, reasoning: false}   # schema from the provider descriptor
  prompt: {recognition_hint: true}  # LLM-14 (a)
history: {enabled: true, save_to_disk: true, max_entries: 1000}       # HIS-3, A11
responses: {mode: words, speak_reason: false}                        # words|cue|both (RSP-5); RSP-6
privacy:
  offline_only: true                # ARC-10
  log_text: false                   # SEC-3; does not affect history
  save_audio: false                 # SEC-2: raw microphone and playback reference
```

Not in the file: the autostart state (read from Windows, D25); the capture mode (always shared); the echo delay (`echo.json`); the original volumes during ducking (`ducking.json`); provider secrets (Windows Credential Manager, LLM-10); online consents (consent store); the service prompt (shipped); the GPU probe result (`installed.json`). After a valid file is applied, `core` publishes `settings.changed`; `ui.language`, `cues` and `hotkeys` apply without restart, `audio.input_device` and `audio.output_device` at once by reopening the stream concerned (section 6.11), `audio.other_apps` and `data_max_seconds` from the next intake. Pages and their resources: section 5.5.

### 4.3 Component catalog

`catalog\catalog.json` ships with the app and is not updated separately in v1 (DL-1). The release script builds it from Vosk `model-list.json`, Piper `voices.json`, the faster-whisper model list in the pinned library, sherpa-onnx `checksum.txt` files and `catalog/overrides.yaml` (DL-13). It converts language codes to BCP 47, pins Hugging Face URLs to a commit, computes SHA-256 for every file, sets `grammar.supported` from the presence of a grammar graph in Vosk archives, and derives licence classes (Vosk models page, each Piper `MODEL_CARD`; `unknown` where the source names none; borderline cases by hand). The same snapshots give the same file; entries without SHA-256 or licence class are rejected. "Outdated" is decided by revision and SHA-256, never by name (DL-6).

**Record fields.** `id`; `kind` (`vad`, `wake_embedding`, `wake_kws`, `command_recognizer`, `data_recognizer`, `voice`, `gpu_runtime`); `engine`; `languages` (BCP 47; exactly one for `command_recognizer` and `voice`); the app's own language keys (language profile, `phrases` keys, `builtin\`, `responses\` and `locales\` file names) use the primary subtag, so the `en-US` command model serves command language `en`; `files[]` (`name`, `url`, `size`, `sha256`, optional `mirrors`); `revision` (a commit; absent for Vosk); `license {class, spdx, source}`; optional `archive`, `extract`, `min_engine`, `max_engine` (outside the bounds the component is unavailable); flags `verified`, `recommended`, `obsolete`; `note`. Kind-specific: `grammar {supported, check}`; `voice {name, region, quality, sample_rate, speakers}` and `sample`; `modes[]` with video memory per mode; `installed_size`; `verified_on[]`.

**LLM models** (LLM-9). Besides `components`, the catalog carries `llm_models`: verified LM Studio models, each with the LM Studio model key, quantisation, context length, `vram_mib` and `verified`. They are not components and have no files; the app never downloads them itself, LM Studio does.

```json
{
  "catalog_version": 1,
  "components": [
    {"id": "vosk-small-ru-0.22", "kind": "command_recognizer", "engine": "vosk", "languages": ["ru"],
     "files": [{"name": "vosk-model-small-ru-0.22.zip",
                "url": "https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip",
                "size": 46236750, "sha256": "961d5ff98a17f4aa6de69864d0aa71fa5bac682301d2b5d17a3f24c5c99a46d4"}],
     "archive": "zip", "license": {"class": "attribution", "spdx": "Apache-2.0", "source": "Vosk models page"},
     "grammar": {"supported": true, "check": "live"}, "verified": true, "recommended": true},
    {"id": "faster-whisper-large-v3-turbo", "kind": "data_recognizer", "engine": "faster_whisper",
     "languages": ["ru", "it", "en", "…"], "revision": "<commit>", "files": ["…"],
     "license": {"class": "attribution", "spdx": "MIT", "source": "faster-whisper model list"},
     "modes": [{"device": "gpu", "compute_type": "int8_float16", "vram_mib": 1450, "default": true},
               {"device": "gpu", "compute_type": "float16", "vram_mib": 2474},
               {"device": "cpu", "compute_type": "int8"}]},
    {"id": "cublas-12.9.2.10", "kind": "gpu_runtime", "engine": "ctranslate2", "min_engine": "4.9.2", "max_engine": "4.9.2",
     "languages": [], "files": [{"name": "nvidia_cublas_cu12-12.9.2.10-<tag>.whl", "url": "<PyPI>", "size": "<…>", "sha256": "<…>"}],
     "archive": "zip", "extract": ["cublas64_12.dll", "cublasLt64_12.dll"], "installed_size": "<…>",
     "verified_on": [{"arch": "sm_120", "gpu": "RTX 5090 Laptop", "driver": "<version>"}],
     "license": {"class": "custom", "source": "NVIDIA licence in the wheel"}}
  ]
}
```

`vram_mib` includes the CUDA context and feeds the video memory estimate (DL-11) together with the LM Studio model estimate. `verified_on` lets the system check warn when the GPU architecture is not covered (FRS-2). Voices are chosen after hearing a sample (LNG-6); samples of recommended open voices ship with the app, others download only by their own button, which names the host. Only models with `grammar.supported: true` are offered as command languages (LNG-2). V1 catalog command languages (A5): English (US), Russian, German, Italian, Spanish, French. Each command model carries the catalog flag `verified`; a language without it shows "not verified" until its recognition has been measured. New languages come through the catalog without code changes (LNG-3).

Licence classes (DL-12):

| Code | Class | Behaviour |
|---|---|---|
| `open` | CC0, public domain | Offered |
| `attribution` | Apache-2.0, MIT, BSD, CC BY | Offered; notice and licence text kept |
| `share_alike` | CC BY-SA, GPL and similar | Offered |
| `non_commercial` | Non-commercial or research only | Marked, not offered by default, never in the installer |
| `custom` | Non-standard | Same. Exception: `gpu_runtime`, listed only in GPU mode, with a separate confirmation |
| `unknown` | Unknown | Same. Exception: the wake model `kws-zh-en`, offered in the wizard with its licence status and downloaded by the user from the upstream release after a separate confirmation; the project never ships or mirrors it |

A voice's `MODEL_CARD` is kept next to the voice and shown on the About page (REL-5).

**`installed.json`** (D9) holds per component the state, revision, SHA-256 per file and installation time, and the GPU probe result with the ctranslate2, cuBLAS and driver versions (DL-8). A failed probe stores `"ok": false` with `"reason"`: `exception`, `timeout` or `crash`.

```json
{"version": 1,
 "components": {"vosk-small-ru-0.22": {"state": "installed", "revision": null,
   "sha256": {"vosk-model-small-ru-0.22.zip": "961d5ff9…"}, "installed_at": "2026-12-07T10:00:00Z"}},
 "gpu_probe": {"ok": true, "gpu": "<model>", "arch": "sm_120", "ctranslate2": "4.9.2", "cublas": "12.9.2.10",
   "driver": "<version>", "at": "2026-12-07T10:05:00Z"}}
```

### 4.4 Commands and scripts

```yaml
# commands.yaml
version: 1
commands:
  - id: echo                                # built-in (CMD-17)
    builtin: true                           # cannot be deleted
    title: Echo
    enabled: true
    phrases: {en: ["echo", "sound check"]}  # per command language (D15)
    data: {language: "@primary", mode: required}   # "@primary", a language code or none
    action: {type: core.echo}
    output: {speak: true, show: true}       # no output.language: the data language
    history: {record: true}                 # false: not recorded, so never context of a later request; "explain more" during its sounding answer still uses it from memory (HIS-4, section 6.9)
  - id: translate_from_italian              # user command
    title: Translate from Italian
    phrases: {en: ["translate from italian"], ru: ["перевод итальянского"]}   # ru: "translation from Italian"
    data: {language: it, mode: required}
    action: {type: llm.translate, params: {from: it, to: ru, explain: true, show_original: true}}
    output: {language: ru, script_voices: {latin: it}, speak: true, show: true}   # unmarked Latin text: Italian voice (LNG-13)
  - id: add_note
    title: Note
    phrases: {en: ["add a note"]}
    data: {language: en, mode: required, max_seconds: 15}   # CMD-25: this command's data length limit
    action: {type: script.run, params: {script: add_note}}  # run: foreground, if_running: refuse (defaults)
    output: {speak: true}
    history: {record: false}
  - id: play_music
    title: Music
    phrases: {en: ["play music"]}
    data: {language: en, mode: optional}   # an optional genre; data length limit from the pipeline setting
    action: {type: script.run, params: {script: play_music, run: background, if_running: restart}}   # CMD-26; no time limit
```

Built-in commands (ids and types are fixed; CMD-17 … CMD-22):

| `id` | Type | Data mode | History exchanges (default) |
|---|---|---|---|
| `echo` | `core.echo` | `required` | — |
| `question` | `llm.answer` | `required` | 0 |
| `repeat` | `core.repeat` | `none` | — |
| `explain` | `llm.explain` | `optional` | 1 |
| `stop` | `core.stop` | `none` | — |

The wizard copies the built-in phrases of the command language from `builtin\<lang>.yaml`; without a set the user types phrases or the LLM suggests them (LNG-8, LNG-11). Titles come from the interface language file. "Restore built-ins" replaces the phrases with the shipped ones after confirmation and recreates a built-in record deleted by hand (CMD-2, CMD-17).

| Data mode (CMD-10) | After the command | No data |
|---|---|---|
| `none` | The action starts at once | — |
| `optional` | Waits for data until the data wait ends (default 4 s after the command decision); a recording with hard evidence closes after 1 s of silence, any recording at the data length limit (section 6.5) | The action starts with empty data |
| `required` | Same wait and limit | Response `no_data`; no action |

**Data length limit** (CMD-25, D29). `data.max_seconds` limits a data recording of this command; without it `input.pipeline_settings.data_max_seconds` (default 30 s) applies. Both count from the command decision, like the data wait. `PhraseBook` passes the value to the pipeline; with `mode: none` it is ignored.

**Script commands** (CMD-26, D28). `script.run` parameters: `script` (a registered script id); `run`: `foreground` (default) or `background`; `if_running`: `refuse` (default) or `restart`; `timeout_s`: the time limit of a background run, none by default (a foreground run uses the registered `timeout_s`). With `run: background` the command's `output.speak` and `output.show` have no effect: the registered `output` decides what is shown, and nothing is spoken. The Commands page sets these fields. At most one process runs per registered script, even when several commands use it; the `if_running` of the command being started decides (section 6.6).

`@primary` is the first entry of `languages.data` and follows it (LNG-1). The answer language is `output.language`, by default the data language (`@primary` resolved), or the primary output language for a command with `data.language: none`; the service prompt names it as the default answer language (section 5.4). `output.script_voices` sets this command's per-script defaults for its LLM answers (LNG-13 step 2), ahead of the latest tag (step 3) and of `languages.script_voices` (step 4). In either map a value that is not an output language of that script, for example after the language was removed (LNG-5), is a warning on the Commands or Languages page and is skipped; it never invalidates the file, and removing an output language lists, but does not disable, the commands whose map names it. Validation errors (shown per CMD-2): `data.language: none` without `mode: none`; `optional` or `required` without a language; `data.max_seconds` not a positive number; `action.params.history` outside 0–3 or below 1 for `llm.explain` (CMD-9); `run` or `if_running` outside their values, or `action.params.timeout_s` without `run: background` (CMD-26). Unknown command fields are kept and ignored (LLM-13).

Scripts are registered separately, so a command cannot point to an arbitrary file (CMD-11):

```yaml
# scripts.yaml
version: 1
scripts:
  - id: add_note
    title: Add a note
    argv: ["C:\\Tools\\note.ps1"]   # interpreter by extension
    cwd: "C:\\Tools"
    timeout_s: 30                    # time limit of foreground runs (CMD-11)
    data_via: stdin                  # stdin or env; UTF-8
    output: say                      # say, show or ignore; a background run shows say and show output, never speaks it
    output_language: en
    confirmed: {at: "2026-12-06T12:00:00", sha256: "<file hash at confirmation>"}
```

Interpreters: `.ps1` runs as `powershell.exe -NoProfile -File` (the execution policy is not bypassed); `.cmd` and `.bat` as `cmd.exe /d /c`; `.py` with the app's interpreter; `.exe` directly. No shell; data never on the command line (CMD-12). Registration shows the full command line and needs confirmation; a changed checksum needs confirmation again (CMD-15). Scripts run with the user's rights, never elevated (CMD-14).

### 4.5 History

`history\history.jsonl` (D19): JSON Lines, UTF-8 without BOM, one closed exchange per line, appended when the exchange closes; a line broken by a crash damages no other line.

```
{"v":1,"id":"e7a41d","request_id":"r-0413","t":"2026-12-07T09:42:30Z","t_answer":"2026-12-07T09:42:34Z","source":"voice","command_id":"question","title":"Question","phrase":"question","data":{"text":"tell me about the colosseum","language":"en"},"answer":{"segments":[{"language":"en","text":"The Colosseum is a huge amphitheatre in Ro"}]},"status":"interrupted","stopped_at":"llm","complete":false,"context":true}
{"v":1,"kind":"new_dialog","t":"2026-12-07T10:00:00Z"}
```

| Field | Meaning |
|---|---|
| `v` | Line format version; unknown versions are skipped |
| `id`, `request_id` | Entry id; link to the text-free log events |
| `t` | Command time, UTC ISO 8601; orders the history chat, the context and "repeat" |
| `t_answer` | When the entry closed (answer complete, interrupted or error); shown with the answer message |
| `source` | `voice` or `text` |
| `command_id`, `title`, `phrase` | Command, its title at the time, recognised command phrase |
| `data` | `{text, language}` or `null` |
| `answer` | `{segments: [{language, text}]}`, `{standard: code}` or `null`; never language tags; a segment with `language: null` (LNG-13: no voice for its script) is shown, never spoken, also by "repeat" |
| `status` | `done`, `interrupted` (stopped or replaced), `error` |
| `stopped_at` | With `interrupted`: the latest request stage reached |
| `error` | `{code}`; the explanation only on the page and in the log |
| `complete` | `true` when the whole answer text arrived (LLM stream read to the end; all text of echo, repeat or a script produced); always `false` with `error`; independent of `stopped_at` |
| `context` | `true` for `llm.*` types: the exchange may serve the context of LLM commands (HIS-4) |
| `repeats` | With a "repeat" (CMD-20): the `id` of the exchange it repeated, never another "repeat" (a repeated "repeat" passes on its own `repeats`); "explain more" takes that exchange in its place (HIS-4) |
| `background` | `true` for a background task (CMD-26): the entry opens at its start, is shown as running and closes when the task ends; absent means `false` |
| `repeatable` | `false` if replaced before its first sound, for muted script output and for a background task; absent means `true` |
| `answer_deleted` | `true` after the user deleted only the answer (HIS-9): `answer` is `null`, `context` and `repeatable` are `false` |

Request stages: `working` (preparation; data recognition happens earlier, in the pipeline), `llm`, `script`, `synthesis`, `playback`. `stopped_at` is the latest stage reached (`playback` once sound started, even if the LLM still generates); a running foreground script ended by "stop", manual Stop, a restart or exit, and a background task ended by its Stop button, a restart or exit, get `script`. The output pause is not a stage.

Recording rules (HIS-1):

- `commands` calls `begin` for every request with a recognised command, after the readiness, data and precheck checks and before the previous answer is replaced (not for `busy`); `update` as the answer arrives; `finish` on completion, refusal, stop or replacement. `history` publishes `history.changed` after every change.
- No entry: `not_recognized`, `busy`, aborted intakes, `history.enabled: false`, `history: {record: false}`.
- `not_ready`, `no_data`, `recognition_failed`, `no_previous` and `context_too_long` close the entry as `error`.
- A replaced request is `interrupted` at its latest stage, unless its action had already failed (it stays `error`). A muted script's entry closes as `done` or `error` when the script ends. A background task's entry opens at its start with `background: true` and stays open while the task runs, although its request has finished; it closes as `done`, as `error` with its code, or as `interrupted` at `script` when its Stop button, a restart or exit ends it. An entry still open at a normal exit is closed as `interrupted`; after a crash it is lost.

The "LLM context" column covers the history of LLM commands (HIS-5) and the exchange that "explain more" explains when no answer is sounding (HIS-4, section 6.9). "Explain more" takes the latest exchange with answer text; its older exchanges, with a history depth above 1, come only from the "Yes" row.

| Exchange | LLM context | "Repeat" |
|---|---|---|
| `llm.*` done, or interrupted at `synthesis` or `playback` with `complete: true` | Yes | Yes, unless replaced before its first sound |
| `llm.*` incomplete (including interrupted at `llm`), any error | No; "explain more" explains one that has answer text, with the text it has | No |
| Echo, repeat, script: done, or interrupted at `synthesis` or `playback` with `complete: true` | Only as the exchange "explain more" explains; a "repeat" counts as the exchange it repeated (`repeats`) | Yes, unless replaced before its first sound |
| Foreground script interrupted at `script` or muted | Only as the exchange "explain more" explains, with the text it has | No |
| Background task; "repeat" said during a sounding answer; "stop" | No; for such a "repeat", "explain more" takes the exchange it repeated (`repeats`) | No |
| Any exchange whose answer the user deleted (`answer_deleted`, HIS-9) | No | No |

The dialogue boundary (HIS-8; set only by the user) limits the context and the exchange "explain more" takes from history, not "repeat". During a sounding answer, "repeat" and "explain more" use that answer from memory, even if incomplete, whatever command produced it (section 6.9).

**Limit and rotation.** `max_entries` counts exchanges, not boundary lines. Over the limit, the oldest exchanges are removed by rewriting the file through a temporary file and an atomic replace; a lowered limit applies at once. Start-up reads the file and keeps the last `max_entries` exchanges in memory, so "explain more" works after a restart (HIS-3). An unparsable line is skipped, logged without text and dropped at the next rewrite. All operations run under one lock. With `save_to_disk: false` history stays in memory; switching it off leaves an existing file until the user clears it.

**History chat** (HIS-2, HIS-9), the main part of the main screen (section 5.5). A simple chat view built from the entries: each exchange gives a request message (`t`; the command `title` as a highlighted label, then the data text; a voice or keyboard mark) and an answer message (`t_answer`, absent while the entry is open; the answer text so far, or the standard response text; marks for an open entry ("unfinished", CMD-13; "running" for a background task, CMD-26), `interrupted` and `error`, the error with its explanation; "answer deleted" when so). Dates and times are shown in local time. Text is inserted as text, never as HTML. The page asks `HistoryAdmin` for the newest 50 exchanges and for older ones on scrolling up; `history.changed` over the WebSocket adds or updates messages, and the view follows the newest message only if it was already at the bottom. A "New dialogue" boundary is shown as a divider (HIS-8).

- **Copy** uses the browser clipboard (the page is served from `127.0.0.1`, which browsers treat as a secure origin); a message copies its text as shown: a request its command `title` and data text, an answer its answer text.
- **Delete and Clear all** are dangerous operations with the two-step confirmation of section 5.5 (SEC-4): the first call returns what will be deleted, which the page shows for confirmation; only the repeated, confirmed call makes `ui` call `HistoryAdmin`. The same applies to lowering `max_entries` below the stored number. Deleting a request removes the whole exchange; deleting an answer keeps the request with `answer_deleted`. An open entry (section 7) gets Delete only after it closes; Clear all drops open entries too, and `history` then ignores `update` and `finish` for their `request_id`, so they are never written; the requests and background tasks themselves continue, and `RequestTracker` still holds the sounding answer in memory for "repeat" and "explain more" (section 6.9). Both rewrite the file through a temporary file and an atomic replace, so the text is gone from disk; there is no undo. With `save_to_disk: false` they only remove the deleted lines from a file left from earlier (Clear all deletes that file) and never write in-memory entries to disk.

**Privacy** (HIS-7). Plain text, unencrypted, as the History settings section and the wizard say; never in the log or the diagnostic package; sent only to the LLM, as context (HIS-5) or as the exchange "explain more" explains (HIS-4); removed by Delete and "Clear all" (HIS-9) and by the third uninstall checkbox. No audio.

### 4.6 Responses, cues and localisation

Built-in command sets and standard responses ship for en, ru, de, it, es, fr; the interface ships in en and ru (D7, A13). For another language the user types the texts or the LLM suggests them for confirmation (LNG-8, LNG-11, RSP-2).

**Standard responses** (RSP-1 … RSP-7). Codes and default English texts are in section 9 of the requirements. An action or the dispatcher publishes `result.say {request_id, standard: code}`; `ResponseCatalog` finds the text.

```yaml
# responses\en.yaml (shipped)
version: 1
language: en
responses:
  not_recognized: {text: "Command not recognized"}
  stopped:        {text: "Stopped", mode: cue}      # cue by default
  not_spoken:     {text: "Shown on the screen"}     # in place of a code block or table; spoken only (section 6.15)
```

```yaml
# responses.yaml (user file; overrides field by field; may add languages without a shipped set)
version: 1
responses:
  en:
    not_recognized: {text: ["Sorry, which command?", "Please repeat the command"]}   # random variant (RSP-7)
    llm_unavailable: {mode: both}
```

`text` is a string or a list of variants; `mode` (`words`, `cue`, `both`) overrides `responses.mode` for the code (RSP-3). "Restore default" removes the code from `responses.yaml`.

| Code | Published by | Recorded in history |
|---|---|---|
| `not_recognized` | `commands`: no command after the wake phrase; with an unfinished answer only if speech was heard after the sound stopped (CMD-23) | No |
| `busy` | Dispatcher precheck: the same registered script is still running and the starting command has `if_running: refuse` (CMD-26) | No |
| `no_data`, `recognition_failed`, `not_ready`, `no_previous`, `context_too_long` | Dispatcher, before replacement | As `error` |
| `llm_unavailable`, `llm_timeout`, `llm_empty`, `script_failed`, `script_timeout`, `failed` | Action or service, after replacement | As `error` |
| `script_failed`, `script_timeout` of a muted script or a background task | `commands`, as a deferred error (section 6.6) | Its entry as `error` |
| `stopped` | `commands` after "stop" or manual Stop (not on exit) | The "stop" request as `done` |
| `not_spoken` | `output`: the speech-text cleaner inserts it in place of a code block or table of a spoken text (section 6.15); never on the bus, never shown | No |

Delivery (RSP-2, RSP-4, RSP-5, RSP-6):

1. Language and voice of the primary output language; for `not_spoken`, those of the text around it (section 6.15).
2. Text from `responses.yaml`, else `responses\<lang>.yaml`; never another language.
3. Mode of the code, else `responses.mode` (default `words`).
4. If the response cannot be spoken (no voice, no text, synthesis failure) or its mode is `cue`, its cue plays (for `not_recognized` and `stopped` their own cue, subject to its `cues` switch; for other codes the shared response cue) and the text is shown (without a text, the code and its explanation; `not_spoken` is never shown). A synthesis error is never spoken by the failing synthesiser.
5. The error cause goes to the page and the log; it is spoken only with `speak_reason: true`.

**Cues** (RUN-3) tell the user as early as possible whether a request was taken. They are non-verbal interface sounds (a soft tick, a click), never words: short (the shipped ones at most about 0.3 s), quiet, simple and distinct. They are on by default and each is switchable under `cues`; a switched-off cue is not played, a response text is still shown. The sound of each cue is chosen on the Responses and cues page from the shipped set (`sounds\` in the program folder, generated by a project script, so no third-party licence applies) or a user WAV file in `%APPDATA%\Tamakamo\sounds\` (mono or stereo, any rate; longer than 1 s is refused, the level is limited to the shipped cues' peak); the page previews it and sets the common volume. The player plays cues, so they enter the playback reference.

| Cue | Plays when | Rule |
|---|---|---|
| `listening` | The wake phrase is detected while no app voice is sounding, also while an answer is being prepared | Never on barge-in: the stopping of the app's speech is the cue. The user need not wait for it |
| `intake_closed` | Capture closes with a command found and processing starts: after the command phrase for data mode `none`, otherwise after the end of the data, of the data wait or at the data length limit (CMD-25) | After a start in silence and after barge-in alike. Not for an aborted intake, not without a command, not for a `stops_all` command ("stop" gets `stopped`). For a background script it is the only feedback |
| `not_recognized` | Response `not_recognized` in mode `cue` or `both` | With an unfinished answer only if speech was heard after the sound stopped |
| `stopped` | Response `stopped` | Its default form |
| Response cue | Other responses in mode `cue` or `both`; delivery rule 4 | One shared sound; not switched under `cues`, because it carries a response |

**Interface files** (`locales\<lang>.json`, `LocaleAdmin`): the language name and a flat dictionary with dotted keys, also used for tray strings. Missing strings fall back to `locales\en.json`, whose completeness is a build condition; plurals are avoided by wording. A user language file in `%APPDATA%\Tamakamo\locales\` appears in the list without code changes (LNG-12).

```json
{"meta": {"language": "en", "name": "English", "version": 1},
 "strings": {"tray.stop": "Stop", "commands.limit": "Commands: {commands}, phrases: {phrases}, one-word: {single}"}}
```

**Built-in command files** (`builtin\<lang>.yaml`): phrases of the five built-in commands, reserved "stop" words (CMD-3), trap words (CMD-24; for the catalog command languages, at least en and ru; without a list the Commands page warns), "explain more" templates (CMD-21), Translate wizard templates and grammatical forms of language names (LNG-8, CMD-6). The default en and ru phrases are in section 7 of the requirements.

```yaml
# builtin\en.yaml
version: 1
language: en
commands:
  echo:     {phrases: ["echo", "sound check"]}
  question: {phrases: ["question", "ask a question"]}
  repeat:   {phrases: ["repeat", "say that again"]}
  explain:  {phrases: ["explain more", "tell me more", "more details"]}
  stop:     {phrases: ["stop", "cancel"], reserved: ["stop"]}
trap_words: ["…"]       # frequent words of the language
prompts:
  explain: "The user said \"explain more\" about the previous answer and added no request. Decide what the user wants; usually it is a more detailed explanation of that answer. Reply in {answer_language}."
  explain_with_data: "The user said \"explain more\" about the previous answer and added a request: \"{data}\". Decide what the user wants, for example a more detailed explanation or an answer to a follow-up question about that answer. Reply in {answer_language}."
```

Every shipped set passes, in the build, the vocabulary check against its catalog command model and the CMD-3 rules; the check keeps the Russian letter «ё» (LNG-8). Prompt templates are English with an explicit answer language; a missing template falls back to `builtin\en.yaml`. Built-in phrases and response texts never fall back to another language. A user file in `%APPDATA%\Tamakamo\` overrides the shipped file of the same language.

`{name}` substitution runs once and inserts plain text that is never parsed again, so braces in user text are safe; `{{` and `}}` are literal braces; an unknown name is a validation error at load. Prompt names: `{answer_language}` (English language name, for example "Russian") and `{data}`.

## 5. Contracts

This section fixes names, responsibilities and semantics. Exact signatures, types, error classes and the event delivery rules (dispatcher, threads, monotonic clock) are fixed in the stage-0 contracts document (ARC-11). Contracts are versioned; an incompatible change raises the version, which is checked when a provider or pipeline connects.

### 5.1 Events

Log records have the form `{t, kind, …}`, `t` in seconds on the monotonic clock since session start. Pipeline-internal events (wake, command, data) go only to the log. The bus delivers events to each subscriber in publication order.

| Event | Publisher → subscribers | Fields and rules |
|---|---|---|
| `request.received` | `input` → `commands`, log | `request_id`; `command_id` (empty: no command found); `data {text, language, evidence, error}` (`error`: data recogniser failure); `source` (`voice`, `text`); `aborted` (`pause`, `mic` (also sleep), `cancel`, `exit`, `error`; if set, nothing runs); `speech_after_pause` (section 6.10). Every open intake ends with exactly one such event |
| `input.state` | `input` → `app`, `ui`, `output`, `commands` | `state`: `idle`, `command_window`, `recording`, `processing`; `mic`: `ok`, `lost`, `busy`, `no_signal`; `paused`: the listening pause (RUN-2), whoever set it; `request_id` of the open intake; with `processing`: `intake_cue`. `processing` means capture closed with a command found: no more speech is taken, data recognition may still run; `output` plays `intake_closed` if `intake_cue` is true (false for a `stops_all` command). `idle` comes no earlier than `request.received`. `idle` → `command_window` pauses voice output; at that moment `commands` records the sounding answer (the unfinished answer already audible) of whatever command, with its command title, data and the text received so far, which `repeat` and `explain more` use through `ActionContext.current_answer`, and `app` starts ducking or pausing other apps' sound (section 6.14) |
| `request.cancel` | `app` (Stop hotkey, tray Stop, exit), `ui` (main screen Stop), `commands` (voice "stop") → `commands`, `llm`, `output`, `input` | `request_id` or `all`; `by`: `voice`, `key`, `ui`, `exit`. Hard stop: foreground scripts and deferred errors included; background tasks continue, except with `by: exit` (CMD-26). Except for `by: voice` it clears the output pause, and `input` ends an open intake with `aborted: cancel` (`exit` on exit) |
| `request.replaced` | `commands` → `output`, `llm`, script runner | `request_id`. `output` drops the request's unplayed sound, pending error response and later spoken results (deferred script errors excepted, section 6.6); display continues. `llm` closes the request; `mute` types are not cancelled |
| `output.resume` | `commands` → `output` | `request_id` of the intake; `rewind`: an answer to replay from its first sentence; empty: resume from the start of the interrupted sentence |
| `request.stage` | `commands` (`working`, `llm`, `script`), `output` (`synthesis`, `playback`) → `commands`, `output`, `app`, `ui`, log | `request_id`, `stage`; `working` adds `speak` (the request will produce speech) |
| `request.finished` | `commands` → `output`, `app`, `ui`, log | Exactly once per command request, when it stops being the unfinished answer. For a replaced or muted request: after the new request's `working`. For a background script: once its process has started |
| `task.state` | `commands` → `ui`, `app`, log | Background tasks only (CMD-26): `task_id` (the request id of its start), `command_id`, `title`, `state` (`running`, `done`, `error` with `code`, `interrupted`), `started_at`. Published at the start and at the end. `app` keeps the running tasks for the exit confirmation; `ui` lists them under "Running tasks" |
| `result.say` | `commands` → `output` | `request_id` and either `text` + `language` + `sentence_id` (shared by the language parts of one sentence; a script line is one sentence; the last part of a sentence ended by a line break keeps that line break, section 6.15) or `standard` (a response code); `deferred: true` on `script_failed` and `script_timeout` of a muted script or a background task (section 6.6) |
| `result.show` | `commands` → `output`, `ui` | `request_id`, `text` (no tags); a background task's output uses its `task_id` as `request_id` |
| `result.done`, `result.error` | `commands` → `output`, `ui` | `request_id`, `message`; `result.error` adds `code` |
| `speech.state` | `output` → `input`, `app` | `speaking`, `until`, `wake_masked`. On an output pause `until` is when the sound actually stopped, or the end of the `listening` cue; `PipelineAudio.position_at` maps it to the microphone. While `wake_masked` is set, `input` ignores detections (RUN-10) |
| `speech.start`, `speech.end` | `output` → `commands`, log | `request_id`; `speech.end` after every fragment not cut by a pause |
| `speech.done` | `output` → `commands` | `result.done` or `result.error` received and nothing left to speak. Not published while output is paused; until the answer closes, output keeps all its sentences |
| `commands.changed` | `commands` → `input` | Phrase set version |
| `history.changed` | `history` → `ui` | `change`: `added`, `updated`, `deleted`, `cleared`, `boundary`; `entry_id` (absent on `cleared` and `boundary`) |
| `action.start`, `.say`, `.show`, `.done`, `.error`; `llm.first_token` | `commands`, `llm` → log, `ui` | `request_id` |
| `component.progress`, `component.state` | `components` → `ui`; `component.state` also → `app`, `input`, `output`, `commands` | `component_id`, progress or state. On `component.state`: `app` starts listening once the minimum is installed (FRS-12); `input` and `output` load a newly installed engine or voice, and `input` starts the GPU probe after `gpu_runtime` (DL-8); `commands` re-evaluates readiness (CMD-7) |
| `app.state` | `app` → `ui`, `platform` | Application state (section 7); the tray icon and the main screen's status indicator show it |
| `platform.command` | `platform` → `app` | `action`: `stop`, `pause_listening` (toggle), `open_main`, `open_settings`, `exit`; `by`: `key`, `tray`. `app` maps `stop` to `request.cancel {all, by: key}`, `pause_listening` to `InputAdmin.set_paused`, `exit` to `request.cancel {all, by: exit}` and shutdown, after a confirmation while background tasks run (section 6.6); `open_main` (a click on the tray icon, the menu item "Main screen") and `open_settings` open the running instance's main screen or settings pages through `platform` (section 6.12) |
| `power.state` | `platform` → `input`, `output`, `app` | `suspend`: an open intake ends with `aborted: mic` and the source closes. `resume`: the device reopens at once and the echo canceller resets (RUN-6) |
| `settings.changed` | `core` → readers of settings | `keys` (changed paths), `version`; after a valid file is applied |
| `audio.devices_changed` | `platform` → `input`, `output`, `app`, `ui` | `kind` (`input`, `output`), `default_changed`; after PortAudio re-initialisation and the reopening of the streams, so `InputAdmin.device()` and `OutputAdmin.device()` already report the devices in use, a chosen output device's absence included |

The echo canceller adds no events; the settings pages read its state through `InputAdmin`.

**Output pause and resume** (D18). `output.resume` is published exactly once per voice `request.received`: after `request.replaced`, the accepted command's `working`, `request.cancel` and the intake response (those that occur), and before the new request's `result.say`, even if nothing was paused. The intake response sounds before the paused answer resumes. The pause also ends on `request.cancel {all}` from the hotkey, the tray, the main screen or exit. During the pause nothing new sounds except the `listening` and `intake_closed` cues and the intake response. Text requests neither set nor clear the pause; a text "repeat" during a sounding answer gets `output.resume {rewind}` with its own `request_id`, applied after an open voice intake.

**Request stages** (D17). Stages overlap (RUN-8), so events and history carry the latest stage reached; completeness is the separate history field `complete`. A request lasts until `result.done` or `result.error` plus `speech.done`; replaced and muted requests close on `result.done` or `result.error` alone; a background script's request closes once its process has started, and the task lives on without a request (section 6.6).

**Timings** (RUN-7) are differences of `t` marks: wake detection, end of command, end of data, `request.received`, `action.start`, `llm.first_token`, `speech.start`, and wake detection → sound stopped. The log also records stage transitions, pauses without a command, replacements, recordings closed by the data length limit, background task starts and ends, microphone busy periods, output device fallbacks and returns, ducking and pausing of other apps' sound, tag violations, spoken corrections, speech-text cleaning counts per kind of change (section 6.15), and echo canceller state, delay estimates, offset changes and resets, without audio.

### 5.2 Ports

```python
# --- input ---
class AudioPipeline(Protocol):          # provider kind audio_pipeline (ARC-14)
    def start(self, audio: PipelineAudio, ctx: PipelineContext,
              emit: Callable[[Request], None]) -> None: ...
    def stop(self, reason: str) -> None: ...   # pause | mic | exit; ends an open intake
    def reload(self) -> None: ...       # phrases or command language changed; applied after an open intake

class PipelineContext(Protocol):        # contract ports only
    phrases: PhraseBook
    components: ComponentStore
    providers: ProviderRegistry         # creates the engine kinds listed in `uses`
    events: EventBus                    # reads speech.state, request.cancel; publishes input.state
    llm: LlmService | None              # only if the pipeline declares that it needs the LLM

@dataclass(frozen=True)
class Request:
    request_id: str
    source: str                         # voice | text
    command_id: str | None
    data: RequestData | None            # text, language, evidence, error
    aborted: str | None = None          # pause | mic | cancel | exit | error
    speech_after_pause: bool = False

class PhraseBook(Protocol):             # commands -> input
    def entries(self, language: str) -> list[PhraseEntry]: ...
    # PhraseEntry: command_id, phrases, data language (@primary resolved), data mode,
    # data length limit (None: the pipeline setting, CMD-25), intake_cue;
    # all enabled commands with phrases, not-ready ones included, so that invoking one gives not_ready (CMD-7)

class PhraseChecker(Protocol):          # pipelines with closed_command_list -> commands, ui
    def check(self, language: str, phrases: list[str]) -> list[PhraseIssue]: ...   # out-of-vocabulary words

@dataclass(frozen=True)
class AudioBlock:
    samples: np.ndarray                 # 16 kHz mono
    device_time: float | None = None    # capture time of the first sample (monotonic clock); unused in v1

class AudioSource(Protocol):            # provider kind audio_source: raw microphone
    device: str                         # full endpoint name
    breaks: int                         # grows on every gap, overflow and reopen
    def read(self, timeout: float) -> AudioBlock | None: ...
    def now(self) -> int: ...           # samples captured so far, incl. time since the last block

@dataclass(frozen=True)
class AudioFrame:
    position: int                       # microphone index of the first sample
    detect: np.ndarray                  # wake detectors, VAD
    speech: np.ndarray                  # command and data recognisers
    raw: np.ndarray                     # raw microphone: level, samples, diagnostics

class PipelineAudio(Protocol):          # input (audio source + EchoStage) -> pipeline
    lag: int                            # delay in samples added by the echo canceller; 0 without it
    def read(self, timeout: float) -> AudioFrame | None: ...
    def position_at(self, t: float) -> int: ...   # microphone position at monotonic time t

class EchoCanceller(Protocol):          # provider kind echo_canceller (RUN-11)
    frame: int                          # samples per frame (speex: 160 = 10 ms)
    lag: int                            # one delay for both outputs
    def process(self, mic: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...  # (detect, speech)
    def reset(self) -> None: ...        # process and reset only from the audio core thread

class WakeDetector(Protocol):           # provider kind wake_detector; used only by pipelines
    name: str
    def feed(self, frame: np.ndarray, position: int) -> Detection | None: ...   # position: index of the first sample
    def reset(self) -> None: ...
    # Detection: detector name, trigger position, score, phrase end if known, matched sample

class CommandRecognizer(Protocol):      # provider kind command_recognizer; used only by pipelines
    def set_phrases(self, phrases: list[str], trap_words: list[str]) -> None: ...  # rebuilds the grammar
                                        # ([unk] copies, trap words, CMD-24); the model stays loaded (D13)
    def unknown_words(self, words: list[str]) -> list[str]: ...   # out-of-vocabulary words (PhraseChecker)
    def start(self, position: int) -> None: ...                   # new command window
    def feed(self, frame: np.ndarray) -> CommandResult | None: ... # final result at an endpoint
    def partial(self) -> str: ...                                 # partial text; never a decision (section 6.5)
    def finish(self) -> CommandResult | None: ...                 # takes the final result; the window closes
    # CommandResult: phrase, heard text, confidence, word times (end of the last word)

class Vad(Protocol):                    # provider kind vad; used only by pipelines
    def speech_prob(self, frame: np.ndarray) -> float: ...
    def reset(self) -> None: ...        # a fresh VAD per intake (section 6.10)

class InputAdmin(Protocol):             # input -> ui, app; besides devices, samples, checks and the echo canceller state:
    def set_paused(self, paused: bool) -> None: ...   # listening pause (RUN-2)
    def device(self) -> DeviceStatus: ...             # the microphone in use (section 6.12)
    def level(self) -> float | None: ...              # raw-microphone level of the latest ~100 ms, dBFS; None while paused or the microphone is lost or busy
    # DeviceStatus: name (full endpoint name), follows_default, missing (output only: the chosen device is absent)

# --- commands ---
class ActionType(Protocol):             # built-in type, runs in process
    id: str
    def precheck(self, call: ActionCall, ctx: ActionContext) -> str | None: ...   # busy | no_previous | context_too_long
    def run(self, call: ActionCall, ctx: ActionContext) -> Iterator[ActionEvent]: ...

class ActionTypeSource(Protocol):       # registry source (ARC-16)
    def types(self) -> list[ActionTypeInfo]: ...
    def templates(self) -> list[CommandTemplate]: ...
    def precheck(self, call: ActionCall, ctx: ActionContext) -> str | None: ...
    def run(self, call: ActionCall, ctx: ActionContext) -> Iterator[ActionEvent]: ...

@dataclass(frozen=True)
class ActionCall:
    action_type: str                    # type id; a source with several types runs this one
    command_id: str
    params: Mapping[str, Any]           # the command's action.params; unknown fields ignored (LLM-13)
    data: RequestData | None

class ActionContext(Protocol):
    ui_language: str
    cancel: CancelToken
    current_answer: HistoryEntry | None # sounding answer of any command, held by RequestTracker; a sounding "repeat" gives the exchange it repeated
    def history(self, n: int, before: str | None = None) -> list[HistoryEntry]: ...   # context (llm.*) exchanges only (HIS-4), oldest first; before: only older than this entry
    def explain_source(self) -> HistoryEntry | None: ...   # HIS-4: the exchange "explain more" explains when nothing sounds

# ActionEvent: say(text, language) | show(text) | done | error(code, message)

class CommandsAdmin(Protocol):          # commands -> ui; besides commands, scripts and phrase checks:
    def tasks(self) -> list[TaskInfo]: ...           # running background tasks (CMD-26)
    def stop_task(self, task_id: str) -> None: ...   # its Stop button: kills the tree; entry interrupted at script
    # TaskInfo: task_id (request id of its start), command_id, title, started_at, latest output lines

# --- history ---
class HistoryStore(Protocol):           # history -> commands
    def begin(self, request_id: str, head: HistoryHead) -> None: ...   # time, source, command, phrase, data, context, repeats
    def update(self, request_id: str, **fields) -> None: ...           # segments, complete, repeatable
    def finish(self, request_id: str, status: str,                     # done | interrupted | error
               stopped_at: str | None = None, error: ErrorInfo | None = None) -> None: ...
    def recent(self, n: int, for_context: bool = True,
               before: str | None = None) -> list[HistoryEntry]: ...   # oldest first; before: only older than this entry
    def last_answer(self) -> HistoryEntry | None: ...                  # HIS-6
    def explain_source(self, exclude: str | None) -> HistoryEntry | None: ...   # HIS-4: latest exchange with answer text after
                                        # the boundary, any command; "repeat" resolved through `repeats`; exclude: the request it replaces

class HistoryAdmin(Protocol):           # history -> ui (HIS-2, HIS-3, HIS-8, HIS-9); ui confirms delete, clear and a lowered max_entries first
    def page(self, before_id: str | None, limit: int = 50) -> list[HistoryEntry]: ...   # oldest first; older pages on scroll
    def delete(self, entry_id: str, part: str) -> None: ...            # part: "request" (the whole exchange) | "answer"
    def clear(self) -> None: ...
    def new_dialog(self) -> None: ...   # context boundary (HIS-8)
    def set_storage(self, enabled: bool, save_to_disk: bool, max_entries: int) -> None: ...
    def search(self, text: str) -> list[HistoryEntry]: ...             # HIS-8
    def export(self, entry_ids: list[str]) -> str: ...                 # HIS-8, plain text

# --- LLM ---
@dataclass(frozen=True)
class LlmRequest:
    user_text: str                      # the command's data
    command_prompt: str                 # request text or template (CMD-9); empty: user_text is the request
    answer_language: str
    allowed_languages: list[str]        # output profile (LNG-1, LNG-7)
    command_script_voices: Mapping[str, str]   # the command's per-script defaults (LNG-13 step 2)
    global_script_voices: Mapping[str, str]    # languages.script_voices (LNG-13 step 4); the latest tag (step 3) sits between
    history: list[HistoryEntry]         # oldest first; may be empty (HIS-5)
    max_tokens: int | None              # CMD-9

@dataclass(frozen=True)
class LlmDelta:
    text: str                           # from the provider: raw; from the service: without tags
    language: str | None                # by tags or by script (LNG-13); None from the provider, and from the service for text no voice can speak (shown, not spoken; `commands` publishes its `result.say` with `language: None`, which the speech sink only passes through the speech-text cleaner's state and never speaks, section 6.15)
    error: str | None = None            # llm_unavailable | llm_timeout | llm_empty | context_too_long

class LlmProvider(Protocol):
    def status(self) -> LlmStatus: ...                  # not found | not running | available
    def models(self) -> list[LlmModel]: ...             # language models only, each with its context length
    def ensure_ready(self, model_id: str) -> None: ...  # load with explicit context length, warm up
    def chat(self, req: LlmRequest, system: str, cancel: CancelToken) -> Iterator[LlmDelta]: ...
    # optional, by capability: download_model(...)

class LlmService(Protocol):             # llm -> commands; one request at a time (LLM-7)
    def stream(self, req: LlmRequest, cancel: CancelToken) -> Iterator[LlmDelta]: ...
    def precheck(self, req: LlmRequest) -> str | None: ...   # context_too_long without calling the model
    def status(self) -> LlmStatus: ...

# --- data recognition and output ---
class DataRecognizer(Protocol):
    languages: frozenset[str]
    def transcribe(self, audio: np.ndarray, language: str) -> Transcript: ...

class Synthesizer(Protocol):
    def voices(self) -> list[VoiceInfo]: ...
    def synthesize(self, text: str, voice_id: str) -> Iterator[AudioChunk]: ...

class OutputSink(Protocol):
    name: str
    def handle(self, event: ResultEvent) -> None: ...   # say, show, done, error
    def hold(self) -> None: ...                         # output pause until the intake ends
    def resume(self, rewind: str | None) -> None: ...   # output.resume
    def cancel(self, request_id: str | None) -> None: ...

class OutputAdmin(Protocol):            # output -> ui, app; besides voices, samples, previews and cues:
    def device(self) -> DeviceStatus: ...   # the output device in use; missing: the chosen device is absent and the Windows default plays (D31)

class ResponseCatalog(Protocol):        # core -> output
    def text(self, code: str, language: str) -> str | None: ...   # user edits applied; random variant; None: RSP-4
    def mode(self, code: str, language: str) -> str: ...          # words | cue | both: the code's mode, else responses.mode (RSP-5)
    def languages(self) -> list[str]: ...

class PlaybackReference(Protocol):      # output -> input (RUN-11)
    def subscribe(self, listener: PlaybackListener) -> None: ...

class PlaybackListener(Protocol):       # EchoStage; thread-safe, non-blocking, records only
    def started(self, playback_id: str, device: str, device_time: float | None = None) -> int: ...
    def chunk(self, playback_id: str, samples: np.ndarray) -> None: ...   # 16 kHz mono, after app volume
    def stopped(self, playback_id: str, played: int) -> None: ...

# --- common ---
class AudioHost(Protocol):              # platform; the only owner of PortAudio initialisation
    def devices(self) -> list[AudioDeviceInfo]: ...     # WASAPI endpoints and defaults
    def subscribe(self, holder: AudioStreamHolder) -> None: ...   # holder: close_streams(), reopen_streams()
    def reinitialize(self) -> None: ...

class OtherAudio(Protocol):             # platform -> app, ui (RUN-13): Core Audio sessions, media transport controls
    def lower(self, mode: str, duck_level: float, app_device: str | None) -> None: ...   # duck | pause; saves the originals to ducking.json first
                                        # app_device: the endpoint the player uses if it is not the Windows default; while lowered, a call only updates it
    def restore(self) -> None: ...      # volumes back, except those the user changed; paused media played again
    def recover(self) -> None: ...      # at start: volumes left in ducking.json after a crash
    def last_error(self) -> str | None: ...   # read by ui for the Audio page (RUN-13)

class ComponentStore(Protocol):
    def path(self, component_id: str) -> Path | None: ...   # None: not installed
    def is_installed(self, component_id: str) -> bool: ...
    def gpu_probe(self) -> GpuProbeResult | None: ...             # stored result with versions (DL-8)
    def set_gpu_probe(self, result: GpuProbeResult) -> None: ...  # written to installed.json

class Downloader(Protocol):             # components
    def fetch(self, url: str, dest: Path, *, sha256: str | None, max_size: int) -> FetchResult: ...

class ProcessRunner(Protocol):          # platform -> commands (scripts), input (GPU probe)
    def start(self, argv: list[str], *, cwd: Path, env: Mapping[str, str],
              stdin: bytes | None, limits: Limits) -> ProcessHandle: ...
    # ProcessHandle: stdout and stderr lines, stdin, kill_tree(), exit code
```

**Input ports.** One intake at a time; `stop()` ends an open intake. Listening pause (RUN-2): `InputAdmin.set_paused` (called by `app` for the tray and the hotkey, by `ui` for the main screen) calls `stop("pause")`, the pipeline emits `request.received {aborted: pause}` and `input.state {idle, paused}`, then the audio source closes; unpausing calls `start()` again and `input.state` follows with `paused` false. Data length limit (CMD-25): the pipeline reads it per command from `PhraseBook`, else from its setting `data_max_seconds`. `PhraseChecker` keeps the letter «ё». `AudioSource.device` and the `device` of `PlaybackListener.started` (the output device actually in use) key the device pair in `echo.json`. `InputAdmin.level()` is computed from `raw` on the audio core thread and gives only a number. All signals of an `AudioFrame` share positions; `lag` shifts only delivery time. A canceller without a split returns one signal twice; speex delays its linear output to match its preprocessor, so both outputs share one `lag`. `WakeDetector`, `CommandRecognizer` and `Vad` are provider kinds used only by pipelines; their ports are in the contracts package. A pipeline maps the recognised phrase to a command through `PhraseBook`.

**Playback reference.** `EchoCanceller` only processes frames; everything else belongs to `EchoStage` (D11). A playback is one continuous stretch of sound with its own `playback_id`; any gap, pause or resume starts a new one. The output callback calls `started` when the device takes the first block; `EchoStage` reads `AudioSource.now()` at once and places the reference at that position plus the stored offset (section 6.13). `started` returns the silence samples the player plays first; they are not part of the reference. `chunk` gets every block before the device does. `stopped` gives the number of samples the device will actually play, by the player's estimate; the reference is cut there. The optional `device_time` fields allow a more precise placement later without a contract change.

**PortAudio owner.** Only `AudioHost` initialises PortAudio. On a change of the device list or a default device, `platform` calls `reinitialize()`: the holders (microphone source, player) close their streams, PortAudio restarts, the holders reopen, and `audio.devices_changed` follows. An `auto` microphone and an `auto` player reopen on the new defaults; a named microphone on its endpoint; a player with a chosen device on that endpoint, or on the Windows default output device while it is not listed, and back on the endpoint once it is listed again (D31). Reopening on a device that did not disappear needs no re-initialisation: a new device choice reopens only the holder concerned.

**Other ports.** `Downloader.fetch` resumes by `Range`, follows the redirect again and checks size and SHA-256; unpacking is a separate call. `ProcessRunner` uses no shell; a Job object ends the process tree. `LlmProvider.chat` gets the service prompt as `system`, a trimmed history and the final user message. `OutputSink.hold` plays the `listening` cue only if no voice was sounding. `ResponseCatalog` merges the shipped and user response files. `Tray` also shows a native confirmation (`confirm(text) -> bool`), used for exit while background tasks run. `OtherAudio`: section 6.14. `InputAdmin.device()`, `InputAdmin.level()` and `OutputAdmin.device()` feed the main screen and the Audio page (section 6.12). Admin services for the settings pages (`CommandsAdmin`, `HistoryAdmin`, `ResponseAdmin`, `LocaleAdmin`, `InputAdmin`, `OutputAdmin`, `LlmAdmin`, `ComponentsAdmin`) are built like ports. Each provider kind and the pipeline kind has a contract test suite (ARC-15); the `echo_canceller` suite uses synthetic echo.

**Action types** (ARC-16). `ActionTypeInfo` holds: id; declarative parameters; data mode; result events; readiness and the "not ready" reason; `on_replace` (`cancel` or `mute`; `script.run` mutes a foreground run; a background run is no longer a request when a replacement comes); `current_answer` (`none`, `rewind` for `core.repeat`, `context` for `llm.explain`); `stops_all` (only `core.stop`). With `rewind` and a sounding answer the tracker rewinds that answer instead of replacing it; with `stops_all` it stops everything (section 6.10). The v1 source is the built-in set `core.echo`, `llm.answer`, `core.repeat`, `llm.explain`, `core.stop`, `llm.translate`, `script.run` (CMD-5). With a sounding answer, `precheck` of a `rewind` type never returns `no_previous`; neither does a `context` type, whatever command produced that answer, and it checks `context_too_long` with that exchange included.

**Execution contract** (ARC-17). Built-in actions and scripts get the same input (data, parameters, interface language, history on request) and emit the same events: say (with language), show, done, error.

- `ctx.cancel` fires on stop for every action, and on replacement only for `on_replace: cancel`. A `mute` action without `done` or `error` yet keeps running muted.
- A background `script.run` reports `done` once its process has started; the process then belongs to the script runner as a task, which `ctx.cancel` no longer reaches (section 6.6).
- After cancellation the action ends its stream; its later `say` and `error` are neither published nor voiced.
- `error(code, …)`: `commands` publishes `result.say {standard: code}` and closes the entry as `error`.
- For a replaced request with a cancelled action, `commands` publishes `result.done` at stream end and calls `finish(interrupted, stopped_at)`. If `result.done` or `result.error` came before the replacement, `finish` is called at once (`interrupted` or `error`).
- `precheck` runs before replacement with the same context as `run`.
- The contract is versioned and documented, and is the base for future extensions (Appendix A).

### 5.3 Provider description

Every provider publishes a descriptor readable without creating the provider (ARC-4). The wizard and settings pages build screens from it (ARC-5), `core` applies the online rules (ARC-10), and `components` learns what to download.

```yaml
id: lmstudio
kind: llm
api: 1                                   # contract version of the kind (ARC-11)
title: LM Studio
locality: local                          # local | online
capabilities: [list_models, load_model, download_model, stream, reasoning_off]
settings:
  - {id: address, kind: string, title: Server address, default: "http://127.0.0.1:1234"}
  - {id: token, kind: secret, title: Access token, optional: true}
  - {id: context_length, kind: number, title: Context length at model load, default: 8192}
  - {id: reasoning, kind: flag, title: Reasoning, default: false}   # LLM-6
requires_components: []
```

Setting kinds: string, number, flag, choice, language, file, LLM model, secret, group. An online provider has `locality: online`, a secret key and an address. `core` refuses to create it without consent and while "offline only" is on; before consent the interface shows exactly what will be sent. V1 has no online providers; the rule is tested with a test online provider.

A pipeline descriptor adds `uses` and pipeline capabilities:

```yaml
id: phrase_command_data
kind: audio_pipeline
api: 1
title: Phrase → command → data
locality: local
uses: [vad, wake_detector, command_recognizer, data_recognizer]   # engine kinds taken from the registry
capabilities: [wake_samples, closed_command_list, data_recording]
settings:
  - {id: data_max_seconds, kind: number, default: 30}   # CMD-25
  - id: command_guard                    # CMD-24
    kind: group
    advanced: true
    settings:
      - {id: unk_copies, kind: number, default: 4}
      - {id: trap_words, kind: string, multiple: true, default: []}
      - {id: confidence, kind: group, settings: [{id: single_word, kind: number, default: 0.95},
                                                  {id: other, kind: number, default: 0.8}]}
requires_components: [vad, wake_embedding, wake_kws, command_recognizer, data_recognizer]
```

`wake_samples` adds the wake phrase step (FRS-7), `closed_command_list` the vocabulary check (CMD-3), `data_recording` the data language choice; a pipeline without a capability lacks those steps. The echo canceller uses the same format (`id: speex`, `kind: echo_canceller`) with no settings, no components and no wizard step.

### 5.4 Service prompt and language tags

`PromptBuilder` (D21) and `TagParser` (D22) live in `llm`; other modules see only `LlmRequest` in and `LlmDelta` with a language out.

**Content** (LLM-14), one text for all commands. The parts carry the letters of LLM-14; the text puts (e) first:

- (e) Voice-assistant environment, in every request the LLM service sends, a translation and "explain more" included, with no switch: the model works inside a voice assistant on the user's computer; the user's input normally comes from speech recognition (text input, ARC-9, is the exception); the reply is read aloud by a speech synthesiser, so it must be text-to-speech friendly: plain sentences; no Markdown, lists, tables, emoji, URLs or code unless explicitly asked; symbols and abbreviations written as they are spoken. The language tags of (c) are not markup in this sense; the text says so.
- (a) Recognition hint: the input may contain recognition errors; the LLM silently takes the most likely meaning, keeps meaningful input, never mentions corrections, asks to repeat only for unintelligible input. For `llm.answer` and `llm.explain`, not for `llm.translate` until verified; switch `llm.prompt.recognition_hint`. Answers mentioning a correction are counted in the log.
- (b) Spoken style: plain text, no markup, lists or emoji; one to three sentences unless details are asked for. The text states the plain-text rule once, in (e), and keeps only the length rule here. "Numbers in words" waits for verification.
- (c) The command's answer language and the tag rules, with examples built for the output profile from `src/tamakamo/llm/prompt_examples.yaml`: a sentence with one foreign word and three short dialogues (a mixed answer, an answer in the answer language alone, an answer in another language on request), as in the prototype's tested prompt. A language without example data gets the rules alone; a language is added by data. On Mistral Small 3.2 the examples raise lossless tagging on the 24-request set from 62–67 % to 71–75 %.
- (d) Dialogue history if the command uses it; it is sent apart from the service prompt (see "Sending to LM Studio") and counts toward the 1200-token history budget, not the 600 tokens.

At most 600 tokens, (e) included, counted with the reference models' tokenizers: the build checks a bound of 3.5 characters per token, the lowest ratio measured, and the live tests measure real tokens (445–467 on Mistral Small 3.2 for three to six output languages). The budget rule of history trimming (one token ≈ two characters) is a separate, safer estimate; it is not used for this limit. Versioned with the program; read-only on the LLM page. The text is the shipped file `src/tamakamo/llm/service_prompt.txt`, one section per part; the request sets of ARC-15 check it on live models, other output profiles and the effect of (e) at stage 5 (V12). A contract test checks that every request the test LLM provider receives holds (e) (AC-11). Template sketch (the shipped file is normative):

```text
[environment]        every request
You are part of a voice assistant on the user's computer. The user's words normally come from speech
recognition, and a speech synthesiser reads your reply aloud. Write plain sentences that sound natural
when spoken. Do not use Markdown, lists, tables, emoji, URLs or code unless the user explicitly asks
for them. Write symbols and abbreviations the way they are spoken. The language tags below are not markup.
[recognition_hint]   llm.answer and llm.explain, while llm.prompt.recognition_hint is on
…
[style]
Answer in one to three sentences unless the user asks for details. …
[languages]
Answer in {answer_language} unless the user asks otherwise. … tag rules for the allowed languages …
```

**Substitutions.** The allowed languages and tags come from `languages.output`. The template's rule on the default answer language always names the command's answer language (models drift otherwise). The recognition section (a) appears only for `llm.answer` and `llm.explain`; the environment section (e) always. The last message is `command_prompt` with the data substituted, or `user_text` if the prompt is empty; for "explain more" the template from `builtin\<lang>.yaml`. An empty last message is never sent.

**Sending to LM Studio.** `/api/v1/chat` takes no roles: `lmstudio` passes the service prompt as `system_prompt` and the history as text in the request field `input` ("Previous question" / "Previous answer" pairs, oldest first, then "New request"; the exchange of another command that "explain more" explains as a "User's request" / "Assistant's answer" pair, section 6.9). A provider with roles passes messages; the neutral pair becomes a user and an assistant message. Requests carry `store: false`; `previous_response_id` is not used. History holds no tags (section 4.5); a previous answer with more than one segment language is sent with tags rebuilt from its segments, so the model sees the format it must follow (LNG-7).

**History trimming** (HIS-5). The context length is the `context_length` set at model load (LLM-5); LM Studio truncation is never relied on. One token ≈ two characters.

1. Take at most the three latest suitable exchanges and no more than the command asks for (CMD-9; default 0 for "question", 1 for "explain more"). For "explain more" the exchange it explains (HIS-4: the sounding answer of any command, else the latest exchange with answer text) comes last, even if incomplete or not from an LLM command; any older exchanges are `llm.*` context exchanges (section 6.9).
2. Budget: service prompt + history + input + `max_tokens` ≤ context length − 300; history ≤ 1200 tokens.
3. While either limit is exceeded and more than one exchange remains, drop the oldest exchange.
4. If the single remaining exchange still does not fit and its answer exceeds 600 tokens, cut the answer at a sentence end to 1200 characters; if it still does not fit, drop it.
5. If the request does not fit without history, or "explain more" has no exchange that fits: `context_too_long` without calling the LLM.

**`TagParser` rules** (LNG-7, streaming):

1. A word outside a valid tag, or inside a tag whose language uses another script than the word, gets the voice of LNG-13, decided per word by its script: the answer language if it uses that script; else `command_script_voices`; else the latest tag of that script earlier in the answer; else `global_script_voices`; else the first output language of that script. With none, the word is shown, not spoken, and counted as a violation. A word is a run of letters of one script, combining marks included, so «USB-кабель» gives the Latin word "USB" and the Cyrillic word «кабель»; a word split across deltas gets one decision, taken at its first letter. Text without letters (digits, punctuation, spaces) joins the preceding word of the same fragment, or, at the start of the answer or of a fragment, the following word (held until it arrives), so streaming and complete parsing agree (rule 9).
2. An opening tag with a code from `allowed_languages` starts a fragment; the matching closing tag ends it. No nesting: an opening tag inside a fragment starts a new fragment.
3. Unpaired, extra and unknown tags are dropped, their text kept; a fragment open at the end closes implicitly.
4. Characters from `<` are buffered until it is clear whether they form a tag, no longer than the longest valid tag; no word is lost.
5. The script check is per word; a tag is trusted only for words of its own language's script. A language's script comes from the CLDR likely-subtags data shipped with the app (for example `ru` → Cyrillic, `en`, `de`, `it`, `es`, `fr` → Latin), so a language added through the catalog needs no code change; a word's script is the Unicode script of its letters, and CLDR codes that stand for several scripts are expanded (`Hans`, `Hant` → Han; `Jpan` → Han, Hiragana, Katakana; `Kore` → Hangul, Han), so a `zh` voice still matches Han letters. V1 settings offer the Latin and Cyrillic scripts.
6. Output is `LlmDelta(text, language)`. The segmenter in `commands` splits the answer into sentences; a line break also ends a sentence (section 6.15); a language change inside a sentence gives separate `result.say` events with one `sentence_id`.
7. Tags are never shown or stored.
8. Violations are counted and logged without text.
9. Streaming parsing gives the same result as parsing the complete answer; a unit test checks this on saved answers to the 24-request tag set. On live models the 24-request tag set checks the tag rules and the 16 recognition-error requests check LLM-14 (a) (ARC-15).

### 5.5 Main screen and settings pages

HTTP resources (indicative). A click on the tray icon and the tray menu open the main screen; the tray menu and the main screen open the settings pages (RUN-12, FRS-14).

| Page | Resources | Content |
|---|---|---|
| All | `GET /api/state`, WebSocket `/ws`, `POST /api/cancel` | State, event stream, hard stop (`by: ui`) |
| Main screen (`/`, home page) | `/api/history`, `/api/tasks`, `/api/listening`, `/api/audio/status`; WebSocket `level` messages | Status indicator from `app.state` (the RUN-1 states); the input and output device labels (`InputAdmin.device()`, `OutputAdmin.device()`), each noting "Windows default" in that mode, the output label with a warning while a chosen device is missing; the live input level indicator, about 10 updates a second while the page is open (section 6.12); pause and resume listening (`InputAdmin.set_paused`); Stop (`POST /api/cancel`); "Running tasks" from `task.state` and `CommandsAdmin.tasks`, each with its command title, start time, latest output and a Stop button (`CommandsAdmin.stop_task`); the history chat (section 4.5): pages of messages, Copy, delete a message (a request with its answer, or the answer only), Clear all, new dialogue, search, export; a link to Settings; the text box of ARC-9 once implemented. Before the wizard is done it shows `not_configured` with a link to the wizard |
| Setup wizard (`/wizard`) | `/api/wizard` | Progress and steps by pipeline capabilities. The wizard is the settings page in a fixed order of steps, so every step is the same as its settings page (FRS-11); the spoken check follows a request's stages from the event stream (codes only, no text). Progress in `wizard.json`; the main screen offers to resume an unfinished wizard |
| General | `/api/locales`, `/api/autostart` | Interface language and strings; autostart read from Windows, with the reason for "off" |
| Audio | `/api/audio/devices`, `/status`, `/echo`, `/other_apps`; WebSocket `level` messages | Input devices plus "automatic", raw level meter, capture mode, Bluetooth warning; output devices plus "Windows default output device", with a warning while the chosen one is missing (FRS-3, D31); echo canceller switch, state and delay; other apps' sound during a request (mode, duck level) and its last error (RUN-13) |
| Wake phrase | `/api/wake/samples` | Record, list, delete samples; control check; phrase text |
| Languages | `/api/languages`, `/api/profile` | Languages with "not verified"; profile; adding and removing languages; voice per script for unmarked text (LNG-13) |
| Components | `/api/components`, `/api/downloads` | Catalog, states, downloads, manual installation, models folder |
| LLM | `/api/providers/llm`, `/api/llm/*` | Provider, address, token, status, models, verified-model list (LLM-9), test, read-only service prompt, hint switch (LLM-12) |
| Commands | `/api/commands`, `/api/templates`, `/api/scripts`, `/api/builtin/restore` | Commands with counts; edit (data language, mode and length limit, answer language, per-script voice defaults for `llm.*` commands; for `script.run`: run mode, `if_running`, background time limit); phrase check; voice and text tests; Translate wizard; script registry; restore built-ins |
| Responses and cues | `/api/responses`, `/api/cues` | Texts per output language, restore, preview, replace by a cue, mode; per cue: switch (not for the shared response cue), sound (shipped or user WAV), preview; common cue volume |
| Hotkeys | `/api/hotkeys` | Change, restore defaults; a refused combination is reported and the previous binding stays |
| History (settings section) | `/api/history/settings` | "Keep history", "Save history to disk", the exchange limit (lowered below the stored number only after the two-step confirmation), the unencrypted-storage notice; the history itself is on the main screen |
| Log | `/api/logs` | Log without audio or history text |
| System check | `/api/system`, `/api/diagnostics/export` | System check; diagnostic package without audio, request text or history (NFR-6) |
| About | `/api/about` | Licences, speexdsp text, voice `MODEL_CARD` files |

Server details: `127.0.0.1` only, port 47391 or the next free one of the following 20, bound exclusively so no other program can take the same port; the standard library's HTTP server with a minimal WebSocket (text messages, ping, close; masked client frames only). The session token is created at each start: the pages read it from the URL fragment, send it in the `X-Tamakamo-Token` header and, for `/ws`, as the subprotocol `token.<token>` next to `tamakamo`, because a browser cannot set WebSocket headers. Only the interface strings (`GET /api/locales`) answer without it, so a page opened without the token can still say where to open it from. A second start never reads the token: it asks the running instance's tray window to open the main screen (RUN-5). Two-step operations answer 409 with the effect and a confirmation id bound to that operation, valid once for two minutes; the page repeats the call with the id in `X-Tamakamo-Confirm`.

Wake samples and the control check run in the pipeline's own audio loop while it is idle and the app is not speaking. A take is the raw microphone from 0.5 s before Record until 0.6 s after speech ends (up to 6 s to begin); it is trimmed by loudness against its own background with 0.35 s margins and needs 0.5–3 s of speech, neither too quiet nor clipped (the prototype's rules); no intake opens meanwhile and the detectors are reset afterwards, so the phrase just spoken cannot trigger. The control check feeds the detectors for its duration without opening an intake and counts triggers less than a second apart as one repetition. A saved sample is loaded by `dtw` at once; the confirmation sound plays through the app's player.

The main screen is optional: closing it changes nothing, and when opened again it rereads `GET /api/state` and reconnects the WebSocket. The pages never play sound: previews are played by the app's player on the output device, so the echo canceller can subtract them. The pages get the input level only as a number, never audio. Dangerous operations (script registration, provider address change, online consent, text or audio in the log, deleting a history message, clearing history, lowering the history limit below the stored number) take two steps: the server describes the effect and acts only on a repeated, confirmed call (SEC-4).

## 6. Key flows

The flows give the sequence; event fields and ordering rules are in section 5.

### 6.1 Installation and first run

1. The user (A3) downloads the installer and its SHA-256 file from GitHub Releases and runs it. The installer checks for Windows 11 x64 and free space (other versions get a "not tested" warning) and installs, for the current user, without administrator rights or network, the app, the embedded interpreter, the engine libraries and the speexdsp DLL (INS-1, INS-2, INS-3, INS-8). It creates a shortcut and an uninstall entry with three checkboxes (INS-6).
2. On first start `app` finds no `wizard.json` and opens the setup wizard in the default browser (FRS-1).
3. Wizard steps (every step is available later in settings, FRS-11):

| Step | Content |
|---|---|
| `interface` | Interface language (default: Windows language if en or ru, else en) |
| `system` | System check (FRS-2); only a missing microphone or lack of disk space blocks |
| `audio` | Microphone: devices with "automatic", level meter, "say something" check, all on the raw microphone; output device: "Windows default output device" or a chosen device (FRS-3, D31) |
| `languages` | Command, data and output languages; missing text sets are reported (FRS-4) |
| `components` | Models folder (`components.models_dir`; Latin-only path, another folder proposed otherwise; INS-4, INS-5); selection, final list, confirmation, download (FRS-5, section 6.2) |
| `llm` | LM Studio state: not found, server off or available (LLM-2); model; test (LLM-4); FRS-6. Skippable; LLM commands are then "unavailable" (FRS-13) |
| `wake` | Always shown in v1 (FRS-7). Proposes "Hey Tamakamo"; another phrase works with `dtw` only, because `sherpa_kws` is configured only for "Hey Tamakamo" (with and without the initial "h", stress on "KA"; A6). 3–4 samples from the raw microphone; a control check shows the trigger count without blocking |
| `commands` | The five built-in commands and at least one LLM command, for example through the Translate wizard (FRS-8) |
| `check` | "Echo" first, then an LLM request; a failure names its stage (FRS-9) |
| `finish` | Autostart offer, tray icon, main screen, hotkeys, cues, hints (including that other apps' sound is lowered during a request, RUN-13), the unencrypted-history notice with the "Save history to disk" switch (FRS-10) |

4. Early in start-up `app` calls `OtherAudio.recover()`, which restores volumes left lowered by a crash (section 6.14). Until the minimum (microphone, command recogniser, VAD, wake detector) is installed, `input` does not start and the app shows what is missing (FRS-12). Then `app` creates the providers, starts the modules and passes `PlaybackReference` to `input`; `EchoStage` loads the stored offset; a canceller that fails to load does not stop start-up; `history` loads its exchanges.

### 6.2 Component download

1. **Set.** From the language profile, the `requires_components` of the selected providers and the system check: a grammar-capable command recogniser, a data recogniser covering the data languages, a voice per output language, VAD and wake models, and `gpu_runtime` in GPU mode (LNG-4).
2. **Choice, then confirmation** (DL-2). The user picks models and voices with size, licence class and sample; the data recogniser is proposed from the system check. Marked licence classes are not offered by default; `gpu_runtime` and `kws-zh-en` need a separate confirmation. The video memory estimate warns when the LLM and the data recogniser do not fit (DL-11). Free space is checked first (DL-5). Nothing downloads before "Download".
3. **Download.** `Downloader` writes `*.part` files and a `*.part.json` record, resumes after a break or restart by requesting the original URL again, and tries the next source on error (DL-3, DL-9, DL-10). Other wizard steps stay available.
4. **Install.** Size and SHA-256 per file (DL-4); unpacking into a temporary folder inside the models folder, refusing paths outside it; rename into the component folder; `installed.json` entry. No downloaded code runs except catalog libraries (SEC-6). A failure removes partial files.
5. **GPU acceleration** (DL-8, D14). `gpu_runtime` provides `cublas64_12.dll` and `cublasLt64_12.dll` (from `nvidia-cublas-cu12` 12.9.2.10), loaded with `ctypes.WinDLL` by full path before `import ctranslate2`; `PATH` is not changed. The probe entry point belongs to the `faster_whisper` provider and runs as a child process through `ProcessRunner`; `input` starts it as soon as `gpu_runtime` is installed and whenever the ctranslate2, cuBLAS or driver version differs from the stored result, before the data recogniser is loaded in GPU mode; until the probe succeeds the data recogniser runs on the CPU, and the probe's progress is shown (DL-8). It recognises a short synthetic clip shipped with the app. `components` stores the result in `installed.json`.
6. **Manual and offline installation** (DL-14, INS-10) passes the same checks.

### 6.3 Translate wizard

The user picks source language A and target language B (default: the command language), optionally the reverse direction (CMD-6). Phrases come from the command language's templates and language-name forms (LNG-8); `PhraseChecker` checks each word against the recogniser vocabulary, offers alternative forms, or the user types the phrase; LLM suggestions pass the same checks (LNG-11). The CMD-3 rules and CMD-1 limits apply. Without a data recogniser for A or a voice for B the command is saved "not ready" with a download offer (CMD-7). Translation parameters and the editable prompt template follow CMD-8; the recognition hint is off. When A and B use different scripts, the wizard sets `output.script_voices` of the command to A for A's script (and of the reverse command to B for B's script), so an original quoted without tags keeps its own voice (LNG-13); between two languages of one script only tags help (LNG-7). Saving publishes `commands.changed`; the pipeline reloads phrases and rebuilds the recogniser while the Vosk model stays loaded. The voice test (CMD-4) shows heard text, chosen command, confidence and similarity without running anything.

### 6.4 Request from wake phrase to speech

1. **Input** (section 6.5). The pipeline detects the wake phrase, finds the command, follows its data mode and recognises the data in the command's data language off the audio thread with a timeout. Every intake ends with exactly one `request.received`. From the wake phrase until the request ends, `app` ducks or pauses other apps' sound (section 6.14). The text source (ARC-9) issues the same `Request` without audio and neither pauses output nor ducks.
2. **Dispatcher.** `aborted`: nothing runs or is recorded; only `output.resume`. Otherwise, before any replacement: readiness (`not_ready`), data (`no_data`, `recognition_failed`), the type's `precheck` (`busy` only with `if_running: refuse`, `no_previous`, `context_too_long`); then `HistoryStore.begin` (not for `busy`). A refusal closes the entry as `error` and leaves the unfinished answer untouched: the response plays, then `output.resume`. Accepted: `request.replaced` (if there is an unfinished answer), `request.stage {working, speak}`, `output.resume`, action start through the registry (ARC-16, ARC-17).
3. **LLM.** An `llm.*` action builds `LlmRequest`; the service runs one request at a time (LLM-7), applies the online rules, adds the service prompt, trims history (section 5.4) and calls `lmstudio` with `store:false` and reasoning off by default (LLM-6). At start and on a model change `llm` calls `ensure_ready`, which loads the model with an explicit context length and warms it up (LLM-5); if the model was unloaded meanwhile, the next request loads it again first (section 10).
4. **Result.** Per sentence, before generation ends (RUN-8): `result.say`, `result.show`, finally `result.done`. Echo, repeat and script output use the same path; `HistoryStore.update` adds segments and `complete`.
5. **Output.** The router follows the command's `output`. The speech sink cleans each sentence for speech (section 6.15) and synthesises sentences in order with the voice of each segment's language; one player plays all app sound and feeds `PlaybackReference`. Detectors keep listening (RUN-4).
6. **Completion.** After `result.done` or `result.error` plus `speech.done` (replaced or muted requests: without waiting for output) the tracker calls `finish`; `request.finished` follows exactly once. A background script's request finishes once its process has started; its history entry stays open until the task ends (section 6.6).

### 6.5 Voice intake pipeline

The v1 pipeline `phrase_command_data`; constants are defaults, tuned on live voice at stage 5. The user may say wake phrase, command phrase and data in one breath. Only the wake phrase is detected continuously, without speech recognition; the command comes from a closed list with a grammar; the data is recognised once, in the language the command declares.

| Stage | Engine | Output |
|---|---|---|
| Wake | `dtw` matching against the user's samples (primary); `sherpa_kws` keyword spotting (fallback) | Trigger moment |
| Command | Small streaming Vosk model with a grammar, on ring audio from before the trigger | Command id, end of its last word |
| Data | Recording until silence (Silero VAD) or the data length limit, then the data recogniser in the data language, one pass | Text, `evidence` |

- **Ring.** The microphone writes into a ring buffer of about 3 s. The command recogniser starts 0.7 s before the trigger (pre-roll, at least the detector latency).
- **Wake detectors.** Any active detector opens the command window; the whole phrase must trigger, not "Hey" alone. Before samples exist only `sherpa_kws` triggers. The command stage is the only confirmation of a trigger. During the command window (default 4 s) and about 1.5 s after it, a new wake phrase opens nothing. Default `dtw` threshold 0.08. The same detectors listen during playback; stage 5 may limit this to `dtw`.
- **Command decision.** Never on a partial result, because Vosk shows the whole phrase before its last word ends and the tail would leak into the data. The pipeline waits until the phrase has stayed in the partial result for about 0.5 s, other words follow, or Vosk marks an endpoint, then takes the final result with word times; the last word must have ended before the end of the audio heard so far. The CMD-24 guard applies. No command within the window ends the intake with an empty `command_id`.
- **Boundary:** the end of the command's last word as reported by the recogniser, not a VAD pause.
- **Data evidence.** The command's own tail resembles the start of data, so data must be proven. Hard (`evidence: vad`): speech after a pause of at least 0.2 s, or continuing speech whose last block louder than 1.5 × background ends more than 0.8 s after the command; the recording closes after 1 s of VAD silence. Weak (`evidence: level`): at least 0.09 s louder than 1.5 × background, later than 0.1 s after the command, inside a VAD speech zone; breath, echo or app sound can cause it, so the recording closes only at the end of the data wait, and an empty recognition result means no data. Data wait: 4 s after the command decision. The rules assume 32 ms blocks; blocks over about 100 ms need re-validation.
- **Data length limit** (CMD-25, D29). Whatever the evidence, the recording closes at the command's data length limit (`PhraseEntry`, else `data_max_seconds`, default 30 s), counted from the command decision, so background speech such as a TV cannot keep it open. Then capture closes as at any end of data: `processing` with the `intake_closed` cue, and the data captured so far is recognised in one pass and becomes the request's data. The log marks the recording as closed by the limit.
- **Input states:** `idle` → `command_window` → `recording` (command found) → `processing` (capture closed; `intake_closed` cue; data recognition) → `idle`, not before `request.received`. With data mode `none`, `processing` follows the command directly; an intake without a command or an aborted one returns to `idle` directly.
- **Cues.** The pipeline never plays cues; `output` plays them on `input.state` and responses (section 4.6).

### 6.6 Running a script

`script.run` follows the execution contract. It verifies the file checksum (CMD-15), starts the process through `ProcessRunner` (stage `script`), passes the data on standard input or in an environment variable and reads the output line by line (CMD-12, CMD-13). A time limit kills the process tree (`script_timeout`); a non-zero exit gives `script_failed`. Sound the script plays itself is not subtracted; during a request it is ducked or paused like any other app's sound (section 6.14). The exchange is recorded; it is never context of other LLM commands, but "explain more" may explain it (HIS-4, section 6.9). The script runner in `commands` keeps at most one process per registered script (D28).

**Run modes** (CMD-26), from the command's `action.params`:

| Aspect | `run: foreground` (default) | `run: background` |
|---|---|---|
| Request | Lasts until the script ends | `working {speak: false}`; the action reports `done` once the process has started, and `request.finished` follows; the `intake_closed` cue is the only feedback |
| Output | `say`: each line a `result.say` in the script's `output_language`; `show`: a `result.show`; `ignore`: dropped | `say` and `show`: a `result.show` with the `task_id`, never spoken; `ignore`: dropped |
| Time limit | The registered `timeout_s` | The command's own `timeout_s`; none by default |
| A new command | Mutes it (below) | No effect: a background task is not an unfinished answer |
| "Stop", manual Stop | Kill the process tree | No effect |
| Exit | Kills the process tree | Kills the process tree, after the exit confirmation |
| Main screen | Its output is the answer of its request in the history chat | Listed under "Running tasks" with a Stop button; marked "running" in the history chat |
| Errors | `script_failed`, `script_timeout` as the request's answer; deferred if muted | Deferred `script_failed`, `script_timeout` |
| History | One exchange, closed with the request; a muted one when the script ends | Opens at the start with `background: true`, closes when the task ends (section 4.5) |

- **Replacement** mutes a running foreground script: its lines are no longer spoken; display, history and the time limit continue. A script that already reported `done` or `error` is not muted; its sounding lines are replaced like any answer.
- **Stop** ("stop", manual Stop) kills all running foreground script trees, muted ones included; their entries are `interrupted` at `script`, without an error. Background tasks keep running; deferred errors already waiting, theirs included, are discarded.
- **Background tasks.** After the start `RequestTracker` keeps the task under its `task_id` (the request id of its start) and publishes `task.state {running}`. Its shown lines go to its history entry (at most the last 100 lines) and to "Running tasks" (`CommandsAdmin.tasks` keeps the latest lines); their text reaches the log only with `privacy.log_text` (SEC-3). The task ends by itself, by its Stop button (`CommandsAdmin.stop_task`: the tree is killed and the entry closes `interrupted` at `script`, with no response and no error), by a restart, by its own time limit, or at exit. `task.state` then reports the end.
- **Exit.** While background tasks run, `app` first calls `Tray.confirm` with their command titles; only on confirmation does it publish `request.cancel {all, by: exit}`, which ends the tasks too. The Job object ends any remaining process when the app's process ends (crash, sign-out), so no task outlives the app.
- **Deferred errors** (CMD-13) of muted scripts and background tasks come as `result.say {standard, deferred: true}`. They sound after the unfinished answer and any open intake, or at once if there are none; an unspoken answer does not delay them; "stop" discards them. The history chat shows the error with the command title. For the speech sink an unfinished answer is a request with `working {speak: true}` and no `request.finished`, so `commands` publishes the new `working` before `output.resume` and before the replaced request's `request.finished`.
- **Already running** (`if_running`). `precheck` checks whether the registered script runs: in the foreground, muted or not, or as a background task. Only a second start of the same registered script is checked; other commands always run while a script runs. `refuse` (default): `busy`; nothing is replaced or recorded, and the running instance continues. `restart`: `precheck` passes; after replacement the action kills the running instance's tree, waits for it to end and starts the new one; the old entry closes `interrupted` at `script`, without an error or a deferred error. Two instances of one registered script never run at once.

### 6.7 Changing the command language

The command language is chosen among the catalog languages with a grammar-capable recogniser; missing components are downloaded (section 6.2). `input` recreates the command recogniser; `commands.changed` makes `PhraseBook` serve the new language's phrases, and CMD-24 uses that language's trap words. Built-in commands get the shipped phrases at once; other commands without phrases become "not ready" (`no_phrases`) with an offer to add phrases, which are checked and confirmed. Nothing is translated or moved silently; old phrases stay under the old language key (LNG-9). Adding a data or output language offers its downloads; removing one lists the commands that use it and offers to disable or delete them (LNG-5). Standard responses follow the primary output language (RSP-2).

### 6.8 Adding a provider or pipeline

The developer implements the port of the kind, publishes a descriptor (section 5.3), puts the package under `providers/` in the matching module and registers it in `app` (ARC-13). The kind's contract test suite must pass (ARC-15); test providers check the boundary (ARC-6, AC-11). The wizard and settings render it from the descriptor; secrets go to the credential store; an online provider needs consent. Other modules do not change. A built-in action type is added the same way through the type registry (ARC-16). Example (not planned): a push-to-talk pipeline declares neither `wake_samples` nor `closed_command_list`, so the wizard skips those steps, and it emits the same `Request`.

### 6.9 Built-in commands

The wizard creates the five built-in commands (section 4.4) from `builtin\<lang>.yaml` (CMD-17). Single-word phrases are accepted by mistake far more often; the strict CMD-24 threshold applies and the Commands page shows the risk.

- **Echo** (CMD-18) speaks and shows the data in the data language; no LLM. **Question** (CMD-19) follows section 6.4.
- **Repeat** (CMD-20, HIS-6), never with the LLM. During a sounding answer the answer restarts from its first sentence and stays current; generation and scripts continue; the text comes from memory whatever the history settings; the tracker publishes `output.resume {rewind}` and records the "repeat" as `done` without answer text, with `repeats` naming the sounding answer's entry if it has one. Otherwise `precheck` selects `HistoryStore.last_answer()` once, excluding the request it would replace: none gives `no_previous` with nothing replaced; else the request in preparation is replaced and the stored segments are spoken in their stored languages with the current voices; LNG-13 is not applied again; the entry records `repeats`.
- **Explain more** (CMD-21, HIS-4). Data is optional. It sends one previous exchange of any command, with the user's data if any, and the LLM decides what the user wants. **During a sounding answer** of any command (an LLM answer, a translation, echo, a foreground script's spoken lines) that exchange is used: the tracker holds its command title, data and the text received so far, whatever the history settings and the command's `history.record`; a sounding "repeat" counts as the exchange it repeated. The answer is then replaced: its LLM request closed, a foreground script muted. **Otherwise** `precheck` calls `HistoryStore.explain_source()` once, excluding the request it would replace: the latest exchange with answer text after the "New dialogue" boundary, of any command. Exchanges without answer text (an error with only a standard response, "stop", a deleted answer) and background tasks are skipped; an incomplete answer is used with the text it has; a "repeat" counts as the exchange it repeated (`repeats`). After "echo" it therefore explains the echo answer. None gives `no_previous` with no replacement and no LLM call. With a history depth N above 1, the N − 1 latest `llm.*` context exchanges older than it come first (`ActionContext.history(N − 1, before)`), as for other commands (HIS-5). These are the only cases where an incomplete answer or another command's answer reaches the LLM.

  The instruction is the English template, `prompts.explain` without data and `prompts.explain_with_data` with it, with an explicit answer language: the user said "explain more" about the previous answer and may have added a request; the LLM decides what is wanted. The per-script defaults (LNG-13) are those of the `explain` command, else those of the explained exchange's command (by `command_id`, if it still exists), so a translation's source voice carries over. An exchange of the built-in question is sent as the previous question and answer; its user turn is its data text or, without data, the command phrase. Another `llm.*` exchange (a translation, an own LLM command) is sent as the previous request with its command title before the data, so the model knows what was asked: a translation's data alone reads as a question. For LM Studio the request field `input` is:

```text
Previous question: <data text or command phrase>              (the built-in question)
Previous request: <command title>: <data text>                (another llm.* command; without data the title alone)
Previous answer: <answer text>
New request: <prompts.explain or prompts.explain_with_data, filled in>
```

The explain templates say that the user's words are about the content of the previous answer, not about the assistant or the app, unless they say so, and that after a translation they ask about the translation: its meaning, the choice of words or the grammar. The example dialogues of the service prompt (LNG-7) are labelled as made-up example requests and replies outside the conversation: as "User:"/"Assistant:" lines a model took them for earlier turns.

  An exchange of another command is sent in a neutral form: the user's request (the command `title` and its data text) and the assistant's answer (its text). Its first two lines are then:

```text
User's request: <command title>: <data text>       (without data: the title alone)
Assistant's answer: <answer text>
```

- **New dialogue** (HIS-8): `new_dialog()` sets a boundary; earlier exchanges are no longer context.

### 6.10 Output pause, replacement and stop

`input`, the `RequestTracker` and `output` implement this together (D17, D18). There is no queue: an accepted command replaces the previous one (CMD-23, A12). "Unfinished answer" and "sounding answer" are defined in the requirements.

**Wake detection during output** (RUN-4). The wake detector listens also while the app speaks, except during the listening pause, while the microphone is unavailable, during an open intake and about 1.5 s after the command window, and on masked sentences. There is no deaf period after an answer. During playback the detectors hear the echo-cancelled signal.

**Output pause.** On `input.state {command_window}` output pauses the voice at once, also before any sound: until the intake ends only the cues of section 4.6 and the intake response may sound, while LLM, synthesis and scripts continue. A response or cue sounding at that moment is cut for good. `output.resume` restarts playback from the start of the interrupted sentence, or with `rewind` from the first sentence of the named answer.

**How an intake ends** (CMD-23):

| End of intake | Unfinished answer | Events after `request.received` |
|---|---|---|
| Command accepted (recognised, ready, required data present, precheck passed) | Replaced: unplayed sound and pending error responses dropped (deferred script errors excepted), LLM request closed, running foreground script muted | `request.replaced`, `request.stage {working}`, `output.resume`, action start |
| "Stop" | Everything interrupted | `request.cancel {all, by: voice}`, `result.say {standard: stopped}`, `output.resume` |
| "Repeat" during a sounding answer | Restarts from its first sentence | `output.resume {rewind}`, `request.finished` of "repeat" |
| No command | Resumes from the interrupted sentence; `not_recognized` first if speech was heard after the sound stopped | The response, if any; `output.resume` |
| Command cannot run (`not_ready`, `no_data`, `recognition_failed`, `busy`, `no_previous`, `context_too_long`) | The response plays, then the answer resumes or its preparation continues | `result.say {standard}`, `output.resume` |
| Aborted: listening pause, microphone lost or busy, sleep, internal error | Nothing said or recorded, no cue; the answer resumes | `output.resume` |
| Aborted by manual Stop or exit | Everything interrupted; after manual Stop the `stopped` response follows (none on exit) | `request.cancel {all}` first, `result.say {standard: stopped}` (not on exit), then `output.resume` |

Errors after a replacement never bring the old answer back. Text commands replace by the same rules. Without an unfinished answer, responses are given as usual, including `not_recognized` after the wake phrase and silence.

**Stop** (CMD-16, CMD-22). Sources: voice "stop" (`stops_all`: the tracker publishes `request.cancel {all, by: voice}` instead of replacing); the Stop hotkey and tray Stop (`by: key`; they also abort an open intake and need neither microphone nor wake phrase); the main screen's Stop (`by: ui`, the same); exit (`by: exit`, no response). Everything stops at any stage: sound, synthesis, the LLM request (the model stays loaded), all foreground scripts including muted ones (no error reported), deferred responses. Background tasks keep running (CMD-26); exit, after its confirmation, ends them too, and a task's own Stop button ends one (section 6.6). Interrupted entries close with the stage reached; then, except on exit, `result.say {standard: stopped}` follows even if nothing was running; the "stop" request is recorded as `done`.

| Stage | Replacement | "Stop" | History entry |
|---|---|---|---|
| `working` | Withdrawn before any service call | Same | `interrupted`, `working` |
| `llm` | LLM request closed | Same | `interrupted`, `llm`; neither context nor "repeat"; "explain more" explains it if it has answer text (section 4.5) |
| `script` | Foreground script muted, keeps running | Foreground process tree killed; background tasks continue | Replacement: closed when the script ends; "stop": `interrupted`, `script` |
| `synthesis` | Synthesis queue cleared; open LLM stream closed | Same | `interrupted`, `synthesis`; with `complete: true`: context, "repeat" only after "stop" |
| `playback` | Playback stopped; open LLM stream closed | Same | `interrupted`, `playback`; with `complete: true`: context and "repeat" |

**Did the user speak** (only for `not_recognized` with an unfinished answer). The continuous VAD holds "speech" through the echo after the stop, so a separate VAD, reset per intake, gets only audio from `until` + about 0.25 s, or everything after the trigger if nothing sounded. Its result is `speech_after_pause`.

**No self-trigger** (RUN-10). Triggers are ignored while a sentence containing `wake.phrase` or the name "Tamakamo" in any script (Cyrillic «Тамакамо» included) plays, plus a tail covering output, echo canceller (`lag`) and detector latency. Responses never contain the wake phrase; a custom phrase is protected only if its text is given. After two consecutive pauses without a command on one sentence, triggers are ignored until that sentence ends; manual Stop still works. A pause without a command is one ended by `output.resume` without `rewind`, `request.replaced` or `request.cancel`; output counts them per `sentence_id`, publishes `wake_masked`, and the log counts them.

### 6.11 Microphone and output device: shared access and recovery

1. **Device.** `audio.input_device` is `auto` (the Windows default, followed) or a full WASAPI endpoint name, never `device=None` (MME truncates names to 31 characters). The wizard warns about Bluetooth headsets and the separate "communications" device of messengers (FRS-3).
2. **Output device** (FRS-3, D31). `audio.output_device` is `auto` (the Windows default output device, followed) or a full WASAPI endpoint name, also never `device=None`. The player in `output` plays all app sound on it in shared mode: answers, responses, cues, voice samples and previews, wizard sounds. A chosen device that is not listed at start or disappears: the player plays to the Windows default output device meanwhile, `OutputAdmin.device()` reports `missing`, and the main screen and the Audio page show a warning; the tray icon and the application state do not change. When the device is listed again, the re-initialisation reopens the player on it (section 5.2). A new choice on the Audio page reopens only the player. Sound in progress continues on the reopened device after the gap. Every switch is an output device change for the echo canceller (section 6.13) and for ducking (section 6.14).
3. **Opening** (D10, RUN-9). Capture in shared mode, never exclusive; category not "communications"; 16 kHz with automatic conversion. The callback only writes into the ring. The capture mode is shown and never changes silently; thresholds never assume an absolute level without adaptation.
4. **Watchdog.** A break is `stream.active == False` or no block for about 600 ms outside a pause. "Invalid device" (-9996) names no cause, so the class comes from state: is the device listed, is access allowed, do blocks with sound arrive. An open intake ends with `aborted: mic`; a paused answer resumes. A reopen or lost blocks reset the echo canceller.
5. **Failure classes** (RUN-6). Microphone gone or changed: message, recoverable `error`, reopen (in `auto` the new default), through `AudioHost` if PortAudio must be re-initialised. Held exclusively by another app (most likely the user is in a call): "microphone busy" without any sound, neither a response nor a cue; `app.state` shows it on the tray icon and the main screen, the log records the busy period, an open intake ends with `aborted: mic`; reopen after 0.25, 0.5, 1 and 2 s, then every 2 s, resume by itself. Silence (permission revoked, microphone muted): "no signal" with a hint.
6. **Sleep.** `power.state {suspend}` aborts an open intake; `resume` reopens the device at once and resets the canceller.
7. **Calls and games.** Remote speech can trigger the wake phrase; the listening pause must be quick and visible. The Windows microphone indicator stays on while the stream is open; "Microphone and other apps" explains this (REL-9).

### 6.12 Autostart, main screen, settings pages and hotkeys

**Autostart** (INS-9, D25). Offered at the end of the wizard, enabled only with consent, later switched on the General page. `Autostart` writes the user's `Run` value; each page opening reads it and the `StartupApproved\Run` flag. No value: "off" with the reason; disabled by Windows: "off" with the reason and a link to `ms-settings:startupapps`. The app never re-enables autostart silently.

**Main screen and settings pages.** A click on the tray icon and the menu item "Main screen" open the main screen (RUN-12); the menu item "Settings" and the main screen's link open the settings pages; a second start (RUN-5) opens the main screen of the running instance. `platform` opens the running instance's address (the next free port if the default is taken) with the session token in the URL fragment; the page sends it in a header (SEC-4). An interface language change reloads the page strings and the tray menu without restart (LNG-10).

**Devices and input level** (RUN-12, FRS-3). The main screen and the Audio page show the input and output device labels from `InputAdmin.device()` and `OutputAdmin.device()`: the full endpoint name in use, "Windows default" when the setting is `auto`, and for the output a warning while a chosen device is missing (the Windows default then plays). `ui` rereads both on `audio.devices_changed`, `settings.changed` and `input.state` and pushes a change over the WebSocket. The level indicator shows the raw-microphone level, the same value as the Audio page meter: while a page that shows it is open, the page subscribes over the WebSocket, and `ui` reads `InputAdmin.level()` about 10 times a second and sends it as a `level` message; a hidden page unsubscribes, and with no subscriber nothing is read or sent. `level()` is `None` during a listening pause and while the microphone is `lost` or `busy` (no open stream); the indicator is then idle. With `no_signal` the stream stays open and the indicator shows the low level, so the user sees when the signal returns. Privacy: only that number leaves `input`; no audio reaches `ui` or the page, and level messages are not logged.

**Hotkeys** (FRS-15). At start `Hotkeys` registers the combinations from `hotkeys`. The Hotkeys page registers a new combination through `Hotkeys` before saving it: a combination Windows refuses is reported and not saved, and the previous binding stays. A saved combination refused at start (for example, taken by another program meanwhile) stays inactive and is shown as such on the page until changed; a hand-edited value is applied on `settings.changed` by the same rule. A pressed hotkey becomes `platform.command`.

### 6.13 Echo cancellation

Everything the app plays itself is subtracted from the microphone signal before wake detectors and recognisers hear it (RUN-11, D11); other programs' sound, including sound played by scripts, is not. During a request other apps' sound is ducked or paused instead (section 6.14). The echo canceller is unrelated to the "echo" command.

**Signal path.** All app sound goes through one player to the output device (`audio.output_device`: the Windows default output device, followed, or the chosen device, with the Windows default while it is missing; section 6.11); the player passes every block to the `PlaybackReference` subscriber (16 kHz mono, after the app volume). `EchoStage` places the reference on the microphone sample axis and calls the canceller in frames (`speex`: 160 samples, 10 ms). `speex` wraps the project-built speexdsp 1.2.1 (floating point) with the sample rate set explicitly to 16000 (otherwise the library assumes 8000 and cuts the low band), a 200 ms filter (a constant) and the speex preprocessing defaults (noise −15 dB, echo −40 dB, echo during speech −15 dB). Outputs: the linear filter output for the recognisers; the preprocessed output for detectors and VAD. The pipeline reads `AudioFrame` and keeps the RUN-10 mask for `lag` after output lifts it.

**Reference placement.** No calibration step; all placement logic is in `EchoStage`.
- The reference is placed at "playback start + offset": the start is `AudioSource.now()` when the device takes the first block; the offset is stored per microphone/output pair, 0 at first. The pair names the devices actually in use, so the Windows default used while a chosen output device is missing has its own offset. Within a playback the blocks follow without gaps; placement renews with every playback (so clock drift does not accumulate), not more often (start-mark jitter would shift the reference under an adapted filter). `stopped` cuts it at the samples the device will actually play.
- With the 200 ms filter, a lead (echo delay − offset) of about 20 to 120 ms works; a reference later than the echo loses most of the benefit.
- `EchoStage` estimates the echo delay E in the background by cross-correlating the raw microphone with the reference over the first 2 s of a playback (search up to 1 s); shorter playbacks are skipped. An estimate counts only with a clear peak and agreeing playbacks; defaults, tuned at stage 5: peak-to-median ratio ≥ 20 and three playbacks within ±15 ms.
- The offset changes only when E − offset leaves 20–120 ms; it becomes E − 60 ms. It is never negative: if E < 60 ms, the offset is 0 and a silence pad of the shortfall plays before the sound (returned by `started`). New values apply from the next playback; a pad change discards collected estimates. With nothing to estimate from (headphones, low volume) the offset stays.
- A more precise placement (for example with device timestamps) is a later improvement, outside v1. Known limitation (RUN-11): barge-in is less reliable in roughly the first 0.5 s of an answer, at the start of the first answer after start-up and on a new device pair; manual Stop is the fallback, and the user can repeat the request.

| When | `detect`: wake detectors, VAD | `speech`: command and data recognisers |
|---|---|---|
| Reference empty for about 0.5 s | Raw microphone | Raw microphone |
| Reference playing, and about 0.5 s after it | Preprocessed output | Linear output |
| Canceller `none` or failed | Raw microphone | Raw microphone |

During an open intake `detect` keeps the source it had at the trigger, so the background under VAD and the data threshold does not jump. While the canceller runs, the raw microphone is delayed by the same `lag`, so switches are sample-continuous; the canceller runs continuously and keeps its filter between playbacks. The pipeline keeps two rings, `detect` and `speech`. By default (as in the table) VAD and the level-based data evidence read `detect`, and the command and data recognisers read `speech`; stage 5 may change this assignment without a contract change. Level meter, "no signal", samples, microphone check and diagnostic recording always use `raw`.

**Reset.** The filter is reset on a microphone or output device change, a stream reopen, resume from sleep and lost blocks (`AudioSource.breaks`); the playback in progress is then no longer referenced, and subtraction resumes with the next one. Output device changes include a followed Windows default change, a new choice on the Audio page, and the switch to the Windows default while a chosen device is missing and back. A change of the device list or of a default device re-initialises PortAudio and reopens both streams; a new choice reopens only the stream concerned (section 5.2).

**Failures.** A missing library or a processing error: the app listens on the raw microphone, logs the cause and shows the state on the Audio and System check pages; the tray does not show "error"; nothing is blocked; a retry happens at the next start or settings change. A crash inside the DLL cannot be caught and ends the process (accepted risk, NFR-5).

**Per output device.** The canceller runs only where there is an echo. `audio.echo_canceller` is the switch for all devices; `audio.echo_devices` holds the user's `on` or `off` for a device; without an entry the form factor Windows reports decides (`AudioHost.output_form`): off for headphones and headsets, on otherwise, Bluetooth speakers and monitors included. `app` applies this when the player moves to another device (a change of the Windows default included) and when the settings change, by giving `EchoStage` a canceller or none.

**Setting, log, diagnostics.** `audio.echo_canceller` (`speex` or `none`) is the checkbox "Subtract the app's own sound from the microphone", with the choice for the output in use below it, the state and the measured delay. The log records state, errors, delay estimates, offset changes and resets, without audio. Diagnostic recording (SEC-2) saves the raw microphone and the placed reference with reset marks; "Delete all" removes them.

### 6.14 Other apps' sound during a request

`app` drives `OtherAudio` in `platform` (RUN-13, D30). Setting `audio.other_apps`: `mode` is `none`, `duck` (default) or `pause`; `duck_level` is the share of their volume that other apps keep (default 0.2, as Windows lowers other sounds by 80 % during calls). A change applies from the next intake.

- **Start.** On `input.state {command_window}`, that is at wake detection, `app` calls `lower(mode, duck_level, app_device)` unless it is already active or the mode is `none`. `app_device` is the endpoint the player uses (`OutputAdmin.device()`) if it is not the Windows default output device, else `None`. While lowered, `app` calls `lower` again when that device changes (`audio.devices_changed`, `settings.changed`); the call only updates the device set. Text requests (ARC-9) do not start it.
- **End.** `app` calls `restore()` once no intake is open (`input.state {idle}`), no request is unfinished (a `request.stage` without its `request.finished`), nothing sounds (`speech.state`), and this has lasted 1 s (a constant tuned at stage 5, so the gap between the end of the intake and the start of the request does not restore the sound). This covers an answer that has finished, a request without an answer, a refusal or `not_recognized` after its response, and an aborted intake; if an earlier answer resumes, the sound returns when that answer ends. Muted scripts and background tasks do not hold it. Exit restores at once.
- **Duck.** `OtherAudio` lists the audio sessions of the Windows default output device and, if `app_device` is set, of that device too (Core Audio session manager, as in the Windows volume mixer), skips the sessions of the app's own process, writes their volumes to `ducking.json` and sets each to its volume × `duck_level`. Sessions created meanwhile are lowered too. Changes carry the app's own event context, so a volume change with another context is the user's: that session keeps the user's value and is not restored. Sessions gone meanwhile are skipped. When the device set changes (a default output change, a new `app_device`), the sessions of a device that leaves the set are restored and those of a new one lowered.
- **Pause.** Media sessions that are playing in the Windows media transport controls (for example a video in a browser) get an explicit pause, never a toggle, and are recorded in `ducking.json`. At the end exactly those that are still paused get an explicit play. All audio sessions are ducked as well, so an app without media controls is lowered, and a paused one is silent anyway; no mapping between media sessions and audio sessions is needed.
- **Restore and recovery.** `restore()` sets the saved volumes back (except those the user changed), plays the paused media sessions and deletes `ducking.json`. At start `recover()` restores the volumes left in `ducking.json` after a crash, matching sessions by instance identifier, else by executable path, then deletes the file; it does not resume media, because playback that starts with the app's next launch would surprise the user.
- **Limits.** The wake phrase itself must still be heard over the other app's sound; ducking and pausing help the command and the data. Only the Windows default output device and the app's output device are affected. An `OtherAudio` error never stops a request: it is logged and shown on the Audio page (NFR-5). The log records each start and end with the number of sessions, without names.

### 6.15 Speech-text cleaning

Small models still write formatting despite the environment part of the service prompt (LLM-14 (e)). The `SpeechTextCleaner` in the speech sink of `output` is the safety net (RUN-14): it cleans only the copy of a text that goes to the synthesiser. `result.show`, history and the main screen keep the original text.

- **What passes it.** Every `result.say` text (LLM answers, script lines, echo, a "repeat" from history) and every standard response text, just before synthesis. The speech sink cleans a `result.say` when it queues it, in arrival order, and the queue keeps the cleaned text, so a resume or a rewind replays it without cleaning it again; the RUN-10 mask checks the cleaned text. A "repeat" from history speaks the stored original text through the segmenter and a new cleaner state, so it sounds as before. A standard response is cleaned on its own, outside the request's state. Cleaning never changes the language or the voice of a part (LNG-13). Language tags are already removed by `TagParser` (section 5.4). Text no voice can speak (`language: None`, LNG-13) is never spoken but still passes the cleaner, so a fence, table line, link target or line break in it keeps the state right (for example the closing fence of a code block when no output language has a voice for the code's script).
- **Lines.** The segmenter in `commands` ends a sentence at every line break and keeps the line break at the end of the sentence's last `result.say` part, and a script line, a whole line, keeps its line break too (also in history, so a "repeat" splits it the same way), so the cleaner knows where a line starts; the line rules below apply only there. So each heading and each list item is a sentence of its own.
- **State per request.** Created with the request's first spoken text and dropped with the request: inside a code block (with its fence), inside a table, inside a link target, inside a bare URL or e-mail address (one with letters of two scripts is split between language parts), at the start of a line, whether anything was spoken since the last note, the letters spoken per language, and the counts. With this state, an answer cleaned piece by piece as it streams gives the same result as the complete answer.

The rules apply in this order: the line rules (`code_block` to `list`), which allow spaces or tabs before their marks (nested list items, a fence or quote inside a list item), then the inline rules.

| Kind (log counter) | Matches | Spoken instead |
|---|---|---|
| `code_block` | A fenced code block: from a line that starts with three or more backticks or tildes to the next line that starts with the same fence, or to the end of the text | Nothing of the block; the note (below) |
| `table` | A run of lines that start with a vertical bar | Nothing of the table; the note (below) |
| `rule` | A line of at least three marks made only of `-`, `=`, `*`, `_`, `:`, vertical bars and spaces: horizontal rules, heading underlines, table separator rows | Nothing |
| `heading` | One to six `#` and a space at the start of a line | The heading text |
| `quote` | One or more `>` at the start of a line | The quoted text |
| `list` | A bullet (`-`, `*`, `+`, `•`) and a space at the start of a line; also a number with `.` or `)` and a space there, counted but kept | The item text; a numbered item keeps its number, so steps keep their order |
| `html` | A tag whose name is an HTML element (`<b>`, `</p>`, `<br/>`), with or without attributes | Nothing; the text between tags stays |
| `link` | `[text](url)`, also an image `![text](url)`, also when it is split between language parts | The text |
| `url` | A bare URL (`http://`, `https://`, `www.`) or e-mail address | Nothing |
| `inline_code` | Backticks outside a code block | Nothing; the text between them stays |
| `emphasis` | A run of `*` or `_`, or a `~~`, attached to the start or end of a word (`**bold**`, `_word_`, `~~old~~`); inside a word it stays, and a single `~` (as in `~5 km`) is not emphasis | Nothing; the words stay |
| `pipe` | A vertical bar outside a table, for example in a table written without outer bars | A space |
| `emoji` | Emoji and other pictographs (Unicode `Extended_Pictographic`) with their skin-tone modifiers, variation selectors, joiners and flag letters | Nothing |
| `punctuation` | A run of one repeated punctuation mark (`!!!`, `??`, `....`), never between digits, so `1..5` stays | One mark; three or more dots become one ellipsis |
| `empty` | A sentence or language part with nothing left to speak | Skipped: not synthesised |

Runs of spaces, tabs and line breaks become one space and the ends are trimmed; this is not counted. Letters, words and numbers of normal text are never changed; numbers are left to the voice.

**The note.** In place of a code block or table the cleaner queues the `not_spoken` response once, when the block or table starts; a block or table that follows another with nothing spoken between them adds no second note. The note takes the language with the most letters spoken so far in the request, else that of the line that opens the block, so a single word in another script just before the block (often a programming language's name) does not choose its voice, and follows section 4.6: its text from `ResponseCatalog` for that language, the mode of the code (`words`, `cue`, `both`), and the response cue when it cannot be spoken. It is never shown or recorded in history; the main screen shows the block itself.

**Log and measurement.** When `output` closes a request, one log record holds its counts per kind, without text; the Log page shows them with the other counters (RUN-7). At stage 5 they show how well the model follows LLM-14 (e) (V12).

**Tests** (stage 2). Unit tests run the segmenter and the cleaner on saved answers of the reference models (`tests/`) that carry formatting (headings, emphasis, quotes, rules, lists, links, bare URLs and e-mail addresses, emoji, inline code, code blocks, tables, HTML tags), and on script lines and response texts. They check the spoken sentences and their languages, the notes and the counts; that letters, words and numbers of normal text and the shown text are unchanged; and that each answer fed in small random pieces gives the same result as the complete answer.

## 7. States

**Application** (RUN-1): `not_configured` → `idle` (waiting for the wake phrase) → `command_window` → `recording` → `processing` (capture closed, data recognition, or request stages before playback) → `speaking` (stage `playback`) → `idle`. From any state: `paused` (listening pause, microphone closed) and `error` (with a cause; recoverable errors return to `idle`). `mic_busy` and `no_signal` are recoverable yellow states (RUN-6, RUN-9); `mic_busy` makes no sound. `app` assembles the state from `input.state` (with `paused` and `mic`), request stages and `speech.state`; the tray icon and the main screen's status indicator show the input state when it is not `idle`, otherwise the state of unfinished requests (finished and muted requests and background tasks are ignored).

**Microphone capture**: `ok` ⇄ `lost`, `busy` or `no_signal`, each returning to `ok` after reopen, release or signal.

**Output device** (D31): the set device in use ⇄ `missing` (a chosen device is not listed; the Windows default plays and the main screen and the Audio page warn); not an application state.

**Echo canceller**: running, off or failed; not an application state, nothing is blocked.

**Other apps' sound** (section 6.14): `normal` → `lowered` (ducked or paused) → `normal`; not an application state.

**Component** (DL-6): `not_installed` → `queued` → `downloading` ⇄ `paused` → `verifying` → `extracting` → `installed`; from `installed`: `damaged` or `outdated`; after an error: `not_installed`.

**Setup wizard** (FRS-1): steps of section 6.1, each `todo`, `done` or `skipped`, stored in `wizard.json`. `wake` cannot be skipped until samples exist; `llm` can be skipped.

**Command** (CMD-7): `ready`; `not_ready` (`no_component`, `no_phrases`, `no_provider`, `invalid`); `disabled`.

**Request**: `working` → `llm` or `script` → `synthesis` → `playback` → end (`done`, `interrupted` with the stage, `error` with a code). Echo and repeat skip from `working` to `synthesis`; a script without speech ends after `script`; a background script's request ends once its process has started at stage `script`; "stop" and "repeat" during a sounding answer pass no stages. Every transition is a `request.stage` event.

**Background task** (CMD-26): `running` → `done`, `error` (with a code) or `interrupted` (its Stop button, a restart, exit); each change is a `task.state` event. At most one per registered script.

**History entry**: open after `begin` → `done`, `interrupted` or `error`. Several entries can be open: the current request, muted scripts and background tasks.

## 8. Security and privacy

| Threat | Measures |
|---|---|
| A website calls the local API | Server on `127.0.0.1`; `Host` (against DNS rebinding) and `Origin` checks; session token in the URL fragment, sent in a header; no cross-origin headers; two-step dangerous operations (SEC-4) |
| A voice request starts something unintended | Only registered scripts and action types; voice cannot create or change commands or scripts; spoken text never reaches a command line; CMD-24 (SEC-5, CMD-12) |
| A downloaded file or GPU DLL is replaced | SHA-256 per file from the shipped catalog; commit-pinned URLs; confined unpacking; no archive code executed; cuBLAS only with consent, loaded by full path (SEC-6) |
| Data goes to an online provider | Blocked by default ("offline only"); consent per provider showing what is sent; tray indication; a non-local LM Studio address needs a warning and confirmation (ARC-10, LLM-1) |
| Speech leaks | No telemetry; no audio except wake samples and opt-in diagnostic recording; the pages get the input level only as a number; no request text in the log by default; one-button deletion (SEC-1, SEC-2, SEC-3, SEC-7) |
| History readable by programs of the same user | Stated as unencrypted; switches, Delete and "Clear all" after confirmation, uninstall checkbox; never in the log or diagnostic package (HIS-7, HIS-9) |
| Request, answer or task output text carries markup into the page | History, answer and task output text on the pages are inserted as text, never as HTML (section 4.5) |
| The echo canceller DLL is replaced or faulty | Built from repository sources with a verified archive checksum; loaded by full path; a crash ends the process (accepted) |
| LM Studio stores the conversation | `store:false` on every request; no `previous_response_id` |
| A token in a file | Optional LM Studio token in Windows Credential Manager (LLM-10) |
| A script changes after confirmation | Checksum verified at each start; full command line confirmed; user rights, never elevated; no shell; time limit (CMD-14, CMD-15) |
| False commands from the app's own sound or other speech | The wake phrase only pauses; only an accepted command cancels; RUN-10; manual Stop needs no microphone |
| Shared microphone | Shared mode only; Windows permissions are not bypassed; the listening pause closes the stream |
| Tampered release; personal data in the repository | SHA-256 next to the installer, reproducible build; `.gitignore` and file list review (REL-8) |

Limits of v1, stated openly: scripts run without isolation; history is not encrypted; other permitted programs also hear the microphone; barge-in is not guaranteed; CMD-24 reduces false commands but does not remove them.

## 9. Resources and performance

**Placement.** Echo canceller, wake detectors, VAD, command recogniser and synthesis run on the CPU; the data recogniser and LM Studio on the GPU when one works. On the GPU a request for `int8` becomes `int8_float16`.

**Threads** (D2): audio callback (writes to the ring only); audio core thread (pipeline and echo canceller, which runs continuously when the pipeline reads); capture watchdog; data recognition with a timeout; LLM service; synthesis; playback; UI server; tray; other apps' audio session notifications while ducking; up to two downloads. Child processes: one per running script (at most one per registered script, background tasks included) and the GPU probe.

**Recognisers.** The Vosk model stays loaded; CPU time grows linearly with the number of grammar phrases, hence the CMD-1 limits; the recogniser runs only in the command window. The data recogniser gets one warm-up call after loading. Video memory: large-v3-turbo `int8_float16` about 1.4 GiB, small `int8_float16` about 0.63 GiB (650 MiB). Without an NVIDIA GPU: small `int8` on the CPU, without a speed guarantee (NFR-1).

**Minimum hardware:** NFR-4 (an estimate). On a 12 GB card a 14B LLM leaves little room next to the turbo model, hence `int8_float16` by default, the fallback to small `int8` or the CPU, and the estimate before the model choice (DL-11).

**Background load** (NFR-2): detectors and the echo canceller run continuously; the threshold is fixed after measurement on the developer's machine.

**LLM budget:** section 5.4. `context_length` is set at load. A model loaded without a time-to-live keeps video memory busy; a "game mode" comes after v1.

**Latency** (NFR-3) from the end of data to the first sound has no limit before measurement; the app measures it. Speech starts before the LLM finishes, by sentences (RUN-8).

## 10. Failures and degradation

A failure of one component does not stop the app (NFR-5). An exception never crosses a port boundary; a standard response tells the user; details go to the page and the log. Microphone and output device: section 6.11. Echo canceller (no response): section 6.13. Stop, replacement and scripts: sections 6.6, 6.10. Other apps' sound: section 6.14.

| Failure | Behaviour |
|---|---|
| LM Studio stopped, model unloaded, out of memory, no answer in time | `llm_unavailable` or `llm_timeout`; cause on the LLM page and in the log; tray status; retries; recovery without restart; commands without the LLM keep working (LLM-8) |
| Model not loaded | `ensure_ready` loads it with an explicit context length and warms it up; on failure a clear cause and `llm_unavailable` |
| Empty answer | `llm_empty`; the LLM page suggests a cause, such as tokens spent on reasoning |
| Broken tags | Tolerant parsing; violations logged |
| GPU fails for data recognition | Child-process probe, CPU fallback with the cause, no retry in the failed process; device-count queries are not a valid probe |
| Data recogniser fails or hangs | Timeout; `recognition_failed`, recorded as `error`; an unfinished answer resumes; a failure on the GPU switches to the CPU as in the row above |
| No voice for the answer language | Before the request: `not_ready`; during it: text on the page and the response cue, never spoken by the failing synthesiser (RSP-4) |
| No voice for one segment | That segment is shown, not spoken; logged |
| No response text or interface string | English interface fallback; response cue plus text; the page offers entry or an LLM suggestion |
| Exception inside an intake | `aborted: error`: nothing runs, no response, no entry; a paused answer resumes |
| Microphone held exclusively by another app | "Microphone busy" on the tray icon and the main screen, no response and no cue; an open intake is aborted; retries; resume by itself (section 6.11) |
| Background speech keeps the data recording open | The data length limit closes it; the data so far is used (CMD-25) |
| A script is started again while it runs | `if_running: refuse`: `busy`, the running instance continues; `restart`: the running instance is killed and a new one starts |
| A background task fails, hangs or never ends | A non-zero exit or its own time limit gives a deferred `script_failed` or `script_timeout` and the entry closes as `error`; without a time limit it runs until it ends by itself, its Stop button, a restart or exit |
| Ducking or pausing fails, or the app ends during ducking | The request continues without it; the cause on the Audio page and in the log; volumes from `ducking.json` are restored at the next start |
| Chosen output device missing or unplugged | All app sound plays on the Windows default output device; a warning on the main screen and the Audio page; the echo canceller resets; the app returns to the device when it is listed again (section 6.11) |
| A phrase word outside the vocabulary | A Vosk grammar silently drops such words, and a model without a grammar graph ignores the grammar; therefore checks on save and on load, "not ready" naming the word, and no command languages without `grammar.supported` |
| History file unreadable or unwritable | Answers unaffected; history stays in memory; warning in the history chat and in the History settings section |
| Download problems | Resume; mismatching files deleted; next source; distinct messages for no network, host unreachable, check failed; manual installation |
| No disk space | Message before the download; another folder offered |
| Invalid settings, commands or responses file | Last valid version applies; the error is shown with its line. Settings and commands keep it as `settings.last-valid.yaml` and `commands.last-valid.yaml`, so it also applies after a restart; without such a copy the defaults (for commands the built-ins) apply. The broken file is left as the user wrote it |
| Port in use; second start | Next free port; a second start opens the main screen of the running instance (RUN-5) |
| Incompatible contract version, or a pipeline that cannot be created | Not created; cause shown; without a pipeline the app is `not_configured` and the settings work |

With components installed everything except downloads works offline (DL-7, AC-5).

## 11. Licence, repository and releases

### 11.1 Licence

GPL-3.0-or-later (D4, A7), fixed before the first external contribution. `LICENSE` holds the full text; package metadata and source headers carry the SPDX identifier (REL-1). Each release has its corresponding source under the same tag, including the speexdsp sources and build script. Contributions are accepted under the project licence (REL-10). Models and voices are data with their own licences, not part of the repository or installer. The app does not distribute NVIDIA libraries. In-process providers must be GPL-compatible. This is not legal advice.

### 11.2 Dependency licences

| Component | Licence and rule |
|---|---|
| Vosk code and small models | Apache-2.0; a model whose page names no licence is `unknown` |
| `speech-embedding.onnx` | Apache-2.0 (Google), ONNX conversion by `local-wake` (MIT); pinned commit; notices with a conversion note |
| `sherpa-onnx`, `kws-gigaspeech` | Apache-2.0; credit the authors and GigaSpeech |
| `kws-zh-en` | `unknown` (Apache-2.0 is declared only in ModelScope metadata); downloaded by the user from the upstream sherpa-onnx release; never in the repository, the installer or a project mirror |
| Silero VAD | MIT; the k2-fsa re-export ships with the MIT notice |
| `faster-whisper`, CTranslate2, Whisper weights | MIT |
| `piper-tts` | GPL-3.0; sets the project licence |
| speexdsp 1.2.1 | BSD-3-Clause; sources and archive SHA-256 in `third_party/speexdsp/`; text reproduced |
| Piper voices | Per voice, from its `MODEL_CARD`; identity is revision plus hash |
| cuBLAS 12 | NVIDIA terms (`custom`); downloaded by the user, not distributed |
| pycaw, comtypes, pywinrt (`winrt-*`) | MIT; Core Audio sessions and the media transport controls for other apps' sound, used only in `platform` (V17) |

Release rule: dependencies with unknown or incompatible licences stay out of the installer, checked before each release (REL-6) and automatically in the build (REL-7). `THIRD_PARTY_NOTICES` and the About page list the licences, the speexdsp text and the model attributions (REL-5).

### 11.3 Repository

`github.com/Zur13/TamakamoVoiceAssistant`; package `tamakamo`; everything in English. Excluded (REL-8): models and voices; recordings, samples, logs, history and run data; ready-made audio test sets (synthetic data is kept as generation scripts); the prototype; environments, caches, built installers; personal data and local paths. `.gitignore` never admits recordings, models or data.

```text
LICENSE, THIRD_PARTY_NOTICES.md, README.md, CONTRIBUTING.md, SECURITY.md, .github/ISSUE_TEMPLATE/
.gitignore
pyproject.toml, uv.lock          SPDX metadata, pinned dependencies, Python 3.12
src/tamakamo/                    contracts, core, input, commands, history, llm, output,
                                 components, ui, platform, app; providers/ inside their module
locales/                         en.json, ru.json
builtin/, responses/             en, ru, de, it, es, fr .yaml
catalog/                         catalog.json (generated) from sources.yaml, the hand-kept list
third_party/speexdsp/            sources and archive checksum
tools/                           catalog build and check; speexdsp DLL build (MSVC)
installer/                       installer build script
docs/                            requirements, architecture, build, contracts/, adding a provider or
                                 pipeline, system requirements, microphone and other apps
tests/                           unit and contract tests, boundary check, test providers, LLM request sets
```

### 11.4 Releases

A tag fixes a version. The build takes pinned dependencies (NFR-7), builds the speexdsp DLL (static runtime), the embedded interpreter, packages and installer, computes SHA-256 and publishes to GitHub Releases with notes (REL-2). It is first reproducible by hand from the instructions (REL-3), then runs with the tests in GitHub Actions on Windows (REL-4). Before each release: licence check, catalog build and check (DL-13), echo canceller tests with the built DLL, file list review. In v1 the catalog is built from a hand-kept source list (`catalog/sources.yaml`: the offered components with pinned Hugging Face commits and release URLs), not generated from the upstream model lists; `tools/build_catalog.py` hashes every file from its source, and a weekly workflow repeats it. A scheduled job compares the catalog with its sources. The app never contacts GitHub by itself. Documentation follows REL-9; the README explains the unsigned-program warning.

## 12. Reuse from the prototype

Code is ported from the unpublished prototype (package `vamon`, kept outside this repository) during stages 1–5; ported code must meet this document, not the prototype's behaviour.

| Prototype part | Target | What to take and what changes |
|---|---|---|
| `audio.py`, `ring.py`, `wavio.py` | `input` | Shared-mode WASAPI capture and the ring buffer; add the stream watchdog, reopening and the `AudioHost` owner |
| `engines/` (VAD, `dtw`, `kws`, `kws_en`, Vosk) | `input` providers | Model paths from the component store; Vosk model kept loaded, grammar recognizer rebuilt on `commands.changed`; zipformer is not ported |
| `pipeline.py` | `input`, provider `phrase_command_data` | The state machine, as an `audio_pipeline` provider; add data modes `none` / `optional` / `required`, pause handling and cues |
| `scripts/bargein_aec.py`, `scripts/speex_dll.py`, `scripts/build_speexdsp.ps1` | `input` (`EchoStage`, `speex`), `tools/` | Reference on the microphone sample axis, cut at stop, delay estimate; the ctypes wrapper (int16 frames, rate set to 16000, two outputs); the reproducible DLL build |
| `matcher.py` | `commands`, `input` | Phrase checks and similarity; fix `normalize()` so that "ё" is kept (Vosk vocabularies contain it) |
| `config.py` | `core` | Versioned settings with schema, change events and migration |
| `monitor/` | `ui` | Becomes the server of the main screen and settings pages (token, Host/Origin checks); wake-phrase sample recording moves to the wizard |
| `scripts/download_models.py`, catalog draft script | `components`, `tools/catalog` | Multi-file components, size and SHA-256 checks, resume, manual install; reproducible catalog build |
| phrase checks, language-tag segmenter, service prompt text | `commands`, `llm` | Default built-in phrases (en, ru; other catalog languages to be written), the language-tag parser made streaming, `service_prompt.txt` |
| tests | `tests/` | Keep and extend: boundaries, test providers, history, tags, responses, pause/replacement/stop, echo canceller on synthetic echo |

The prototype logs reply text by default; the application does not (SEC-3).

## 13. Implementation plan

### 13.1 Stages

The order goes from the most uncertain to what depends on it.

| Stage | Content | Exit criterion |
|---|---|---|
| 0 | Repository skeleton (`LICENSE`, SPDX headers, `.gitignore`); pinned dependencies (Python 3.12); contracts package v1 and the English contracts document with event delivery; boundary check with a deliberately failing case; speexdsp sources, build script and wrapper tests; catalog script with schema; V1–V4 and the DLL part of V5 | The boundary check catches the deliberate violation; every catalog entry has SHA-256 and a licence class; the DLL builds and wrapper tests pass on synthetic echo; V1–V4 and the DLL part of V5 pass (the output-device part of V5 is checked in stage 2) |
| 1 | `core`, `components`, system check, `ProcessRunner`, GPU probe, localisation files | Components install and resume; without cuBLAS the probe falls back to the CPU; missing strings come from English |
| 2 | Voice loop without UI: pipeline with the data length limit, `commands` with registry and execution contract, the script runner (run modes, `if_running`, deferred errors) on test scripts, `llm` with the service prompt, `output` with the speech-text cleaner and the line-break rule of the segmenter in `commands` (RUN-14), `wasapi` with recovery, `AudioHost`, the output device choice with its fallback, history, built-ins, pause, replacement and stop, RUN-10, CMD-24, cues, hotkeys, echo cancellation, other apps' sound (`OtherAudio`), test providers, contract suites; V5 (output device), V6, V17 | Translation, echo, question, repeat, explain more (also on an echo answer, during it and after it) and stop work from the console; replacement and resume work; the "listening" cue only in silence, the "intake closed" cue when processing starts, after silence, on barge-in and at the data length limit; history survives a restart; LLM request sets pass on a live model; AC-11; exclusive capture recovers without sound; a chosen output device plays all app sound, and when it is unplugged the sound continues on the Windows default and returns with it (V5); a background test script survives a new command and "stop", `refuse` and `restart` behave; the speech-text cleaner tests pass on saved model answers, and streamed pieces give the same result as the complete answer (section 6.15); AC-23, AC-24; without the DLL the app listens |
| 3 | UI server, main screen (status, devices and input level, controls, running tasks, history chat), wizard, settings pages (Audio, Hotkeys, cues and the History settings included), tray (a click opens the main screen), autostart, phrase checks, Translate wizard, language changes, provider forms; HIS-8 and LNG-11; V7, V8 | AC-2, AC-13, AC-17, AC-18, AC-25 without the installer |
| 4 | Script registry and its page (registration, confirmation, interpreters, run mode settings); built-in commands and responses for six languages; V7 for all of them | AC-3, AC-4, AC-10, AC-14, AC-16, AC-20, AC-21 |
| 5 | Live voice on the developer's machine: thresholds, waits, the data length limit, the ducking settle time, barge-in through speakers, echo constants, signal choice, detector set; memory with the resource monitor; V9–V14 | Decisions recorded; AC-9, AC-15, AC-22 with a real microphone; AC-19 through speakers |
| 6 | Installer, uninstall, migration, documentation, catalog release step, release; V15, V16 | All scenarios AC-1 … AC-25 pass on the developer's machine; AC-1, AC-5 … AC-8 and AC-12 are first run here |

Text input (ARC-9) fits stages 2–3 as a cheap second input; its text box goes on the main screen. A second LLM provider (ARC-7) is not in v1.

### 13.2 Open verification items

All on the developer's machine (A14).

| ID | Stage | Check | Concerns |
|---|---|---|---|
| V1 | 0 | `piper-tts` in the embedded interpreter under a Cyrillic path; per-sentence latency | D23, INS-5 |
| V2 | 0 | LM Studio API: models, load with `context_length`, streaming, reasoning switch, download, `store:false` | D20, LLM-3 … LLM-6 |
| V3 | 0 | Boundary check with a deliberately failing case | ARC-2 |
| V4 | 0 | A file-reading pipeline on the pipeline contracts | D12, ARC-14 |
| V5 | 0, 2 | Stage 0: reproducible DLL and wrapper tests. Stage 2: the player follows a default output change without interrupting listening longer than a microphone change; it plays all app sound on a chosen device, falls back to the Windows default when that device is unplugged and returns when it is plugged in again, the same way; the echo canceller resets on each switch | D11, D31, RUN-11, FRS-3 |
| V6 | 2 | History trimming with different contexts; file after restart, limit, broken line | HIS-3, HIS-5 |
| V7 | 3, 4 | Vocabulary coverage of templates and built-in phrases in six languages | LNG-8, CMD-3 |
| V8 | 3 | Autostart on, disabled in Task Manager, entry removed | INS-9 |
| V9 | 5 | Data recogniser next to LM Studio: memory, video memory, real shortage | D14, DL-11 |
| V10 | 5 | Live tuning of CMD-24 and `dtw` thresholds, data wait, the default data length limit with a TV or radio in the room, the ducking settle time, timeouts | CMD-10, CMD-24, CMD-25, RUN-13 |
| V11 | 5 | Long runs, sleep, device changes, revoked permission, Bluetooth, messengers (an exclusive hold stays silent), games | RUN-6, RUN-9 |
| V12 | 5 | Tags and service prompt on the user's model, more languages; per-script voice fallback when tags are missed; the environment part (LLM-14 (e)): answers, translations and explanations come without Markdown, lists, tables, emoji, URLs or code unless asked, with symbols and abbreviations written as spoken, and tags are still kept; the speech-text cleaner's counts per kind (section 6.15) show how often answers still carry formatting; "explain more" on a non-LLM answer, with and without data | LNG-7, LNG-13, LLM-14, CMD-21, RUN-14 |
| V13 | 5 | Barge-in through speakers, cue effect, false commands from echo, nearby speech | RUN-3, RUN-4, RUN-10 |
| V14 | 5 | `kws` keyword spelling for "Hey Tamakamo" with and without "h", stress on "KA" | FRS-7, A6 |
| V15 | 6 | Per-user installation without administrator rights from a standard account; no separate VC++ runtime needed. The developer's machine has that runtime, so this is checked from a dependency listing of every shipped DLL and executable (for example `dumpbin /dependents`): only Windows system DLLs or DLLs inside the app folder | D3, INS-1 |
| V16 | 6 | Licence list; borderline voices | D4, REL-6 |
| V17 | 2 | Other apps' sound: per-session volumes on the Windows default output and on a chosen app output device (a browser video, a media player, a script's player), sessions created during ducking, a user volume change kept, explicit pause and play of media sessions, restore after a forced end, the device set updated when the app's output device changes during ducking; library choice with its licence | D30, D31, RUN-13 |

## 14. Risks and known limitations

### 14.1 Risks

| Risk | Response |
|---|---|
| GPL-3.0 excludes some dependencies | Licence check (V16); voices by licence class; synthesis behind a port |
| Module boundaries erode or `PipelineContext` fits one pipeline only | Import check; test providers; text input; file pipeline (V4) |
| Barge-in fails through loud speakers, worst at the start of an answer | Accepted; manual Stop; wizard hint; placement isolated in `EchoStage` with optional device timestamps; V13 |
| The reference misses the filter window on some devices | Delay estimation, stored offset, switch on the Audio page, user feedback |
| Following the default output, or the loss and return of a chosen output device, disturbs capture | One PortAudio owner (V5) |
| False pauses or commands from echo, nearby speech or single-word phrases | Pause instead of cancel; RUN-10; CMD-24; listening pause; warnings; V10, V13 |
| `dtw` threshold 0.08 has little margin on own speech | Tuning on the user's samples; the echo canceller lowers the distance |
| Tight video memory on 12 GB cards; GPU verified on one machine | Estimate and warning; `int8_float16`; CPU fallback; user feedback |
| Some catalog languages' Vosk models lack grammar graphs or words | `grammar.supported`; "not verified"; vocabulary check |
| Sources change (retrained voices, signed URLs, no Vosk mirror) | Commit-pinned catalog with SHA-256; scheduled comparison; manual installation |
| LM Studio API changes; the tray library ages | Both behind ports or isolated in `platform`; V2 |
| Unsigned installer; publication exposes data | README; REL-8 review |
| Audio constants come mostly from synthetic speech | Stage 5; timings in the log; feedback |
| Other apps' volumes stay lowered after a crash or a forced end | `ducking.json` is written before the first change and restored at the next start, sessions matched by instance, else by executable path; V17 |
| Media pausing hits the wrong session or resumes one the user paused | Explicit pause and play, never a toggle; only sessions that were playing are paused, and only those still paused are played; no resume after a crash; `duck` is the default |
| Background tasks outlive the user's expectations (music keeps playing after "stop") | "Running tasks" on the main screen with a Stop button each; the exit confirmation names them; the Job object ends them with the app; at most one instance per registered script; a known limitation in the requirements |
| Ducking starts too late for the wake phrase under loud sound | Accepted (known limitation); the listening pause and manual Stop |
| Models ignore the text-to-speech rules of the environment part (Markdown, lists, URLs in answers) | (e) comes first in the service prompt; the speech-text cleaner removes what remains from the spoken copy (section 6.15); V12 on the user's model |

### 14.2 Known limitations

Known limitations are listed in the requirements (section "Known limitations").

## 15. Requirement traceability

| Section | Requirements, assumptions, acceptance |
|---|---|
| 1–3 Context, decisions, architecture | ARC-1 … ARC-8, ARC-12 … ARC-14, LLM-11, A1 … A4, A8 … A10 |
| 4.1, 4.2 Locations, settings | INS-4 … INS-7, CMD-2, FRS-15, NFR-8, AC-8 |
| 4.3 Component catalog | DL-1, DL-2, DL-6, DL-11 … DL-14, INS-10, LNG-2, LNG-3, LNG-6, A5 |
| 4.4 Commands and scripts | CMD-1, CMD-5, CMD-7, CMD-9 … CMD-12, CMD-14, CMD-15, CMD-17, CMD-25, CMD-26, LLM-13, LNG-1 |
| 4.5 History | HIS-1 … HIS-9, A11, AC-13 |
| 4.6 Responses, cues, localisation | RSP-1 … RSP-7, RUN-3, LNG-8, LNG-11, LNG-12, CMD-24, A13 |
| 5 Contracts | ARC-9 … ARC-11, ARC-15 … ARC-17, RUN-2, RUN-7, RUN-12, LLM-7, LLM-14, LNG-7, LNG-13, HIS-5, FRS-14, LLM-9, LLM-10, LLM-12, SEC-4, NFR-6, AC-25 |
| 6.1, 6.2 Installation, download | INS-1 … INS-3, INS-8, FRS-1 … FRS-13, LLM-2, LLM-4, DL-3 … DL-5, DL-7 … DL-10, LNG-4, SEC-6, A6, AC-1, AC-7, AC-12 |
| 6.3–6.5 Translate wizard, request, intake | CMD-3, CMD-4, CMD-6, CMD-8, CMD-25, LLM-5, LLM-6, RUN-8, AC-2, AC-16, AC-24 |
| 6.6–6.8 Scripts, command language, providers | CMD-13, CMD-26, LNG-5, LNG-9, AC-3, AC-10, AC-11, AC-20, AC-21 |
| 6.9, 6.10 Built-ins, pause, replacement, stop | CMD-16, CMD-18 … CMD-23, RUN-4, RUN-10, A12, AC-4, AC-13, AC-14 |
| 6.11–6.13 Microphone and output device, main screen and settings pages, echo | INS-9, FRS-3, FRS-14, RUN-5, RUN-6, RUN-9, RUN-11, RUN-12, LNG-10, AC-9, AC-15, AC-17, AC-18, AC-19, AC-22, AC-25 |
| 6.14 Other apps' sound | RUN-13, AC-23 |
| 6.15 Speech-text cleaning | RUN-14 |
| 7, 8 States, security | RUN-1, SEC-1 … SEC-3, SEC-5, SEC-7, LLM-1 |
| 9, 10 Resources, failures | NFR-1 … NFR-5, LLM-3, LLM-8, AC-5, AC-6 |
| 11 Licence, repository, releases | REL-1 … REL-10, NFR-7, A7 |
| 13, Appendix A | NFR-9, A14 |

## Appendix A. Extension groundwork

V1 has no extensions (A8). This appendix keeps the seams the v1 architecture must not block; it is not part of v1 acceptance.

Stages and principles: requirements, Appendix A.

**Provided by v1.** The action type registry (ARC-16); the `ActionTypeSource` port with the built-in set as the only source, and `ActionCall` carrying the type id; command records that refer to types by id and tolerate unknown fields; one versioned execution contract (ARC-17); `ProcessRunner`; dependency rule 6. The script registry and a future extension registry are independent. Not in v1: the `extensions` module, its settings, folders, resources, events and tools.

**Package** (D26): ids are lowercase Latin letters, digits and hyphens; `core`, `llm` and `script` are reserved. Permissions come from a closed list (proposal: `network`, `files`, `programs`, `clipboard`, `system`); they inform, they do not isolate.

**Compatibility:** `api` is the major contract version; within it only optional fields and events are added.

The future `extensions` module provides a second `ActionTypeSource` and `ExtensionsAdmin`, uses `ProcessRunner`, `CredentialStore`, `ConsentStore` and `Settings`, publishes `extension.state` and listens to `request.cancel`; `app` supplies the source to `commands`.
