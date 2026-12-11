# Tamakamo Voice Assistant: contracts, version 1

Status: draft for approval (stage 0). Once approved this document and the package `tamakamo.contracts` are normative, and section 5 of `docs/architecture.md` follows them (ARC-11). Where the two differ today, the list in section 9 says how and why.

The package is the source of exact names, fields and signatures; this document fixes what the code cannot say by itself: versioning, threads, time, errors at port boundaries and event delivery.

## 1. Package layout

`src/tamakamo/contracts/` holds event objects, port protocols, descriptors, error classes and versions. It has no logic and imports nothing else from `tamakamo` (checked by the boundary check, section 8).

| Module | Contents |
|---|---|
| `version` | `CONTRACTS_VERSION`, `API_VERSIONS` per provider kind plus `events` and `actions`, `ProviderKind` |
| `common` | Shared value objects (`RequestData`, `Segment`, `Answer`, `ErrorInfo`, `DeviceStatus`), enumerations, `Clock`, `CancelToken` |
| `errors` | `TamakamoError`, `ContractVersionError`, `ProviderError`, `ConsentRequiredError` |
| `events` | Every bus event and `EVENT_TYPES` (topic → class) |
| `descriptors` | `ProviderDescriptor`, `SettingSpec`, `ActionTypeInfo`, `CommandTemplate` |
| `core` | `EventBus`, `Subscription`, `Envelope`, `Settings`, `ProviderRegistry`, `ConsentStore`, `ResponseCatalog` |
| `input` | `AudioPipeline`, `PipelineContext`, `Request`, `PhraseBook`, `PhraseChecker`, `AudioSource`, `PipelineAudio`, `EchoCanceller`, `WakeDetector`, `CommandRecognizer`, `Vad`, `DataRecognizer`, `InputSource`, `InputAdmin` |
| `commands` | `ActionCall`, `ActionContext`, the action stream (`ActionSay`, `ActionShow`, `ActionDone`, `ActionError`), `ActionType`, `ActionTypeSource`, `CommandsAdmin` |
| `history` | `HistoryHead`, `HistoryEntry`, `HistoryStore`, `HistoryAdmin` |
| `llm` | `LlmRequest`, `LlmDelta`, `LlmStatus`, `LlmModel`, `LlmProvider`, `LlmService` |
| `output` | `Synthesizer`, `OutputSink`, `OutputAdmin`, `PlaybackReference`, `PlaybackListener` |
| `components` | `ComponentStore`, `Downloader`, `GpuProbeResult`, `FetchResult` |
| `platform` | `AudioHost`, `OtherAudio`, `ProcessRunner`, `ProcessHandle`, `Limits`, `CredentialStore`, `SystemProbe`, `Tray`, `Hotkeys`, `Autostart` |

A module name says which module provides the port, not who uses it; `PhraseBook` is in `input` because the input pipeline is its reason to exist, although `commands` implements it.

## 2. Versioning

- Every provider kind, the event set (`events`) and the action execution contract (`actions`) have an integer version in `API_VERSIONS`. `CONTRACTS_VERSION` is the highest of them.
- An incompatible change raises the version of what it changes: a removed or renamed field, method or event, a changed meaning, a new required field or argument.
- A compatible change keeps it: a new optional field with a default, a new event, a new port, a new optional capability.
- A provider declares the version it was written for in its descriptor (`api`). `ProviderRegistry.create` refuses a provider whose `api` differs from `API_VERSIONS[kind]` with `ContractVersionError`, which `core` turns into a "not ready" state with the reason in the log; it never starts the provider. Action type sources declare `api` in each `ActionTypeInfo` and are checked against `API_VERSIONS["actions"]` the same way.

## 3. Common rules

**Value objects.** Every contract value object is a frozen dataclass. Fields are `str`, `int`, `float`, `bool`, `None`, tuples, mappings of those, or other contract value objects, so every event and value object converts to JSON and back (`tamakamo.core.records`). Audio (`np.ndarray` in `AudioBlock`, `AudioFrame`, `AudioChunk`) is the exception: it never enters events, records or the log.

**Audio.** Mono `float32` samples in [-1, 1] at 16 kHz (`SAMPLE_RATE`), except `AudioChunk`, which states its own rate. A position is a sample index on the microphone axis since the audio source opened.

**Language keys.** The app's own language keys are the BCP 47 primary subtag (`en`, `ru`); full BCP 47 tags appear only in the catalog.

**Time.** Two clocks only:

- *Session time*: seconds since session start on `time.monotonic()`, given by the `Clock` port (`core.clock.SessionClock`). Used for the bus envelope `t`, log records, `SpeechState.until`, `AudioBlock.device_time`, `PipelineAudio.position_at`, and all timings (RUN-7). It never goes backwards and ignores wall-clock changes. One `Clock` instance exists per process; `app` creates it first and passes it to everything that stamps times.
- *Wall clock*: UTC ISO 8601 strings in fields named `t` of history entries and `*_at` (`started_at`, `installed_at`, `GpuProbeResult.at`). Used only for what the user sees and for what outlives the session.

**Errors at port boundaries** (architecture 3.3, rule 5). A port call never raises to its caller for the port's own failures. A provider may raise `ProviderError` (or any exception) inside its own call; the module that owns the call catches it at the boundary and turns it into an error result (`LlmDelta(error=…)`, `ActionError`, `RequestData(error=…)`, a `False` or `None` return documented on the method) or an error event (`result.error`, `component.state` with `reason`). `ContractVersionError` and `ConsentRequiredError` are raised by `core` to `app` during wiring only. Programming errors (a wrong argument type, a call after close) may raise `TypeError`, `ValueError` or `RuntimeError` anywhere.

**Threads.** Port implementations are thread-safe unless the docstring names the one thread allowed (the echo canceller: only the audio core thread). A port method may block only where its docstring says so (`read(timeout)`, `wait`, streaming iterators, `ensure_ready`); everything an event handler calls must return quickly. Iterators returned by ports (`LlmService.stream`, `Synthesizer.synthesize`, `ActionType.run`) are consumed on one thread and end early when the caller's `CancelToken` fires.

**Cancellation.** `CancelToken` is set once and stays set. Its callbacks run once, on the cancelling thread, or at once if it is already set; they must not block.

## 4. Events

`events.py` defines one class per topic; `EVENT_TYPES` maps topics to classes. Fields and their meaning follow architecture 5.1; the docstring of each class repeats the rules that concern its publisher. Topics:

`request.received`, `input.state`, `request.cancel`, `request.replaced`, `output.resume`, `request.stage`, `request.finished`, `task.state`, `result.say`, `result.show`, `result.done`, `result.error`, `speech.state`, `speech.start`, `speech.end`, `speech.done`, `commands.changed`, `history.changed`, `action.start`, `action.say`, `action.show`, `action.done`, `action.error`, `llm.first_token`, `component.progress`, `component.state`, `app.state`, `platform.command`, `power.state`, `settings.changed`, `audio.devices_changed`.

Pipeline-internal events (wake, command, data) are not bus events; they go only to the log.

**Record format.** The log and the UI's event stream use flat records: `{"seq": 17, "t": 12.345, "kind": "request.stage", "request_id": "r-0413", "stage": "llm", "speak": null}`. `kind` is the topic; no event field may be named `seq`, `t` or `kind`. A record converts back to the same event (`core.records.event_from_record`). Event fields never hold request text except `result.say` and `result.show`, whose records the log writes without `text` unless `privacy.log_text` is on (SEC-3; the log's privacy policy, stage 1).

## 5. Event delivery

The bus (`EventBus`, implemented in `tamakamo.core.bus`) is a publish-subscribe dispatcher inside the one app process. It carries facts between modules; it is not for audio or other high-rate data (the input level reaches the UI through `InputAdmin.level()`).

1. **Subscriptions.** A module subscribes once, with a mapping from topics to handlers, under its own name: `bus.subscribe("output", {"result.say": on_say, "request.cancel": on_cancel, …})`. The key `"*"` (`ALL_TOPICS`) receives every topic that has no handler of its own in that mapping. Unknown topics are refused at subscription. A subscription sees events published after `subscribe` returns.
2. **Order.** `publish` assigns a global sequence number and the session time `t` under one lock and appends the event to every matching subscription's mailbox under the same lock. Every subscription therefore receives its events in one global order, the publication order; events published by one thread keep that thread's program order. Two subscriptions of one module have no order between them, which is why a module subscribes once.
3. **Threads.** Each subscription has its own mailbox and delivery thread, named `bus:<name>`. Its handlers run only on that thread, one event at a time, never concurrently with each other. A slow handler delays only its own subscription. Handlers must not block for long; work that takes time goes to the module's own worker.
4. **Publishing.** `publish` is thread-safe, may be called from any thread including a handler, never runs a handler itself and never blocks on handlers. An event published from a handler is queued like any other; there is no re-entrant delivery. `publish` accepts only contract events.
5. **Handler failures.** An exception in a handler is caught, logged with the subscription name, topic, sequence number, exception type and stack frames, without the exception message or the event fields (they may hold request text, SEC-3), and delivery continues with the next event.
6. **Envelope.** Handlers get the event object. A subscription made with `envelopes=True` gets the `Envelope` (`seq`, `t`, `event`) instead; the log and the UI's event stream use it.
7. **Cancel.** `Subscription.cancel()` stops delivery after the event being handled; events still queued are dropped. It may be called from the subscription's own handler.
8. **Shutdown.** `close()` stops accepting events (later `publish` calls are dropped with a debug log record), lets every mailbox deliver what it holds, and joins the delivery threads with a timeout. `app` closes the bus last, after the modules have stopped.
9. **Flush.** `flush(timeout)` waits until every event published before the call has been handled by every subscription and returns `False` on timeout. It exists for tests and shutdown; calling it from a handler raises `RuntimeError`.
10. **No persistence, no replay.** Events published before a subscription exist only in the log. A module that needs a current state on start reads it through a port (`InputAdmin`, `Settings`), not from past events.

Mailboxes are unbounded. With one thread per subscribing module (about a dozen) and events at human pace, memory and latency stay small; a thread handoff takes well under a millisecond, which covers "at once" reactions such as pausing voice output on `input.state {command_window}`.

## 6. Ports

Port protocols are `typing.Protocol` classes, so a provider needs no base class; a test checks conformance with each kind's contract test suite (ARC-15), not by inheritance. Who provides and who uses each port follows architecture 3.2. Ports an `app` wires but no module provides through the registry (`HistoryStore`, `PlaybackReference`, `ActionTypeSource`) are kept as abstractions on purpose (architecture 3.4).

Admin services (`InputAdmin`, `CommandsAdmin`, `OutputAdmin`, `HistoryAdmin` and the rest) carry in version 1 only the methods architecture 5.2 fixes. Methods for the settings pages are added at stages 3 and 4 as compatible additions; `LlmAdmin`, `ComponentsAdmin`, `ResponseAdmin` and `LocaleAdmin` are defined then.

## 7. Provider descriptors and action types

`ProviderDescriptor` is the data of architecture 5.3 (`id`, `kind`, `api`, `title`, `locality`, `capabilities`, `settings`, `requires_components`, and `uses` for pipelines). A descriptor is readable without creating the provider. `SettingSpec.kind` is one of `string`, `number`, `flag`, `choice`, `language`, `file`, `llm_model`, `secret`, `group`. Titles are English; the interface translates them by the key `settings.<owner id>.<setting id>` when the locale has one.

`ActionTypeInfo` registers an action type (ARC-16) with `on_replace`, `current_answer` and `stops_all`. The execution contract (ARC-17, architecture 5.2 "Execution contract") is versioned as `API_VERSIONS["actions"]`: an action gets `ActionCall` and `ActionContext` and yields `ActionSay`, `ActionShow`, then exactly one `ActionDone` or `ActionError`, unless `ctx.cancel` fires first; after cancellation its later items are dropped.

## 8. Boundary check

`pyproject.toml` (`[tool.importlinter]`) states the dependency rules of architecture 3.3 for `import-linter`; `tests/test_boundaries.py` runs it on the real tree and on copies with a deliberate violation of each rule, so a broken rule fails the build (ARC-2). The Windows-API rule (rule 4) forbids `ctypes`, `winreg`, `_winapi`, `msvcrt`, `subprocess` and `multiprocessing` outside `platform`, except the two native loaders the architecture lists: the speexdsp wrapper (`tamakamo.input.providers.speex`) and the cuBLAS loader of `faster_whisper` (`tamakamo.input.providers.faster_whisper`).

## 9. Differences from architecture section 5

| Architecture | Contracts v1 | Why |
|---|---|---|
| `audio.devices_changed` field `kind` | `direction` | Log records use `kind` for the topic |
| `LlmRequest` without the action type | `LlmRequest.action_type` | `PromptBuilder` adds the recognition hint (LLM-14 (a)) only for `llm.answer` and `llm.explain`; the service must know which |
| `allowed_languages: list[str]`, `history: list[...]` | tuples | Frozen value objects are immutable |
| `PhraseBook.entries()` only | adds the `version` property | The pipeline can tell a stale phrase set from the current one after `commands.changed` |
| `request.cancel` "`request_id` or `all`" | `request_id: None` means all | One type for the field |
| `CommandResult` "word times" | `end`: position of the end of the last word | The only time the pipeline uses |
| `LlmStatus` "not found, not running, available" | `LlmStatus(state, model_loaded)` | The LLM page also shows the loaded model |
| `Tray`, `Hotkeys`, `Autostart`, `SystemProbe`, `CredentialStore` named only | Minimal methods | Fixed so `app` and `ui` can be wired; extended compatibly at stage 3 |
| `InputSource` named only | `start(emit)`, `stop(reason)` | The voice and text sources yield the same `Request` (ARC-9) |
| `Downloader.fetch(url, dest, *, sha256, max_size)` | Adds optional `progress(done, total)` and `cancel` | Progress per component and pause (DL-3); a cancelled fetch keeps its `*.part` file so the next call resumes |
| `LlmRequest` without the request | Adds `request_id`; `command_prompt` arrives filled by `commands` | The service publishes `llm.first_token` and follows `request.cancel` by request id; the service never parses user text again |
| `AudioHost` without device lookup | Adds `device_index(kind, name)` | The microphone source and the player open streams by PortAudio index; only the host reads PortAudio's device list |
| `HistoryStore.last_answer()` | Adds `exclude`, the request id it would replace | Section 6.9: "repeat" selects the last answer excluding the request it replaces, like `explain_source` |
| `SystemProbe` named only | `check()` gives items with a locale key `advice` and measured `values`; `gpu()` gives `GpuInfo` | No interface text in code (NFR-8); the GPU probe needs the driver version (DL-8) |
| `HistoryAdmin` page, delete, clear, new dialogue, search, export | Adds `entry(id)` and `boundaries()` | The main screen refreshes a changed message without reloading a page, and draws the "New dialogue" boundaries, which `page` (exchanges only) cannot carry |
| `InputAdmin.set_paused` | Adds the `paused` property | The main screen's pause and resume control shows the current pause |
| `InputAdmin` "samples, checks and echo canceller state are added at stage 3" | `samples`, `record_sample`, `delete_sample`, `delete_samples`, `check_wake`, `echo_status`, with `WakeSample`, `SampleTake`, `WakeCheck`, `EchoStatus` | The Wake phrase and Audio pages; recording and the check block until done, so a page waits on one call |
| `OutputAdmin` "previews and cues are added at stage 3" | `play_cue(name)`, `play_audio(samples, rate)` | Confirmation sounds and previews go through the app's player, so the pages never play sound and the echo canceller hears them |
| `LlmAdmin` named only | `status`, `installed`, `models` (`LlmModelDetails`), `is_local`, `reasoning_warning`, `test` (`LlmTestResult`), `service_prompt`; `LlmService.provider` | The LLM page (LLM-2 … LLM-6, LLM-12); the test is an ordinary request through the service, outside history |
| `ResponseAdmin` named only | `entries` (`ResponseEntry`), `set`, `restore`, in `core` next to `ResponseCatalog` | The Responses page writes `responses.yaml` (RSP-3); "Restore default" removes the code from it |
| `OutputAdmin` previews | Adds `preview_response(code, language)` | "Listen" on the Responses page plays a response with that language's voice |
| `ComponentsAdmin` named only | `components` (`ComponentInfo`), `models_dir`, `plan` / `install` (`PlanInfo`), `pause`, `resume`, `cancel`, `verify`, `delete` | The Components and Languages pages and the wizard's download step see catalog facts as plain data; `ui` never imports `components` |
| `OutputAdmin` previews | Adds `preview_voice(voice, language)` | "Listen" next to a voice on the Languages page (LNG-6) |
| `CommandsAdmin` "commands, scripts and phrase checks are added at stages 3 and 4" | The Commands page gets its own port `CommandsEditor` (`listing`, `check`, `save`, `delete`, `set_enabled`, `restore_builtins`, `match`, `translate_drafts`, with `PhraseFinding`, `CommandSaveResult`, `PhraseMatch`); `CommandsAdmin` keeps the running tasks | The page edits `commands.yaml` records and checks CMD-3; the task list belongs to the dispatcher |
| `InputAdmin` voice test | Adds `test_command()` (`CommandTest`) | CMD-4: the recogniser hears one command phrase without the wake phrase; nothing runs |
| `InputAdmin` microphone check | Adds `check_microphone()` (`MicCheck`) | FRS-3: "say something" on the Audio page and the wizard's audio step; the VAD must hear speech and its level must be neither too low nor too high, nothing is kept |
| `LlmAdmin` suggestions | Adds `suggest(texts, source, target, kind)` (`LlmSuggestion`) | LNG-11: phrases and response texts for a language without shipped sets, translated by the LLM for the user to confirm |
| `CommandsEditor` suggestions | Adds `suggestion_source(record)`; `listing()` adds `builtin_set` | LNG-11: what the LLM translates for a command (its English phrases, the shipped English ones or the English translate templates), and whether the command language has shipped phrases |
| `CommandsAdmin` "scripts are added at stage 4" | Own port `ScriptsAdmin` (`listing`, `prepare`, `save`, `delete`, with `ScriptInfo`, `ScriptDraft`) | The script registry on the Commands page: `prepare` shows the full command line and the file's checksum for the two-step confirmation; `save` writes the checksum that was shown and refuses a file changed in between (CMD-11, CMD-15, SEC-4) |
| `AudioHost` without a lock | Adds `lock` (re-entrant) and the lock order: `lock` first, then a holder's own lock | `reinitialize` holds `lock` while it calls the holders; a holder that opened a stream or asked for a device under only its own lock deadlocked with a device change (found live on 2026-12-11). A stream callback takes no lock that is held while the stream closes |
| `CommandsEditor` readiness of a draft | Adds `ready(record)` | CMD-7 before saving: the command editor and the Translate wizard say what a command would lack, for example `no_voice:ru` (no voice for its answer language) |
