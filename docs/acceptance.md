<!-- SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Acceptance checklist

The acceptance scenarios of the requirements (section 11) by stage (architecture section 9). For each one
it says what the test suite covers without a microphone, speakers, LM Studio, downloads or the installer,
and what is left for a live run on a development machine. A live run is recorded here with its date and
result.

Test runs that need models or devices are switched on by environment variables:

| Variable | Holds | Runs |
|---|---|---|
| `TAMAKAMO_TEST_MODELS` | A folder with model folders (`vosk-small-<lang>…` or `vosk-model-small-<lang>…`, `faster-whisper-small`, wake and VAD models) | Engine tests and V7, per language whose model is there |
| `TAMAKAMO_TEST_AUDIO` | Recorded phrases | Pipeline tests on real speech |
| `TAMAKAMO_LIVE_AUDIO=1` | — | Player tests that play sound |
| `TAMAKAMO_TEST_TRAY=1` | — | The tray icon test |

## Stage 3: interface

| Scenario | Automated | Live run |
|---|---|---|
| AC-2 Add German | `test_acceptance.py::test_ac2_…`: the Translate wizard's German phrases from the templates, the phrase check, saving, the text test; the download plan in `test_ui_catalog.py` | Languages page: add German as a data language; Components: download; Translate wizard German → English; Commands page voice test "translate from german"; a spoken request |
| AC-13 History | `test_acceptance.py::test_ac13_…` over the real modules: chat records, search, deleting with confirmation, export, "New dialogue", restart, "explain more" source after the restart, clearing with confirmation; `test_app_wiring.py`: no history text in the diagnostic package | Voice requests show date, time and the recognised command; Copy puts the text on the clipboard; "explain more" by voice after restarting the app |
| AC-17 Autostart changed outside | V8 in `test_platform_ui.py` on a scratch registry key: on, disabled the way Task Manager does it, entry removed; the General page reads Windows each time | Task Manager → Startup apps → disable Tamakamo; the General page shows it off with the reason; enable it again from the page |
| AC-18 Interface language | `test_acceptance.py::test_ac18_…`: open pages are told at once, strings switch, built-in titles not edited by the user follow, an edited title stays | Switch ru ↔ en on the General page: the main screen and the tray menu change without a restart |
| AC-25 Main screen | `test_ui.py` with stand-ins: state, devices, level only while asked, pause, Stop, tasks, text requests, history | All indicator states during a voice request; paused, microphone busy and no signal; the level moves with speech and rests while paused; device labels and the missing-device warning |
| FRS-3 Microphone check | `test_wake_samples.py`: the level verdicts, one take without an intake, silence, long speech; `test_ui_settings.py`: the route and its sounds | Audio page (and the wizard's audio step): "Check: say something" passes at a normal voice, says "too quiet" from across the room |
| LNG-11 LLM suggestions | `test_commands_page.py`: the source texts, the phrase check of each suggestion, nothing saved; `test_ui_content.py`: parsing, one request through the service, missing response texts only | With LM Studio and a seventh language (no shipped sets): "Suggest phrases" in the command editor and the Translate wizard, "Suggest the missing texts" on the Responses page |
| V7 Vocabulary | `test_vocabulary.py`: every built-in phrase, reserved word, rendered template and trap word in the command model's vocabulary | Passed for en and ru on 2026-12-11 (`vosk-small-en-us-0.15`, `vosk-small-ru`) |
| V8 Autostart | `test_platform_ui.py` | Covered by AC-17 |

Still to try live from the first live session (2026-12-10): wake sample recording and the control check,
the command voice test, and the fixes made after it (wizard layout, Russian command language, the spoken
check examples, the autostart checkbox, Question as the default request type, the pause in the tray).
