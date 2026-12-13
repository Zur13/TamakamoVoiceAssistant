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

## Stage 4: scripts and languages

| Scenario | Automated | Live run |
|---|---|---|
| AC-3 Script with data | `test_acceptance.py::test_ac3_…` over the real modules and process runner: registration in two steps, data with quotes, `&`, `;`, `$( )` and `%PATH%` arrives literally on standard input, a hung script ends at its time limit with `script_timeout`, an edited file waits for a new confirmation, a removed script makes its command not ready; `test_scripts_page.py`: validation, interpreters, checksums, confirmations bound to the file shown | Register a script on the Commands page, make a command for it, say it with data |
| AC-4 Built-in commands | `test_voice_loop.py`: echo, question, repeat during and after an answer, "explain more" during an echo and standalone with data, stop at every stage, manual Stop, replacement, silence resuming, a muted script ending on stop | By voice with LM Studio on and off; manual Stop with loud speakers |
| AC-10 Command language Russian → German | `test_acceptance.py::test_ac10_…`: the shipped German phrases, own commands not ready until German phrases are added, German translate templates | Needs the German command model: switch the command language and say the built-in commands in German |
| AC-14 Responses and cues | `test_voice_loop.py`: standard responses (not recognised, no data, LLM errors) in the primary output language, a cue without a voice, the listening cue only in silence, the intake-closed cue after silence and on barge-in; `test_ui_content.py`: a chosen cue sound plays at once | Hear the cues and responses; change a cue sound on the Responses and cues page |
| AC-16 Translation with explanation | `test_voice_loop_llm.py::test_translation_with_explanation_…`: two voices, no tags in output or history | With LM Studio: "translate into russian" with explanation |
| AC-20 Background script | `test_voice_loop.py`: the request ends at the start, a new command and stop leave it running, a deferred `script_failed`, exit ends it; `test_ui.py`: running tasks and their Stop button | A script that plays music: the main screen lists it, its Stop ends it, the exit confirmation names it |
| AC-21 Already running | `test_voice_loop.py::test_if_running_refuse_and_restart` | Start the same script command twice with each setting |
| V7 Vocabulary, six languages | `test_vocabulary.py`; each model also refuses a made-up word, so a pass is real | All six passed on 2026-12-11: `vosk-small-en-us-0.15`, `vosk-small-ru`, `vosk-small-de-0.15`, `vosk-small-it-0.22`, `vosk-small-es-0.42`, `vosk-small-fr-0.22` (from `tools/dev_models.py`) |

The built-in sets for German, Italian, Spanish and French (`builtin/*.yaml`) and their standard responses
(`responses/*.yaml`) pass the structure and phrase-rule tests, and every word of the sets is in its
command model's vocabulary (V7). How well the phrases are recognised when spoken is a live check.

## Stage 6: installer and release

Built by the "Release" workflow (`tamakamo-installer` artifact); its own checks only confirm that the
staged app imports and starts. Every scenario below is a live run of the installer.

| Scenario | Automated | Live run |
|---|---|---|
| AC-1 First run from the installer | The stage imports and runs on its own (`installer/build.py`); a new profile's wizard proposes everything needed (`test_catalog_shipped.py`) | A standard account without Python, uv, Git or ffmpeg: install without administrator rights, wizard downloads, a spoken request |
| AC-5 Network off | — | Everything but downloads works |
| AC-6 LM Studio stopped | `test_voice_loop.py`: standard responses when the model is unavailable | Stop LM Studio during use and start it again |
| AC-7 Interrupted or damaged download | `test_components.py`: resume and checksum refusal | Cut the network during a wizard download |
| AC-8 Uninstall with all boxes | `test_uninstall.py`: each box, the models folder only by the app's record, the autostart entry | Uninstall with the three boxes checked; nothing of Tamakamo left in the profile |
| AC-12 Installer from a fresh clone | The workflow builds from a clean checkout | Build by `docs/build.md` and run AC-1 with it |

Before the first public release: the licence review of the bundled Intel OpenMP runtime (REL-6,
`THIRD_PARTY_NOTICES.md`), and an upgrade over an older installed version (INS-7).
