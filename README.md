# Tamakamo Voice Assistant

An offline voice assistant for Windows 11. Say "Hey Tamakamo", then a command and, if the command needs it, the text it works on. The app recognises the command, runs it (usually a request to a local LLM in [LM Studio](https://lmstudio.ai/)) and speaks the answer. Speech recognition, the LLM and speech synthesis all run on your computer.

**Status: alpha (0.1.0a1 and later).** Stages 0 to 4 of the implementation plan are done: the voice loop (wake phrase, commands, free speech, answers from a local LLM, speech output with echo cancellation), the main screen and the settings pages in your browser, the setup wizard, the tray icon, autostart, your own scripts as commands, and built-in commands in English, Russian, German, Italian, Spanish and French. Still to come: tuning on real microphones and rooms (stage 5) and the installer with the release model catalog (stage 6). Until then the app runs from the sources, for development and testing.

## Version 1

- Wake phrase detection that keeps listening while the app speaks, so you can interrupt an answer with a new command or "stop".
- Commands from a closed list, recognised offline by Vosk. Command languages in v1: English, Russian, German, Italian, Spanish and French; each language shows whether its recognition has been verified.
- Free speech after the command recognised by faster-whisper, on the GPU or the CPU.
- Answers from a local LLM through LM Studio, spoken with Piper voices; answers that mix languages are spoken with a voice per language.
- Cancellation of the app's own sound in the microphone signal (speexdsp), so the wake phrase is heard over a spoken answer.
- Short interface sounds, which you can choose, that tell you whether a request was taken.
- A local history, on by default, for "repeat" and "explain more"; your own scripts as command actions.
- A tray icon and a settings page in your browser; an installer for the current user, with no Python or terminal needed.

Answers come from a language model and can be wrong.

## Documents

- [Requirements](docs/requirements.md): what version 1 must do, with acceptance scenarios.
- [Architecture](docs/architecture.md): modules, contracts, key flows and the implementation plan.
- [Contracts](docs/contracts/contracts.md): versioning, time, errors at port boundaries and event delivery for the package `tamakamo.contracts`.
- [Building](docs/build.md): tests, the speexdsp library, the installer and releases.
- [Acceptance checklist](docs/acceptance.md): what the tests cover and what needs a run on a real machine.

## Run from source

You need:

- Windows 11 x64 with a microphone and speakers or headphones.
- [Git](https://git-scm.com/), Python 3.12 and [uv](https://docs.astral.sh/uv/).
- [LM Studio](https://lmstudio.ai/) with a model, for the commands that ask a language model (question, translation, "explain more"). Echo, repeat and stop work without it.
- Optional: Visual Studio Build Tools with C++, to build the echo canceller (see [Development](#development)). Without it the app runs without echo cancellation, so through speakers the wake phrase is harder to hear over the app's own speech.

1. Get the code and its dependencies:

   ```
   git clone https://github.com/Zur13/TamakamoVoiceAssistant.git
   cd TamakamoVoiceAssistant
   uv sync
   ```

2. Start the app:

   ```
   uv run python -m tamakamo
   ```

   The first start opens the setup wizard in your browser. Its Components step lists what your languages need (speech recognition, a command model and a voice per language, speech detection and the "Hey Tamakamo" keyword model; a few hundred MB for one language) and downloads it after you confirm, checking every file. Later, the tray icon opens the main screen and the settings. The app runs once per Windows session: starting it again opens the main screen of the running one. In the console where you started it, a typed line is a text request, for example `echo hello` or `question what is the capital of Italy`; `!stop` stops, `!pause` pauses listening and `!quit` exits. `--no-ui` runs the console alone, without tray and pages.

3. To fetch everything at once instead (about 1.1 GB: all six command languages with a voice each), use the catalog from the command line and point the app at that folder:

   ```
   uv run python tools/dev_models.py --root ..\tamakamo-dev
   uv run python -m tamakamo --models-dir ..\tamakamo-dev\models
   ```

4. For the language model, start LM Studio's local server, load a model and choose it on the Language model page (a step of the wizard).

If listening does not start (the main screen says "not configured"), the main screen and the Audio and Wake phrase pages list which models are missing; the Components page shows what is installed. Until listening works, text requests from the main screen or the console still do. The command model is chosen by the command language: with Russian, `vosk-small-ru` must be installed, which step 2 does.

Your settings, commands, scripts, history and wake phrase samples are in `%APPDATA%\Tamakamo`; the log is in `%LOCALAPPDATA%\Tamakamo\logs` and holds no request text, answers or audio.

## Development

Python 3.12 and [uv](https://docs.astral.sh/uv/) on Windows 11. Dependencies are pinned in `uv.lock`.

```powershell
uv sync
uv run pytest
uv run lint-imports
```

`lint-imports` checks the module boundaries of the architecture (section 3.3); the tests also run it on copies of the code with deliberate violations. GitHub Actions runs the tests, the boundary check and the licence check on every change.

The model catalog, `catalog/catalog.json`, is built from `catalog/sources.yaml` by `tools/build_catalog.py` (`--check` hashes every file from its source again, as a weekly workflow does). `THIRD_PARTY_NOTICES.md` is written by `tools/notices.py`; run it after changing dependencies.

The echo canceller needs the speexdsp library, built from the sources in `third_party/speexdsp` (Visual Studio Build Tools with C++):

```powershell
powershell -NoProfile -File tools\build_speexdsp.ps1
```

Live tests with real models are skipped unless these variables are set: `TAMAKAMO_TEST_MODELS` (VAD, wake and command models), `TAMAKAMO_TEST_AUDIO` (recorded test sessions) and `TAMAKAMO_TEST_DEV_MODELS` (the folder `tools/dev_models.py` filled, step 3 of [Run from source](#run-from-source)).

## AI assistance

This project is developed with the help of an AI assistant (Anthropic's Claude), which drafts documents and code under the maintainer's direction. The maintainer reviews the results and decides what is accepted.

## Licence

GPL-3.0-or-later. Third-party components keep their own licences; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Models and voices are not part of the app: the setup wizard downloads them from their original sources after you confirm, under their own licences.
