<div align="center">

<img src="src/tamakamo/ui/static/logo.png" alt="" width="140">

# Tamakamo Voice Assistant

**Talk to your local LLM, hands-free and fully offline.**

No push-to-talk, no switching windows, no cloud. Say “Hey Tamakamo”, speak, and hear the answer.<br>
For Windows 11 · English, Russian, German, Italian, Spanish and French · GPL-3.0

[![CI](https://github.com/Zur13/TamakamoVoiceAssistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Zur13/TamakamoVoiceAssistant/actions/workflows/ci.yml)

[Download](#install) · [What you can say](#what-you-can-say) · [Languages](#languages) · [Privacy](#privacy) · [Run from source](#run-from-source)

</div>

---

Keep your hands on your work and ask out loud. The model you loaded in [LM Studio](https://lmstudio.ai/) answers, and you hear it spoken:

> **You:** Hey Tamakamo, question: what is the capital of Italy?<br>
> **Tamakamo:** The capital of Italy is Rome.
>
> **You:** Hey Tamakamo, translate into German: where is the station?<br>
> **Tamakamo:** Wo ist der Bahnhof?
>
> **You:** Hey Tamakamo, explain more.<br>
> **Tamakamo:** “Bahnhof” means a railway station. “Wo ist …?” is the usual way to ask where…
>
> **You:** Hey Tamakamo, stop.<br>
> **Tamakamo:** *stops talking*

## Why Tamakamo

- **Voice from start to finish.** A wake phrase starts a request and the app hears when you have finished. It keeps listening while it talks, so you can say the wake phrase again to stop a long answer or ask the next thing.
- **Offline.** Once the models are downloaded, no internet connection is needed: wake phrase, speech recognition, the language model and speech synthesis all run on your PC.
- **Private.** No account, no cloud service, no analytics. What you ask is never saved as audio.
- **Your own local LLM.** Use whatever model you run in LM Studio. Speech recognition and synthesis run on the CPU, which leaves the graphics card to the model.
- **Six languages.** Give commands in your own language, translate between languages by voice, and hear each part of a mixed-language answer in a voice of its language.
- **Predictable.** Commands come from a closed list that is recognised offline; the language model never decides what your computer does. Your own scripts can be voice commands.

It is a focused voice front end for a local model, not a desktop agent: it does not control your apps or browse the web.

**Status: alpha.** The voice loop, the screens in your browser, the setup wizard and the tray icon work. The installer is new and has had little testing, and tuning on different microphones and rooms is still to come. Answers come from a language model and can be wrong.

## What you can say

Every request starts with the wake phrase, “Hey Tamakamo”. The English commands:

| Command | What happens |
| :--- | :--- |
| “question …” | The local LLM answers |
| “translate into German …”, “translate from Russian …” | Translation by the local LLM |
| “explain more” | More detail on the last answer |
| “repeat” | The last answer again |
| “echo …” | Your words read back, a quick sound check |
| “stop” | Stops the answer |

Each language has its own phrases. You can change them and add commands that run your scripts on the settings pages.

## Languages

| Commands and voice | Status |
| :--- | :--- |
| English, Russian | Tried on real hardware |
| German, Italian, Spanish, French | Included, not yet verified |

The interface is available in English and Russian.

## Install

You need Windows 11 x64, a microphone, speakers or headphones, and [LM Studio](https://lmstudio.ai/) with a model for questions and translation (echo, repeat and stop work without it). The app takes about 0.5 GB of disk, and the models about 0.6 GB for one language or 1.2 GB for all six.

1. Download `TamakamoSetup-<version>.exe` from [Releases](https://github.com/Zur13/TamakamoVoiceAssistant/releases) (alpha builds are marked “Pre-release”). It installs for your user only, with no administrator rights and no Python.
2. The installer is not code-signed yet, so Windows SmartScreen warns about it: choose **More info**, then **Run anyway**. The `.sha256` file next to it lets you check the download.
3. In the setup wizard, pick your languages; it downloads the models after you confirm, from their original sources, and checks every file.
4. Start LM Studio's local server with a model loaded and choose it in the wizard's Language model step.

## Privacy

- **What uses the network:** downloading models when you confirm it, and requests to LM Studio, which by default runs on this computer. If you set the address of another machine, your requests go there.
- **What is stored, on your computer only:** settings, the request and answer history as readable text (you can switch it off or clear it), wake phrase samples if you record them, and a log without request text or answers.
- **One caveat:** the speech engines use Microsoft's ONNX Runtime, which can log diagnostic events to Windows. The app switches this off where the library allows it. The copy inside sherpa-onnx, which detects speech and the wake phrase, has no such switch, so its events follow your Windows diagnostic data setting.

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
