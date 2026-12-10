# Tamakamo Voice Assistant

An offline voice assistant for Windows 11. Say "Hey Tamakamo", then a command and, if the command needs it, the text it works on. The app recognises the command, runs it (usually a request to a local LLM in [LM Studio](https://lmstudio.ai/)) and speaks the answer. Speech recognition, the LLM and speech synthesis all run on your computer.

**Status: early development (stage 1 of the implementation plan).** The repository holds the design documents for version 1 and the foundation code: contracts, event bus, settings, log, localisation, component downloads, the process launcher, the system check and the GPU probe. The app does not run yet, and there is nothing to install.

## Planned for version 1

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

## Development

Python 3.12 and [uv](https://docs.astral.sh/uv/) on Windows 11. Dependencies are pinned in `uv.lock`.

```powershell
uv sync
uv run pytest
uv run lint-imports
```

`lint-imports` checks the module boundaries of the architecture (section 3.3); the tests also run it on copies of the code with deliberate violations.

## AI assistance

This project is developed with the help of an AI assistant (Anthropic's Claude), which drafts documents and code under the maintainer's direction. The maintainer reviews the results and decides what is accepted.

## Licence

GPL-3.0-or-later. Third-party components keep their own licences; they will be listed in `THIRD_PARTY_NOTICES`. Models and voices are not part of the app: the setup wizard downloads them from their original sources after you confirm, under their own licences.
