<!-- SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Building Tamakamo

On Windows 11 x64, from a fresh clone (REL-3). Dependencies are pinned in `uv.lock`; the speexdsp 1.2.1
sources and their checksum are in `third_party/speexdsp`.

## Needed

- [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/) (it provides Python 3.12).
- Visual Studio Build Tools with "Desktop development with C++" (MSVC x64), for the speexdsp DLL.
- [Inno Setup 6](https://jrsoftware.org/isinfo.php), only for the installer.

## Build and test

```
uv sync --locked
powershell -NoProfile -File tools\build_speexdsp.ps1
uv run pytest
uv run lint-imports
uv run python tools/notices.py --check
```

The DLL is built with a static runtime and `/Brepro`, so the same compiler gives the same file.

## Installer

```
uv run python installer/build.py --compile
```

This stages `build\installer\app`: a relocatable CPython (uv downloads it once), the locked runtime
dependencies, the app, `locales`, `builtin`, `responses`, the model catalog, the speexdsp DLL, the licence
and the third-party notices; it checks that the staged app runs on its own, then writes
`build\installer\out\TamakamoSetup-<version>.exe` and its `.sha256`. Without `--compile` it stops after the
checks. No models and no GPU libraries are included; the app downloads them after you confirm.

The installer installs for the current user into `%LOCALAPPDATA%\Programs\Tamakamo`, needs no
administrator rights and no network. Uninstalling asks what else to remove: downloaded models, settings
with commands and scripts, and recordings, logs and history.

## Releases

GitHub Actions builds the installer for every change of it (the `tamakamo-installer` artifact of the
"Release" workflow) and for every version tag `v<version>`, matching the version in `pyproject.toml`. A tag
also creates a **draft** pre-release with the installer and its SHA-256; the maintainer checks it and
publishes it. Before a release: the version in `pyproject.toml`, `tools/build_catalog.py --check`, the
tests, and a run of the installer on a machine without development tools.

The installer is not signed: Windows SmartScreen warns about an unknown publisher ("More info" → "Run
anyway"). Check the SHA-256 of the download against the release page.

## Model catalog and notices

`catalog/catalog.json` comes from `catalog/sources.yaml` through `tools/build_catalog.py`;
`THIRD_PARTY_NOTICES.md` from `tools/notices.py`. Run them after changing models or dependencies.
