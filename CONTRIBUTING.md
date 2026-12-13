<!-- SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Contributing

Thank you for your interest. Tamakamo is in early development; issues and pull requests are welcome.

- **Licence.** Contributions are accepted under the project's licence, GPL-3.0-or-later. New source files
  carry the SPDX header of the existing ones.
- **Design first.** [Requirements](docs/requirements.md) and [architecture](docs/architecture.md) say what
  version 1 does and how. A change that departs from them updates them in the same pull request.
- **Build and test.** See [docs/build.md](docs/build.md). The tests, `lint-imports` and the licence check
  run on every pull request.
- **No personal data.** Never add recordings of voices, logs, history, personal paths or models to the
  repository (REL-8). Test audio is synthetic or permissively licensed.
- **Dependencies** must be compatible with GPL-3.0-or-later; run `tools/notices.py` after changing them.

Parts of this project are written with an AI assistant under the maintainer's direction; contributions made
with such tools are welcome when you have reviewed and understand them.
