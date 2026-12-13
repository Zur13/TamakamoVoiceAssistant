# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""THIRD_PARTY_NOTICES.md and the automatic licence check (REL-5, REL-6, REL-7).

    uv run python tools/notices.py            # write THIRD_PARTY_NOTICES.md
    uv run python tools/notices.py --check    # fail on an unknown or incompatible licence, or an outdated file

Covers every runtime dependency of the app (not the development tools) as installed from ``uv.lock``.
A licence outside ``ALLOWED`` (compatible with GPL-3.0-or-later) fails; a package whose metadata does not
state one clearly is added to ``KNOWN`` only after reading its licence file.
"""

import argparse
import importlib.metadata as md
import re
import sys
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
NOTICES = ROOT / "THIRD_PARTY_NOTICES.md"
ALLOWED = {"MIT", "MIT-0", "0BSD", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "MPL-2.0", "PSF-2.0",
           "ISC", "Zlib", "CC0-1.0", "GPL-3.0-or-later", "LGPL-2.1-or-later", "LGPL-3.0-or-later"}  # fmt: skip
KNOWN = {
    # package: SPDX expression, read from the licence file where the metadata is unclear
    "certifi": "MPL-2.0",
    "charset-normalizer": "MIT",
    "colorama": "BSD-3-Clause",
    "ctranslate2": "MIT",
    "faster-whisper": "MIT",
    "flatbuffers": "Apache-2.0",
    "h11": "MIT",
    "huggingface-hub": "Apache-2.0",
    "onnxruntime": "MIT",
    "pathvalidate": "MIT",
    "piper-tts": "GPL-3.0-or-later",
    "protobuf": "BSD-3-Clause",
    "psutil": "BSD-3-Clause",
    "pyyaml": "MIT",
    "requests": "Apache-2.0",
    "sherpa-onnx": "Apache-2.0",
    "sherpa-onnx-core": "Apache-2.0",
    "srt": "MIT",
    "tokenizers": "Apache-2.0",
    "tqdm": "MPL-2.0 AND MIT",
    "vosk": "Apache-2.0",  # alphacep/vosk-api COPYING; the wheel metadata names none
    "winrt-runtime": "MIT",
    "winrt-windows-foundation": "MIT",
    "winrt-windows-foundation-collections": "MIT",
    "winrt-windows-media": "MIT",
    "winrt-windows-media-control": "MIT",
}
NATIVE = """\
## Native libraries inside the Python packages

- FFmpeg (in PyAV, `av`): this build includes x264 and x265 and is licensed GPL-2.0-or-later; with libopus
  and libvpx (BSD-3-Clause), dav1d (BSD-2-Clause), SVT-AV1 (BSD-3-Clause-Clear), libwebp (BSD-3-Clause),
  libvmaf (BSD-2-Clause-Patent), libiconv (LGPL-2.1-or-later), oneVPL (MIT), zlib (Zlib) and the MinGW-w64
  runtime libraries (GPL-3.0 with the GCC Runtime Library Exception; winpthreads MIT).
- OpenBLAS (in NumPy): BSD-3-Clause.
- Intel OpenMP runtime `libiomp5md.dll` (in CTranslate2): Intel Simplified Software License.
"""
MODELS = """\
## Models and voices (downloaded by the user, not part of the app)

The app downloads models from their original sources after the user confirms. Their licences:

- Vosk command models (alphacep): Apache-2.0.
- faster-whisper models (Systran conversion of OpenAI Whisper weights): MIT.
- Silero VAD (Silero Team; ONNX re-export by k2-fsa): MIT.
- "Hey Tamakamo" keyword model `sherpa-onnx-kws-zipformer-gigaspeech-3.3M` (k2-fsa, trained on GigaSpeech): Apache-2.0.
- `speech-embedding.onnx` (Google speech embedding): Apache-2.0; converted to ONNX by the local-wake project (MIT).
- Piper voices (rhasspy/piper-voices): each voice's `MODEL_CARD`, kept next to it and shown on the About page,
  states its licence. The voices offered by the catalog are trained on CC0 data, except
  `fr_FR-siwis-medium`, trained on the SIWIS French Speech Synthesis Database (University of Edinburgh),
  CC BY 4.0.
"""


def runtime_packages() -> dict[str, md.Distribution]:
    """Every distribution the app needs at run time on this platform, by normalised name."""
    found: dict[str, md.Distribution] = {}
    queue = ["tamakamo"]
    seen = set()
    while queue:
        name = queue.pop()
        dist = md.distribution(name)
        key = re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
        if key in seen:
            continue
        seen.add(key)
        if key != "tamakamo":
            found[key] = dist
        for line in dist.requires or []:
            requirement = Requirement(line)
            if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
                queue.append(requirement.name)
    return found


def licence_of(key: str, dist: md.Distribution) -> str | None:
    """The package's SPDX expression: ``KNOWN``, else its ``License-Expression``."""
    return KNOWN.get(key) or dist.metadata.get("License-Expression")


def allowed(expression: str) -> bool:
    """``A OR B``: any allowed; ``A AND B``: all allowed (no parentheses in the expressions we meet)."""
    return any(all(part.strip() in ALLOWED for part in option.split(" AND ")) for option in expression.split(" OR "))


def project_url(dist: md.Distribution) -> str:
    for entry in dist.metadata.get_all("Project-URL") or []:
        label, _, url = entry.partition(",")
        if label.strip().lower() in ("homepage", "source", "repository", "source code"):
            return url.strip()
    return dist.metadata.get("Home-page") or f"https://pypi.org/project/{dist.metadata['Name']}/"


def render(packages: dict[str, md.Distribution]) -> str:
    rows = [f"| {dist.metadata['Name']} | {dist.version} | {licence_of(key, dist)} | {project_url(dist)} |"
            for key, dist in sorted(packages.items())]  # fmt: skip
    speex = (ROOT / "third_party" / "speexdsp" / "COPYING").read_text(encoding="utf-8").strip()
    return "\n".join([
        "<!-- Written by tools/notices.py; do not edit by hand. -->",
        "# Third-party notices",
        "",
        "Tamakamo Voice Assistant is licensed under GPL-3.0-or-later (see `LICENSE`). It uses the components "
        "below, each under its own licence. The installer also holds the CPython interpreter (PSF-2.0).",
        "",
        "## Python packages",
        "",
        "| Package | Version | Licence | Project |",
        "|---|---|---|---|",
        *rows,
        "",
        "## Echo canceller: speexdsp 1.2.1 (BSD-3-Clause), built from the sources in `third_party/speexdsp`",
        "",
        "```text",
        speex,
        "```",
        "",
        NATIVE,
        MODELS,
    ])  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    packages = runtime_packages()
    bad = {key: licence_of(key, dist) for key, dist in packages.items()
           if not (licence_of(key, dist) and allowed(licence_of(key, dist) or ""))}  # fmt: skip
    for key, expression in sorted(bad.items()):
        print(f"{key}: licence {expression or 'unknown'} is not allowed (REL-7)")
    if bad:
        return 1
    text = render(packages)
    if args.check:
        current = NOTICES.read_text(encoding="utf-8") if NOTICES.is_file() else ""
        if current.replace("\r\n", "\n") != text:
            print("THIRD_PARTY_NOTICES.md is out of date: run tools/notices.py")
            return 1
        print(f"{len(packages)} packages, all licences allowed, notices up to date")
        return 0
    NOTICES.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {NOTICES.name}: {len(packages)} packages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
