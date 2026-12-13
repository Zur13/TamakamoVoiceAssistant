# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Development models: a small catalog and an installation through the app's own component manager.

    uv run python tools/dev_models.py --root D:\\tamakamo-dev

Writes ``<root>\\catalog.json`` (checked by the app's catalog schema: every file with size and SHA-256,
Hugging Face addresses pinned to a commit, a licence class per component) and installs the components
into ``<root>\\models`` with ``ComponentManager``, which checks every file before installing it. Large
files take the SHA-256 Hugging Face publishes for them; small files and the Vosk archive (its source
publishes no SHA-256) are fetched once and hashed, the way the release catalog script will do (DL-13).
This is a development aid for live tests, not the release catalog.
"""

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from tamakamo.components.catalog import parse_catalog
from tamakamo.components.manager import ComponentManager

HF = "https://huggingface.co"
WHISPER_REPO, WHISPER_REV = "Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120"
PIPER_REPO, PIPER_REV = "rhasspy/piper-voices", "b9110752e0ab85cfcf6fc4606b9a08df4c5c1c25"
SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
LOCAL_WAKE_REV = "c7afdec4140319428d91b9895f3a8c1ff6039e9b"
VOSK = "https://alphacephei.com/vosk/models/"
VOSK_EN = VOSK + "vosk-model-small-en-us-0.15.zip"
VOSK_SMALL = [("ru", "ru-RU", "vosk-model-small-ru-0.22"), ("de", "de-DE", "vosk-model-small-de-0.15"),
              ("it", "it-IT", "vosk-model-small-it-0.22"), ("es", "es-ES", "vosk-model-small-es-0.42"),
              ("fr", "fr-FR", "vosk-model-small-fr-0.22")]
"""The other v1 command languages (D7): their vocabularies are what V7 checks the shipped phrases against."""

COMPONENTS = [
    {
        "id": "faster-whisper-small", "kind": "data_recognizer", "engine": "faster_whisper",
        "languages": ["en", "ru", "it", "de", "es", "fr"], "revision": WHISPER_REV,
        "hf": (WHISPER_REPO, WHISPER_REV, "", ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"]),
        "license": {"class": "attribution", "spdx": "MIT", "source": "faster-whisper model list"},
        "modes": [{"device": "cpu", "compute_type": "int8", "default": True}],
    },
    {
        "id": "vosk-small-en-us-0.15", "kind": "command_recognizer", "engine": "vosk", "languages": ["en-US"],
        "url": VOSK_EN, "archive": "zip",
        "license": {"class": "attribution", "spdx": "Apache-2.0", "source": "Vosk models page"},
        "grammar": {"supported": True, "check": "live"},
    },
    *[
        {
            "id": name.replace("vosk-model-", "vosk-"), "kind": "command_recognizer", "engine": "vosk", "languages": [tag],
            "url": VOSK + name + ".zip", "archive": "zip",
            "license": {"class": "attribution", "spdx": "Apache-2.0", "source": "Vosk models page"},
            "grammar": {"supported": True, "check": "live"},
        }
        for _, tag, name in VOSK_SMALL
    ],
    # What listening needs besides the command model: speech detection, the "Hey Tamakamo" keyword
    # spotter and, for the samples recorded in the wizard, the speech embedding (all small).
    {
        "id": "silero-vad", "kind": "vad", "engine": "silero", "languages": [],
        "url": SHERPA + "asr-models/silero_vad.onnx",
        "license": {"class": "attribution", "spdx": "MIT", "source": "Silero VAD, the k2-fsa re-export"},
    },
    {
        "id": "kws-gigaspeech", "kind": "wake_kws", "engine": "sherpa_kws", "languages": [],
        "url": SHERPA + "kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2", "archive": "tar.bz2",
        "license": {"class": "attribution", "spdx": "Apache-2.0", "source": "sherpa-onnx kws-models release"},
    },
    {
        "id": "speech-embedding", "kind": "wake_embedding", "engine": "dtw", "languages": [], "revision": LOCAL_WAKE_REV,
        "url": f"https://raw.githubusercontent.com/st-matskevich/local-wake/{LOCAL_WAKE_REV}/lwake/models/speech-embedding.onnx",
        "license": {"class": "attribution", "spdx": "Apache-2.0", "source": "Google speech embedding, ONNX conversion by local-wake (MIT)"},
        "note": "ONNX conversion by the local-wake project (MIT), pinned commit",
    },
    {
        "id": "piper-ru_ru-denis-medium", "kind": "voice", "engine": "piper", "languages": ["ru-RU"],
        "revision": PIPER_REV,
        "hf": (PIPER_REPO, PIPER_REV, "ru/ru_RU/denis/medium",
               ["ru_RU-denis-medium.onnx", "ru_RU-denis-medium.onnx.json", "MODEL_CARD"]),
        "license": {"class": "open", "spdx": "CC0-1.0", "source": "MODEL_CARD at the pinned commit"},
        "voice": {"name": "denis", "region": "RU", "quality": "medium", "speakers": 1},
    },
    {
        "id": "piper-en_us-joe-medium", "kind": "voice", "engine": "piper", "languages": ["en-US"],
        "revision": PIPER_REV,
        "hf": (PIPER_REPO, PIPER_REV, "en/en_US/joe/medium",
               ["en_US-joe-medium.onnx", "en_US-joe-medium.onnx.json", "MODEL_CARD"]),
        "license": {"class": "open", "spdx": "CC0-1.0", "source": "MODEL_CARD at the pinned commit"},
        "voice": {"name": "joe", "region": "US", "quality": "medium", "speakers": 1},
    },
    {
        "id": "piper-de_de-thorsten-medium", "kind": "voice", "engine": "piper", "languages": ["de-DE"],
        "revision": PIPER_REV,
        "hf": (PIPER_REPO, PIPER_REV, "de/de_DE/thorsten/medium",
               ["de_DE-thorsten-medium.onnx", "de_DE-thorsten-medium.onnx.json", "MODEL_CARD"]),
        "license": {"class": "open", "spdx": "CC0-1.0", "source": "MODEL_CARD at the pinned commit"},
        "voice": {"name": "thorsten", "region": "DE", "quality": "medium", "speakers": 1},
    },
    {
        "id": "piper-it_it-paola-medium", "kind": "voice", "engine": "piper", "languages": ["it-IT"],
        "revision": PIPER_REV,
        "hf": (PIPER_REPO, PIPER_REV, "it/it_IT/paola/medium",
               ["it_IT-paola-medium.onnx", "it_IT-paola-medium.onnx.json", "MODEL_CARD"]),
        "license": {"class": "open", "spdx": "CC0-1.0", "source": "MODEL_CARD at the pinned commit"},
        "voice": {"name": "paola", "region": "IT", "quality": "medium", "speakers": 1},
    },
    {
        "id": "piper-es_es-davefx-medium", "kind": "voice", "engine": "piper", "languages": ["es-ES"],
        "revision": PIPER_REV,
        "hf": (PIPER_REPO, PIPER_REV, "es/es_ES/davefx/medium",
               ["es_ES-davefx-medium.onnx", "es_ES-davefx-medium.onnx.json", "MODEL_CARD"]),
        "license": {"class": "open", "spdx": "CC0-1.0", "source": "MODEL_CARD at the pinned commit"},
        "voice": {"name": "davefx", "region": "ES", "quality": "medium", "speakers": 1},
    },
    {
        "id": "piper-fr_fr-siwis-medium", "kind": "voice", "engine": "piper", "languages": ["fr-FR"],
        "revision": PIPER_REV,
        "hf": (PIPER_REPO, PIPER_REV, "fr/fr_FR/siwis/medium",
               ["fr_FR-siwis-medium.onnx", "fr_FR-siwis-medium.onnx.json", "MODEL_CARD"]),
        "license": {"class": "attribution", "spdx": "CC-BY-4.0", "source": "MODEL_CARD at the pinned commit"},
        "voice": {"name": "siwis", "region": "FR", "quality": "medium", "speakers": 1},
    },
]  # fmt: skip


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "tamakamo-dev"}), timeout=120) as r:
        return r.read()


def _fetch_to(url: str, dest: Path) -> tuple[int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "tamakamo-dev"}), timeout=120) as r, dest.open("wb") as out:
        while chunk := r.read(1 << 20):
            h.update(chunk)
            out.write(chunk)
            size += len(chunk)
    return size, h.hexdigest()


def build_catalog(cache: Path) -> dict:
    components = []
    for spec in COMPONENTS:
        entry = {k: v for k, v in spec.items() if k not in ("hf", "url")}
        files = []
        if "hf" in spec:
            repo, rev, folder, names = spec["hf"]
            tree = json.loads(_get(f"{HF}/api/models/{repo}/tree/{rev}/{folder}".rstrip("/")))
            by_name = {Path(e["path"]).name: e for e in tree}
            for name in names:
                e = by_name[name]
                path = f"{folder}/{name}" if folder else name
                url = f"{HF}/{repo}/resolve/{rev}/{path}"
                sha = (e.get("lfs") or {}).get("oid")
                if sha is None:  # a small file: fetch and hash
                    size, sha = _fetch_to(url, cache / spec["id"] / name)
                else:
                    size = e["size"]
                files.append({"name": name, "url": url, "size": size, "sha256": sha})
        else:
            name = spec["url"].rsplit("/", 1)[1]
            size, sha = _fetch_to(spec["url"], cache / spec["id"] / name)
            files.append({"name": name, "url": spec["url"], "size": size, "sha256": sha})
        entry["files"] = files
        components.append(entry)
        print(f"catalogued {spec['id']}: {sum(f['size'] for f in files) / 1e6:.1f} MB")
    return {"catalog_version": 1, "components": components}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root: Path = args.root
    cache, models = root / "cache", root / "models"
    data = build_catalog(cache)
    catalog = parse_catalog(data)  # the app's schema
    (root / "catalog.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    manager = ComponentManager(catalog, models)
    ids = [c.id for c in catalog.components]
    for component in catalog.components:
        cached = cache / component.id
        if all((cached / f.name).is_file() for f in component.files):
            plan = manager.install_manual(component.id, cached, confirmed=ids)
        else:
            plan = manager.install([component.id], confirmed=ids)
        if not plan.ok:
            print(f"{component.id}: not installed ({plan.reason})")
    manager.wait(3600)
    for cid in ids:
        print(f"{cid}: {manager.state(cid)} {manager.last_error(cid) or ''}")
    manager.close()
    return 0 if all(manager.state(c) == "installed" for c in ids) else 1


if __name__ == "__main__":
    sys.exit(main())
