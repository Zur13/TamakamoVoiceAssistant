# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the model catalog from its source list (DL-13).

    uv run python tools/build_catalog.py                  # resolve every file and write catalog/catalog.json
    uv run python tools/build_catalog.py --check          # compare catalog.json with the sources; exit 1 on a difference
    uv run python tools/build_catalog.py --reuse OLD.json # take size and SHA-256 of unchanged URLs from an older catalog

``catalog/sources.yaml`` is the hand-kept list; Hugging Face files are pinned to a commit. Large Hugging
Face files take the SHA-256 the repository publishes for them; every other file is downloaded and hashed
while streaming (nothing is kept). The result is checked with the app's own catalog schema. The app reads
only catalog.json, never the sources.
"""

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from tamakamo.components.catalog import parse_catalog

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "catalog" / "sources.yaml"
CATALOG = ROOT / "catalog" / "catalog.json"
HF = "https://huggingface.co"
AGENT = {"User-Agent": "tamakamo-catalog"}
PASSED_THROUGH = ("revision", "archive", "extract", "license", "grammar", "modes", "voice", "note",
                  "recommended", "verified")  # fmt: skip
Known = dict[str, tuple[int, str]]
"""URL -> (size, SHA-256) already resolved."""


def _open(url: str) -> Any:
    return urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=120)


def hash_url(url: str) -> tuple[int, str]:
    digest, size = hashlib.sha256(), 0
    with _open(url) as response:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def resolve_files(source: dict[str, Any], known: Known) -> list[dict[str, Any]]:
    """Name, URL, size and SHA-256 of every file of one source entry."""
    if "huggingface" not in source:
        url = source["url"]
        size, sha = known.get(url) or hash_url(url)
        return [{"name": url.rsplit("/", 1)[1], "url": url, "size": size, "sha256": sha}]
    hub = source["huggingface"]
    repo, revision, folder = hub["repo"], hub["revision"], hub.get("folder") or ""
    urls = {name: f"{HF}/{repo}/resolve/{revision}/{folder + '/' if folder else ''}{name}" for name in hub["files"]}
    tree: dict[str, Any] = {}
    if any(url not in known for url in urls.values()):
        with _open(f"{HF}/api/models/{repo}/tree/{revision}/{folder}".rstrip("/")) as response:
            tree = {Path(entry["path"]).name: entry for entry in json.load(response)}
    files = []
    for name, url in urls.items():
        if url in known:
            size, sha = known[url]
        elif lfs := tree[name].get("lfs"):
            size, sha = tree[name]["size"], lfs["oid"]
        else:
            size, sha = hash_url(url)
        files.append({"name": name, "url": url, "size": size, "sha256": sha})
    return files


def build(sources: dict[str, Any], known: Known, report: bool = True) -> dict[str, Any]:
    components = []
    for source in sources["components"]:
        entry: dict[str, Any] = {key: source[key] for key in ("id", "kind", "engine", "languages")}
        entry["files"] = resolve_files(source, known)
        entry.update({key: source[key] for key in PASSED_THROUGH if key in source})
        components.append(entry)
        if report:
            print(f"{source['id']}: {sum(f['size'] for f in entry['files']) / 1e6:.1f} MB", flush=True)
    catalog = {"catalog_version": 1, "components": components}
    parse_catalog(catalog)  # the app's schema refuses a bad entry here, not on a user's machine
    return catalog


def load_sources(path: Path = SOURCES) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def known_files(path: Path) -> Known:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {f["url"]: (f["size"], f["sha256"]) for c in data["components"] for f in c["files"]}


def differences(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    before = {c["id"]: c for c in old.get("components", [])}
    after = {c["id"]: c for c in new["components"]}
    out = [f"{cid}: only in catalog.json" for cid in before if cid not in after]
    for cid, component in after.items():
        if cid not in before:
            out.append(f"{cid}: missing from catalog.json")
            continue
        out += [f"{cid}: {key} differs" for key in sorted(set(component) | set(before[cid]))
                if component.get(key) != before[cid].get(key)]  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare catalog.json with the sources")
    parser.add_argument("--reuse", type=Path, help="an older catalog whose sizes and hashes are taken for the same URLs")
    args = parser.parse_args(argv)
    known = known_files(args.reuse) if args.reuse else {}
    catalog = build(load_sources(), known)
    if args.check:
        old = json.loads(CATALOG.read_text(encoding="utf-8")) if CATALOG.is_file() else {}
        found = differences(old, catalog)
        for line in found:
            print(line)
        print("catalog.json matches the sources" if not found else f"{len(found)} differences")
        return 1 if found else 0
    CATALOG.write_text(json.dumps(catalog, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {CATALOG.relative_to(ROOT)}: {len(catalog['components'])} components")
    return 0


if __name__ == "__main__":
    sys.exit(main())
