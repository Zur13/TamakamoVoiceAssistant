# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Install the models of the shipped catalog into a folder, without the setup wizard.

    uv run python tools/dev_models.py --root ..\\tamakamo-dev [--languages en ru]

Writes ``<root>\\catalog.json`` (a copy of ``catalog/catalog.json``) and installs the components into
``<root>\\models`` with the app's ``ComponentManager``, which checks every file's SHA-256. Without
``--languages`` everything is installed; with it, the command models and voices of those languages only
(speech recognition and the listening models are always needed). A development aid: the app itself offers
the same downloads on its Components page. The live tests read this folder (``TAMAKAMO_TEST_DEV_MODELS``).
"""

import argparse
import json
import sys
from pathlib import Path

from tamakamo.components.catalog import parse_catalog
from tamakamo.components.manager import ComponentManager

CATALOG = Path(__file__).resolve().parents[1] / "catalog" / "catalog.json"
PER_LANGUAGE = ("command_recognizer", "voice")


def wanted(components: list, languages: list[str] | None) -> list[str]:
    """Component ids to install: all, or only those of ``languages`` among the per-language kinds."""
    return [c.id for c in components
            if languages is None or c.kind not in PER_LANGUAGE or any(tag.split("-")[0] in languages for tag in c.languages)]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--languages", nargs="+", help="command and voice languages, for example: en ru (default: all)")
    args = parser.parse_args(argv)
    root: Path = args.root
    root.mkdir(parents=True, exist_ok=True)
    text = CATALOG.read_text(encoding="utf-8")
    (root / "catalog.json").write_text(text, encoding="utf-8")
    catalog = parse_catalog(json.loads(text))
    ids = wanted(list(catalog.components), args.languages)
    manager = ComponentManager(catalog, root / "models")
    missing = [cid for cid in ids if manager.state(cid) != "installed"]
    if missing:
        plan = manager.install(missing, confirmed=ids)
        if not plan.ok:
            print(f"not installed: {plan.reason}")
        manager.wait(3600)
    for cid in ids:
        print(f"{cid}: {manager.state(cid)} {manager.last_error(cid) or ''}".rstrip())
    manager.close()
    return 0 if all(manager.state(cid) == "installed" for cid in ids) else 1


if __name__ == "__main__":
    sys.exit(main())
