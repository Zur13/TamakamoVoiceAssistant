# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``CommandsEditor``: the Commands page over ``commands.yaml`` (CMD-1 ... CMD-4, CMD-6, CMD-7, CMD-17).

Records are edited as the file's mappings. A save is validated as a whole file (the same parser as at
start), the phrase rules of CMD-3 must pass, and more than 100 enabled commands need confirmation; then
the file is written and ``commands.changed`` makes the recogniser reload its phrases without reloading
its model (CMD-1). Built-in commands keep their ids and action types and cannot be deleted (CMD-17).
"""

import copy
import logging
import re
from collections.abc import Callable, Mapping
from typing import Any

from tamakamo.commands.phrase_rules import check_phrases, refused, similarity
from tamakamo.commands.records import BUILTIN_TYPES, CommandsFile, builtin_commands, parse_commands
from tamakamo.contracts.commands import CommandSaveResult, PhraseFinding, PhraseMatch
from tamakamo.contracts.core import EventBus
from tamakamo.contracts.events import CommandsChanged
from tamakamo.contracts.input import PhraseIssue
from tamakamo.core.files import dump_yaml, load_yaml
from tamakamo.core.languages import language_scripts
from tamakamo.core.phrases import is_single_word, normalize

log = logging.getLogger(__name__)

WARN_FROM, CONFIRM_FROM = 31, 101
"""CMD-1: from 31 enabled commands a permanent warning, from 101 a save needs confirmation."""


def _id_from(text: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]
    return base or "command"


class CommandsEditorService:
    """Contract ``CommandsEditor``."""

    def __init__(
        self,
        file: CommandsFile,
        bus: EventBus,
        *,
        language: Callable[[], str],
        builtin_set: Callable[[str], Mapping[str, Any]],
        readiness: Callable[[Any], str | None],
        vocabulary: Callable[[str, list[str]], list[PhraseIssue]] | None = None,
        title: Callable[[str, Mapping[str, str]], str] = lambda key, values: key,
        language_name: Callable[[str], str] = lambda code: code,
    ) -> None:
        self._file = file
        self._bus = bus
        self._language = language
        self._builtin_set = builtin_set
        self._readiness = readiness
        self._vocabulary = vocabulary
        self._title = title
        self._language_name = language_name

    # --- listing (CMD-1, CMD-7, CMD-17, CMD-24) -------------------------------------------------------

    def listing(self) -> Mapping[str, Any]:
        language = self._language()
        parsed = {c.id: c for c in self._file.current.commands}
        commands = []
        enabled = phrases = 0
        for raw in self._file.raw_records():
            record = parsed.get(raw.get("id", ""))
            mine = list((raw.get("phrases") or {}).get(language, []) or [])
            ready = None
            if record is not None:
                ready = "no_phrases" if not mine else self._readiness(record)
                if record.enabled:
                    enabled += 1
                    phrases += len(mine)
            commands.append({"record": raw, "ready": ready, "single_word": [p for p in mine if is_single_word(p)]})
        return {
            "language": language, "commands": commands, "enabled": enabled, "phrases": phrases,
            "warn_from": WARN_FROM, "confirm_from": CONFIRM_FROM,
            "trap_words": bool(self._builtin_set(language).get("trap_words")),
            "builtin_set": bool(self._builtin_set(language).get("commands")),
        }  # fmt: skip

    # --- checks and saves (CMD-1, CMD-3) --------------------------------------------------------------

    def _others(self, command_id: str, records: list[dict[str, Any]]) -> dict[str, list[str]]:
        language = self._language()
        return {r["id"]: list((r.get("phrases") or {}).get(language, []) or []) for r in records
                if r.get("id") != command_id and r.get("enabled", True)}  # fmt: skip

    def _findings(self, record: Mapping[str, Any], records: list[dict[str, Any]]) -> list[PhraseFinding]:
        language = self._language()
        phrases = list((record.get("phrases") or {}).get(language, []) or [])
        reserved = ((self._builtin_set(language).get("commands") or {}).get("stop") or {}).get("reserved", [])
        vocabulary = (lambda ps: self._vocabulary(language, ps)) if self._vocabulary is not None else None  # noqa: E731
        return check_phrases(str(record.get("id", "")), phrases, self._others(str(record.get("id", "")), records),
                             reserved=reserved, vocabulary=vocabulary)  # fmt: skip

    @staticmethod
    def _new_id(record: Mapping[str, Any], records: list[dict[str, Any]]) -> str:
        base = _id_from(str(record.get("title") or "command"))
        taken = {r.get("id") for r in records}
        return base if base not in taken else next(f"{base}_{n}" for n in range(2, 1000) if f"{base}_{n}" not in taken)

    def check(self, record: Mapping[str, Any]) -> tuple[list[str], list[PhraseFinding]]:
        records = self._file.raw_records()
        record = dict(record)
        if not record.get("id"):
            record["id"] = self._new_id(record, records)  # as the save will name it
        merged = [r for r in records if r.get("id") != record.get("id")] + [copy.deepcopy(dict(record))]
        _, errors = parse_commands(load_yaml(dump_yaml({"version": 1, "commands": merged})))
        return [str(e).split(": ", 1)[-1] for e in errors], self._findings(record, records)

    def save(self, record: Mapping[str, Any], original_id: str | None, allow_many: bool = False) -> CommandSaveResult:
        record = copy.deepcopy(dict(record))
        records = self._file.raw_records()
        original = next((r for r in records if r.get("id") == original_id), None) if original_id else None
        if original_id and original is None:
            return CommandSaveResult(False, errors=("no_command",))
        if original is not None and original.get("builtin"):
            record["id"], record["builtin"] = original["id"], True
            record["action"] = {**(record.get("action") or {}), "type": BUILTIN_TYPES[original["id"]][0]}
        else:
            record.pop("builtin", None)
            if not record.get("id"):
                record["id"] = self._new_id(record, records)
            elif record["id"] != original_id and any(r.get("id") == record["id"] for r in records):
                return CommandSaveResult(False, errors=("duplicate_id",))
        others = [r for r in records if r.get("id") != original_id]
        findings = self._findings(record, others)
        if refused(findings):
            return CommandSaveResult(False, record["id"], findings=tuple(findings))
        before = sum(1 for r in records if r.get("enabled", True))
        updated = [record if r.get("id") == original_id else r for r in records] if original is not None else records + [record]
        after = sum(1 for r in updated if r.get("enabled", True))
        if after >= CONFIRM_FROM and after > before and not allow_many:
            return CommandSaveResult(False, record["id"], findings=tuple(findings), needs_confirmation="too_many")
        errors = self._file.save(updated)
        if errors:
            return CommandSaveResult(False, record["id"], tuple(str(e).split(": ", 1)[-1] for e in errors), tuple(findings))
        self._changed()
        log.info("command saved (%s)", "new" if original is None else "edited")
        return CommandSaveResult(True, record["id"], findings=tuple(findings))

    def delete(self, command_id: str) -> bool:
        records = self._file.raw_records()
        target = next((r for r in records if r.get("id") == command_id), None)
        if target is None or target.get("builtin"):
            return False
        if self._file.save([r for r in records if r is not target]):
            return False
        self._changed()
        return True

    def set_enabled(self, command_id: str, enabled: bool, allow_many: bool = False) -> CommandSaveResult:
        records = self._file.raw_records()
        if not any(r.get("id") == command_id for r in records):
            return CommandSaveResult(False, errors=("no_command",))
        count = sum(1 for r in records if r.get("enabled", True) and r.get("id") != command_id) + int(enabled)
        if enabled and count >= CONFIRM_FROM and not allow_many:
            return CommandSaveResult(False, command_id, needs_confirmation="too_many")
        errors = self._file.set_enabled([command_id], enabled)
        if errors:
            return CommandSaveResult(False, command_id, tuple(str(e) for e in errors))
        self._changed()
        return CommandSaveResult(True, command_id)

    def restore_builtins(self, replace_phrases: bool) -> CommandSaveResult:
        """CMD-17: recreate built-in records removed by hand and give them the shipped phrases of the
        command language; the user's own variants are replaced only after confirmation."""
        language = self._language()
        shipped = {r["id"]: r for r in builtin_commands(self._builtin_set(language), language,
                                                         {cid: self._title(f"command.title.{cid}", {}) for cid in BUILTIN_TYPES})}  # fmt: skip
        records = self._file.raw_records()
        by_id = {r.get("id"): r for r in records}
        replaced = []
        for cid, record in shipped.items():
            current = by_id.get(cid)
            if current is None:
                records.append(record)
                continue
            mine = list((current.get("phrases") or {}).get(language, []) or [])
            theirs = list((record.get("phrases") or {}).get(language, []) or [])
            if theirs and mine != theirs:
                replaced.append(cid)
                if replace_phrases:
                    current["phrases"] = {**(current.get("phrases") or {}), language: theirs}
        if replaced and not replace_phrases:
            return CommandSaveResult(False, needs_confirmation="replace_phrases", detail=tuple(replaced))
        errors = self._file.save(records)
        if errors:
            return CommandSaveResult(False, errors=tuple(str(e) for e in errors))
        self._changed()
        return CommandSaveResult(True, detail=tuple(replaced))

    # --- tests (CMD-4) ----------------------------------------------------------------------------------

    def match(self, text: str, matched_command: str | None = None) -> PhraseMatch:
        """The command whose phrase ``text`` is (or ``matched_command``, from the voice test), and the
        nearest phrase of another command with its similarity."""
        language = self._language()
        n = normalize(text)
        candidates = [(c.id, p, normalize(p)) for c in self._file.current.commands if c.enabled for p in c.phrases.get(language, ())]
        exact = next(((cid, p) for cid, p, np in candidates if np == n and n), None)
        own = matched_command or (exact[0] if exact else None)
        scored = sorted(((similarity(n, np), cid, p) for cid, p, np in candidates if cid != own), reverse=True)
        nearest = scored[0] if scored else None
        if own is None and nearest is not None:  # the closest phrase overall is the best guess
            best = max(((similarity(n, np), cid, p) for cid, p, np in candidates), default=None)
            return PhraseMatch(None, None, False, best[1] if best else None, best[2] if best else None,
                               round(best[0], 2) if best else None)  # fmt: skip
        return PhraseMatch(own, exact[1] if exact else None, exact is not None, nearest[1] if nearest else None,
                           nearest[2] if nearest else None, round(nearest[0], 2) if nearest else None)  # fmt: skip

    # --- Translate wizard (CMD-6, LNG-8, LNG-13) ------------------------------------------------------

    def ready(self, record: Mapping[str, Any]) -> str | None:
        if not list((record.get("phrases") or {}).get(self._language(), []) or []):
            return "no_phrases"
        draft = dict(record)
        draft["id"] = draft.get("id") or "draft"
        parsed, errors = parse_commands(load_yaml(dump_yaml({"version": 1, "commands": [copy.deepcopy(draft)]})))
        if parsed is None or errors:
            return None
        command = parsed.get(str(draft["id"]))
        return self._readiness(command) if command is not None else None

    def suggestion_source(self, record: Mapping[str, Any]) -> tuple[str, list[str]]:
        own = [str(p) for p in ((record.get("phrases") or {}).get("en") or []) if str(p).strip()]
        if own:
            return "en", own
        english = self._builtin_set("en")
        shipped = ((english.get("commands") or {}).get(str(record.get("id", ""))) or {}).get("phrases") or []
        if record.get("builtin") and shipped:
            return "en", [str(p) for p in shipped]
        action = record.get("action") or {}
        params = action.get("params") or {}
        if action.get("type") == "llm.translate" and params.get("from") and params.get("to"):
            phrases = self._phrases(str(params["from"]), str(params["to"]), template_language="en")
            if phrases:
                return "en", phrases
        title = str(record.get("title") or "").strip()
        return ("en", [title]) if title else ("en", [])

    def _phrases(self, source: str, target: str, template_language: str | None = None) -> list[str]:
        """Phrases from the translate templates of the command language (or of ``template_language``,
        read as if it were the command language: LNG-11 translates the English ones)."""
        language = self._language()
        spec = self._builtin_set(template_language or language).get("translate") or {}
        names = spec.get("languages") or {}
        if target == language and source in names:
            templates, code, prefix = spec.get("from") or [], source, "from"
        elif source == language and target in names:
            templates, code, prefix = spec.get("to") or [], target, "to"
        else:
            return []  # no template fits: the user types the phrases
        forms = names[code] or {}
        out = []
        for template in templates:
            text = str(template)
            for form, word in forms.items():
                text = text.replace("{" + prefix + "_" + form + "}", str(word))
            if "{" not in text:
                out.append(text)
        return out

    def translate_drafts(self, source: str, target: str, reverse: bool, explain: bool) -> list[dict[str, Any]]:
        drafts = []
        pairs = [(source, target)] + ([(target, source)] if reverse else [])
        for a, b in pairs:
            record: dict[str, Any] = {
                "id": f"translate_{a}_{b}",
                "title": self._title("command.title.translate", {"from": self._language_name(a), "to": self._language_name(b)}),
                "enabled": True,
                "phrases": {self._language(): self._phrases(a, b)},
                "data": {"language": a, "mode": "required"},
                "action": {"type": "llm.translate", "params": {"from": a, "to": b, "explain": explain}},
                "output": {"language": b},
            }
            scripts_a, scripts_b = language_scripts(a), language_scripts(b)
            if scripts_a and scripts_a.isdisjoint(scripts_b):  # LNG-13: an unmarked original keeps its voice
                record["output"]["script_voices"] = {script: a for script in sorted(scripts_a)}
            drafts.append(record)
        return drafts

    def _changed(self) -> None:
        self._bus.publish(CommandsChanged(self._file.version))
