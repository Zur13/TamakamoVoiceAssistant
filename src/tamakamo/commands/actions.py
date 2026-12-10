# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Action type registry and the built-in action types (D16, ARC-16, ARC-17, CMD-5, section 6.9).

The dispatcher knows no specific type: it reads each type's ``ActionTypeInfo`` (``on_replace``,
``current_answer``, ``stops_all``) and calls ``precheck`` and ``run`` through the registry. The built-in
source serves ``core.echo``, ``llm.answer``, ``core.repeat``, ``llm.explain``, ``core.stop``,
``llm.translate`` and ``script.run``.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from tamakamo.commands.records import CommandRecord, CommandSet
from tamakamo.commands.scripts import ScriptRunner, ScriptsFile
from tamakamo.contracts.commands import (
    ActionCall,
    ActionContext,
    ActionDone,
    ActionError,
    ActionEvent,
    ActionSay,
    ActionTypeSource,
    PrecheckCode,
)
from tamakamo.contracts.descriptors import ActionTypeInfo, CommandTemplate, SettingSpec
from tamakamo.contracts.history import HistoryEntry
from tamakamo.contracts.llm import LlmRequest, LlmService
from tamakamo.contracts.version import API_VERSIONS
from tamakamo.core.registry import check_action_types
from tamakamo.core.template import Template

API = API_VERSIONS["actions"]


class Context(ActionContext, Protocol):
    """The dispatcher's context: the contract plus what the built-in types need internally."""

    request_id: str
    command: CommandRecord
    replaces: str | None
    selected: dict[str, Any]

    def interrupt(self, request_id: str) -> None:
        """Close another request's entry as ``interrupted`` at ``script`` (``if_running: restart``)."""
        ...


# --- registry -------------------------------------------------------------------------------------


class ActionRegistry:
    """Types from every ``ActionTypeSource`` by id (ARC-16); versions checked on registration."""

    def __init__(self, sources: Sequence[ActionTypeSource]) -> None:
        self._types: dict[str, tuple[ActionTypeInfo, ActionTypeSource]] = {}
        for source in sources:
            infos = source.types()
            check_action_types(infos)
            for info in infos:
                if info.id in self._types:
                    raise ValueError(f"action type {info.id} registered twice")
                self._types[info.id] = (info, source)

    def info(self, type_id: str) -> ActionTypeInfo | None:
        entry = self._types.get(type_id)
        return entry[0] if entry else None

    def infos(self) -> list[ActionTypeInfo]:
        return [info for info, _ in self._types.values()]

    def precheck(self, call: ActionCall, ctx: ActionContext) -> PrecheckCode | None:
        return self._types[call.action_type][1].precheck(call, ctx)

    def run(self, call: ActionCall, ctx: ActionContext) -> Iterator[ActionEvent]:
        return self._types[call.action_type][1].run(call, ctx)


# --- built-in types -------------------------------------------------------------------------------

_HISTORY = SettingSpec("history", "number", "History exchanges", default=0)
_PROMPT = SettingSpec("prompt", "string", "Prompt template", optional=True)
_MAX_TOKENS = SettingSpec("max_tokens", "number", "Answer length limit", optional=True)

BUILTIN_INFOS = (
    ActionTypeInfo("core.echo", "Echo", API, data_mode="required"),
    ActionTypeInfo("llm.answer", "Question", API, params=(_PROMPT, _HISTORY, _MAX_TOKENS), data_mode="required"),
    ActionTypeInfo("core.repeat", "Repeat", API, data_mode="none", current_answer="rewind"),
    ActionTypeInfo(
        "llm.explain",
        "Explain more",
        API,
        params=(SettingSpec("history", "number", "History exchanges", default=1), _MAX_TOKENS),
        data_mode="optional",
        current_answer="context",
    ),
    ActionTypeInfo("core.stop", "Stop", API, data_mode="none", results=(), stops_all=True),
    ActionTypeInfo(
        "llm.translate",
        "Translate",
        API,
        params=(
            SettingSpec("from", "language", "From"),
            SettingSpec("to", "language", "To"),
            SettingSpec("explain", "flag", "With explanation", default=False),
            SettingSpec("show_original", "flag", "Show the original", default=False),
            _PROMPT,
        ),
        data_mode="required",
    ),
    ActionTypeInfo(
        "script.run",
        "Script",
        API,
        params=(
            SettingSpec("script", "string", "Script"),
            SettingSpec("run", "choice", "Run mode", default="foreground", choices=("foreground", "background")),
            SettingSpec("if_running", "choice", "If already running", default="refuse", choices=("refuse", "restart")),
            SettingSpec("timeout_s", "number", "Time limit of a background run", optional=True),
        ),
        data_mode="optional",
        on_replace="mute",
    ),
)


@dataclass
class LlmEnvironment:
    """What the ``llm.*`` types read besides the call: settings and shipped texts, as callables so a
    settings change applies to the next request."""

    service: LlmService
    output_languages: Callable[[], Sequence[str]]
    primary_data: Callable[[], str]
    script_voices: Callable[[], Mapping[str, str]]
    prompts: Callable[[], Mapping[str, str]]
    """English prompt templates: ``explain``, ``explain_with_data``, ``translate``, ``translate_explain``."""
    english_name: Callable[[str], str]
    commands: Callable[[], CommandSet]


class BuiltinActions:
    """The v1 action type source (contract ``ActionTypeSource``)."""

    def __init__(self, llm: LlmEnvironment | None, scripts: ScriptsFile, runner: ScriptRunner) -> None:
        self._llm = llm
        self._scripts = scripts
        self._runner = runner

    def types(self) -> list[ActionTypeInfo]:
        return list(BUILTIN_INFOS)

    def templates(self) -> list[CommandTemplate]:
        return [CommandTemplate("translate", "Translate", "llm.translate", "required", {"explain": True})]

    def precheck(self, call: ActionCall, ctx: ActionContext) -> PrecheckCode | None:
        c: Context = ctx  # type: ignore[assignment]
        kind = call.action_type
        if kind == "core.repeat":
            if c.current_answer is not None:
                return None
            source = self._last_answer(c)
            if source is None:
                return "no_previous"
            c.selected["repeat"] = source
            return None
        if kind == "script.run":
            script = self._scripts.get(str(call.params.get("script", "")))
            if script is not None and self._runner.is_running(script.id) and call.params.get("if_running", "refuse") == "refuse":
                return "busy"
            return None
        if kind.startswith("llm.") and self._llm is not None:
            if kind == "llm.explain":
                explained = c.current_answer or c.explain_source()
                if explained is None:
                    return "no_previous"
                c.selected["explain"] = explained
            request = self._llm_request(call, c)
            if request is None:
                return "no_previous"
            return self._llm.service.precheck(request)  # type: ignore[return-value]
        return None

    def run(self, call: ActionCall, ctx: ActionContext) -> Iterator[ActionEvent]:
        c: Context = ctx  # type: ignore[assignment]
        kind = call.action_type
        if kind == "core.echo":
            if call.data is not None and call.data.text:
                yield ActionSay(call.data.text, call.data.language)
            yield ActionDone()
        elif kind == "core.stop":
            yield ActionDone()
        elif kind == "core.repeat":
            yield from self._repeat(c)
        elif kind.startswith("llm."):
            yield from self._run_llm(call, c)
        elif kind == "script.run":
            yield from self._runner.run_action(call, c, self._scripts)
        else:
            yield ActionError("failed", f"unknown action type {kind}")

    # --- repeat -----------------------------------------------------------------------------------

    @staticmethod
    def _last_answer(ctx: Context) -> HistoryEntry | None:
        store = getattr(ctx, "store", None)
        if store is None:
            return None
        return store.last_answer(exclude=ctx.replaces)

    @staticmethod
    def _repeat(ctx: Context) -> Iterator[ActionEvent]:
        entry: HistoryEntry | None = ctx.selected.get("repeat")
        if entry is None or entry.answer is None:
            yield ActionError("no_previous")
            return
        for segment in entry.answer.segments:
            yield ActionSay(segment.text, segment.language)
        yield ActionDone()

    # --- llm --------------------------------------------------------------------------------------

    def _llm_request(self, call: ActionCall, ctx: Context) -> LlmRequest | None:
        env = self._llm
        assert env is not None
        command = ctx.command
        primary_out = (env.output_languages() or ["en"])[0]
        answer_language = command.answer_language(env.primary_data(), primary_out)
        params = call.params
        data_text = call.data.text if call.data is not None else ""
        names = {"answer_language": env.english_name(answer_language), "data": data_text}
        history: list[HistoryEntry] = []
        script_voices = dict(command.script_voices)
        prompts = env.prompts()
        if call.action_type == "llm.explain":
            explained: HistoryEntry | None = ctx.selected.get("explain")
            if explained is None:
                return None
            depth = command.history_depth()
            if depth > 1:
                history.extend(ctx.history(depth - 1, before=explained.id))
            history.append(explained)
            if not script_voices:
                source_command = env.commands().get(explained.command_id)
                if source_command is not None:
                    script_voices = dict(source_command.script_voices)
            key = "explain_with_data" if data_text else "explain"
            prompt = Template(prompts.get(key, ""), allowed={"answer_language", "data"}).render(names)
            user_text = data_text
        elif call.action_type == "llm.translate":
            source = str(params.get("from") or (call.data.language if call.data else "") or "")
            target = str(params.get("to") or answer_language)
            answer_language = target
            names.update(
                answer_language=env.english_name(target),
                from_language=env.english_name(source) if source else "the source language",
                to_language=env.english_name(target),
            )
            key = "translate_explain" if params.get("explain") else "translate"
            template = str(params.get("prompt") or prompts.get(key, ""))
            prompt = Template(template, allowed=set(names)).render(names)
            user_text = data_text
        else:  # llm.answer
            depth = command.history_depth()
            if depth:
                history.extend(ctx.history(depth))
            template = str(params.get("prompt") or "")
            prompt = Template(template, allowed={"data", "answer_language"}).render(names) if template else ""
            user_text = data_text
        max_tokens = params.get("max_tokens")
        return LlmRequest(
            user_text=user_text,
            command_prompt=prompt,
            answer_language=answer_language,
            allowed_languages=tuple(env.output_languages()),
            command_script_voices=script_voices,
            global_script_voices=dict(env.script_voices()),
            history=tuple(history),
            max_tokens=max_tokens if isinstance(max_tokens, int) else None,
            action_type=call.action_type,
            request_id=ctx.request_id,
        )

    def _run_llm(self, call: ActionCall, ctx: Context) -> Iterator[ActionEvent]:
        if self._llm is None:
            yield ActionError("llm_unavailable")
            return
        request = self._llm_request(call, ctx)
        if request is None:
            yield ActionError("no_previous")
            return
        got_text = False
        for delta in self._llm.service.stream(request, ctx.cancel):
            if ctx.cancel.cancelled:
                return
            if delta.error:
                yield ActionError(delta.error)
                return
            if delta.text:
                got_text = True
                yield ActionSay(delta.text, delta.language)
        if not got_text and not ctx.cancel.cancelled:
            yield ActionError("llm_empty")
            return
        yield ActionDone()

