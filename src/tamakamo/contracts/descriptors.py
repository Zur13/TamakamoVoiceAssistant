# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Provider descriptors and action type descriptions (architecture 5.3, ARC-4, ARC-5, ARC-16).

A descriptor is data, readable without creating the provider. The wizard and the settings pages build
their forms from it; ``core`` applies the online rules (ARC-10) and checks ``api`` against
``API_VERSIONS``; ``components`` learns what to download from ``requires_components``.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from tamakamo.contracts.common import DataMode
from tamakamo.contracts.version import ProviderKind

SettingKind = Literal["string", "number", "flag", "choice", "language", "file", "llm_model", "secret", "group"]
Locality = Literal["local", "online"]


@dataclass(frozen=True, slots=True)
class SettingSpec:
    """One declarative setting of a provider, pipeline or action type.

    ``title`` is English; the interface translates it by the key ``settings.<owner id>.<id>`` when the
    locale has one. ``choices`` applies to ``choice``; ``settings`` holds the children of a ``group``.
    ``advanced`` settings are hidden behind "Advanced". ``multiple``: a list of values of this kind.
    """

    id: str
    kind: SettingKind
    title: str = ""
    default: Any = None
    optional: bool = False
    advanced: bool = False
    multiple: bool = False
    choices: tuple[str, ...] = ()
    settings: tuple["SettingSpec", ...] = ()


@dataclass(frozen=True, slots=True)
class ProviderDescriptor:
    """Self-description of a provider (ARC-4) or an audio pipeline (D12).

    ``uses`` (pipelines only) lists the engine kinds the pipeline takes from the registry.
    ``capabilities`` of a pipeline add wizard steps: ``wake_samples``, ``closed_command_list``,
    ``data_recording``; a pipeline without a capability lacks those steps (ARC-14).
    """

    id: str
    kind: ProviderKind
    api: int
    title: str
    locality: Locality = "local"
    capabilities: tuple[str, ...] = ()
    settings: tuple[SettingSpec, ...] = ()
    requires_components: tuple[str, ...] = ()
    uses: tuple[ProviderKind, ...] = ()


OnReplace = Literal["cancel", "mute"]
CurrentAnswerUse = Literal["none", "rewind", "context"]
ResultKind = Literal["say", "show"]


@dataclass(frozen=True, slots=True)
class ActionTypeInfo:
    """Registration of one action type (ARC-16).

    ``on_replace``: ``cancel`` or ``mute`` (``script.run`` mutes a foreground run).
    ``current_answer``: ``rewind`` (``core.repeat``), ``context`` (``llm.explain``) or ``none``.
    ``stops_all``: only ``core.stop``. ``ready`` False with ``not_ready_reason`` (CMD-7):
    ``no_component``, ``no_phrases``, ``no_provider`` or ``invalid``. A command's own readiness adds
    ``no_voice:<language>`` (no voice for its answer language), ``no_script`` and ``script_changed``.
    """

    id: str
    title: str
    api: int
    params: tuple[SettingSpec, ...] = ()
    data_mode: DataMode = "required"
    results: tuple[ResultKind, ...] = ("say", "show")
    ready: bool = True
    not_ready_reason: str | None = None
    on_replace: OnReplace = "cancel"
    current_answer: CurrentAnswerUse = "none"
    stops_all: bool = False


@dataclass(frozen=True, slots=True)
class CommandTemplate:
    """A ready-made command an action type source offers (Translate wizard, future extensions)."""

    id: str
    title: str
    action_type: str
    data_mode: DataMode
    params: Mapping[str, Any] = field(default_factory=dict)
