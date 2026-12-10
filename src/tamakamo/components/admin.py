# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ComponentsAdmin`` over the component manager: catalog entries as plain data for the pages."""

from urllib.parse import urlsplit

from tamakamo.components.catalog import Component
from tamakamo.components.manager import ComponentManager, InstallPlan
from tamakamo.contracts.components import ComponentInfo, PlanInfo
from tamakamo.contracts.events import ComponentPhase


def _plan(plan: InstallPlan) -> PlanInfo:
    return PlanInfo(plan.ok, plan.component_ids, plan.download_bytes, plan.needed_bytes, plan.free_bytes, plan.reason,
                    plan.needs_confirmation)  # fmt: skip


class ComponentsAdminService:
    """Contract ``ComponentsAdmin``."""

    def __init__(self, manager: ComponentManager) -> None:
        self._manager = manager

    def _info(self, component: Component) -> ComponentInfo:
        hosts = tuple(dict.fromkeys(urlsplit(url).hostname or "" for f in component.files for url in f.sources))
        grammar = component.grammar_supported if component.kind == "command_recognizer" else None
        return ComponentInfo(
            component.id, component.kind, component.engine, component.app_languages, component.download_size,
            component.installed_size, component.license.cls, component.license.spdx, component.license.source,
            component.verified, component.recommended, component.obsolete, component.needs_confirmation,
            self._manager.available(component), tuple(h for h in hosts if h), self._manager.state(component.id),
            self._manager.last_error(component.id), grammar, component.note,
        )  # fmt: skip

    def components(self) -> list[ComponentInfo]:
        return [self._info(c) for c in self._manager.catalog.components]

    def models_dir(self) -> str:
        return str(self._manager.models_dir)

    def plan(self, component_ids: list[str], confirmed: list[str]) -> PlanInfo:
        return _plan(self._manager.plan(component_ids, confirmed))

    def install(self, component_ids: list[str], confirmed: list[str]) -> PlanInfo:
        return _plan(self._manager.install(component_ids, confirmed))

    def pause(self, component_id: str) -> None:
        self._manager.pause(component_id)

    def resume(self, component_id: str) -> None:
        self._manager.resume(component_id)

    def cancel(self, component_id: str) -> None:
        self._manager.cancel(component_id)

    def verify(self, component_id: str) -> ComponentPhase:
        return self._manager.verify(component_id)

    def delete(self, component_id: str) -> None:
        self._manager.delete(component_id)
