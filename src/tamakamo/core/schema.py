# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""A small declarative schema for the user-editable YAML files (D6) and for provider settings (ARC-4).

``Spec.check(value, path, errors)`` returns the normalised value: missing keys get their defaults,
unknown keys are errors (except where a spec allows them). Errors are ``(dotted path, message)``.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from tamakamo.contracts.descriptors import SettingSpec

Errors = list[tuple[str, str]]
MISSING: Any = object()

LANGUAGE_RE = re.compile(r"^[a-z]{2,3}$")


def _type_name(value: Any) -> str:
    return {dict: "mapping", list: "list", str: "text", bool: "true/false", int: "number", float: "number"}.get(
        type(value), type(value).__name__
    )


class Spec:
    default: Any = None

    def check(self, value: Any, path: str, errors: Errors) -> Any:
        raise NotImplementedError

    def default_value(self) -> Any:
        return self.default() if callable(self.default) else self.default


@dataclass
class Str(Spec):
    default: Any = ""
    choices: Sequence[str] | None = None
    pattern: re.Pattern[str] | None = None
    nullable: bool = False
    check_fn: Callable[[str], str | None] | None = None

    def check(self, value: Any, path: str, errors: Errors) -> Any:
        if value is None and self.nullable:
            return None
        if not isinstance(value, str):
            errors.append((path, f"expected text, found {_type_name(value)}"))
            return self.default_value()
        if self.choices is not None and value not in self.choices:
            errors.append((path, f"expected one of {', '.join(self.choices)}, found {value!r}"))
        elif self.pattern is not None and not self.pattern.match(value):
            errors.append((path, f"invalid value {value!r}"))
        elif self.check_fn is not None and (message := self.check_fn(value)):
            errors.append((path, message))
        return value


def Lang(default: str = "en") -> Str:  # noqa: N802 - reads like a type in schemas
    return Str(default=default, pattern=LANGUAGE_RE)


@dataclass
class Num(Spec):
    default: Any = 0
    minimum: float | None = None
    maximum: float | None = None
    integer: bool = False

    def check(self, value: Any, path: str, errors: Errors) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append((path, f"expected a number, found {_type_name(value)}"))
            return self.default_value()
        if self.integer and not isinstance(value, int):
            errors.append((path, "expected a whole number"))
        if self.minimum is not None and value < self.minimum:
            errors.append((path, f"must be at least {self.minimum:g}"))
        if self.maximum is not None and value > self.maximum:
            errors.append((path, f"must be at most {self.maximum:g}"))
        return value


@dataclass
class Bool(Spec):
    default: Any = False

    def check(self, value: Any, path: str, errors: Errors) -> Any:
        if not isinstance(value, bool):
            errors.append((path, f"expected true or false, found {_type_name(value)}"))
            return self.default_value()
        return value


@dataclass
class ListOf(Spec):
    item: Spec = field(default_factory=Str)
    default: Any = list
    min_items: int = 0
    unique: bool = False

    def check(self, value: Any, path: str, errors: Errors) -> Any:
        if not isinstance(value, list):
            errors.append((path, f"expected a list, found {_type_name(value)}"))
            return self.default_value()
        out = [self.item.check(v, f"{path}[{i}]", errors) for i, v in enumerate(value)]
        if len(out) < self.min_items:
            errors.append((path, f"needs at least {self.min_items} item(s)"))
        if self.unique and len({repr(v) for v in out}) != len(out):
            errors.append((path, "items repeat"))
        return out


@dataclass
class MapOf(Spec):
    """A mapping with free keys, each checked by ``key`` and its value by ``value``."""

    value: Spec = field(default_factory=Str)
    key: Str | None = None
    default: Any = dict

    def check(self, value: Any, path: str, errors: Errors) -> Any:
        if not isinstance(value, Mapping):
            errors.append((path, f"expected a mapping, found {_type_name(value)}"))
            return self.default_value()
        out = {}
        for k, v in value.items():
            sub = f"{path}.{k}" if path else str(k)
            if not isinstance(k, str):
                errors.append((sub, "keys must be text"))
                continue
            if self.key is not None:
                self.key.check(k, sub, errors)
            out[k] = self.value.check(v, sub, errors)
        return out


@dataclass
class Obj(Spec):
    """A mapping with known keys; missing keys get defaults; unknown keys are errors unless ``open``."""

    fields: Mapping[str, Spec] = field(default_factory=dict)
    open: bool = False

    def default_value(self) -> Any:
        return {k: s.default_value() for k, s in self.fields.items()}

    def check(self, value: Any, path: str, errors: Errors) -> Any:
        if value is None:
            value = {}
        if not isinstance(value, Mapping):
            errors.append((path, f"expected a mapping, found {_type_name(value)}"))
            return self.default_value()
        out: dict[str, Any] = {}
        for k, spec in self.fields.items():
            sub = f"{path}.{k}" if path else k
            out[k] = spec.check(value[k], sub, errors) if k in value else spec.default_value()
        for k in value:
            if k not in self.fields:
                if self.open:
                    out[k] = value[k]
                else:
                    errors.append((f"{path}.{k}" if path else str(k), "unknown key"))
        return out


@dataclass
class AnyOf(Spec):
    """The first alternative that checks without errors; otherwise the errors of the last one."""

    options: Sequence[Spec] = ()
    default: Any = None

    def check(self, value: Any, path: str, errors: Errors) -> Any:
        last: Errors = []
        for option in self.options:
            attempt: Errors = []
            out = option.check(value, path, attempt)
            if not attempt:
                return out
            last = attempt
        errors.extend(last)
        return self.default_value()


@dataclass
class Opaque(Spec):
    """Any mapping, checked elsewhere (provider settings checked against their descriptor)."""

    default: Any = dict

    def check(self, value: Any, path: str, errors: Errors) -> Any:
        if not isinstance(value, Mapping):
            errors.append((path, f"expected a mapping, found {_type_name(value)}"))
            return self.default_value()
        return dict(value)


# --- provider settings from descriptors -----------------------------------------------------------


def spec_from_settings(specs: Sequence[SettingSpec]) -> Obj:
    """Schema of a provider's ``settings`` from its descriptor (ARC-4)."""
    return Obj({s.id: _spec_from_setting(s) for s in specs})


def _spec_from_setting(s: SettingSpec) -> Spec:
    base: Spec
    if s.kind == "group":
        return spec_from_settings(s.settings)
    if s.kind == "number":
        base = Num(default=s.default if s.default is not None else 0)
    elif s.kind == "flag":
        base = Bool(default=bool(s.default))
    elif s.kind == "choice":
        base = Str(default=s.default, choices=s.choices or None, nullable=s.optional)
    elif s.kind == "language":
        base = Str(default=s.default, pattern=LANGUAGE_RE, nullable=s.optional)
    else:  # string, file, llm_model, secret (a secret's value is a reference, never the secret)
        base = Str(default=s.default if s.default is not None else "", nullable=s.optional)
    if s.multiple:
        return ListOf(item=base, default=list(s.default) if isinstance(s.default, (list, tuple)) else list)
    return base
