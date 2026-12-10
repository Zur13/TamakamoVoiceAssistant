# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""``{name}`` substitution (architecture 4.6).

Substitution runs once and inserts plain text that is never parsed again, so braces in user text are
safe; ``{{`` and ``}}`` are literal braces; an unknown name is an error when the template is loaded.
"""

import re
from collections.abc import Iterable, Mapping

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class TemplateError(ValueError):
    """A template is malformed or names an unknown placeholder."""


class Template:
    """A parsed template: literal parts and placeholder names."""

    __slots__ = ("names", "_parts", "text")

    def __init__(self, text: str, allowed: Iterable[str] | None = None) -> None:
        self.text = text
        self._parts: list[tuple[bool, str]] = []  # (is_name, value)
        buf: list[str] = []
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == "{" and text.startswith("{{", i):
                buf.append("{")
                i += 2
            elif ch == "}" and text.startswith("}}", i):
                buf.append("}")
                i += 2
            elif ch == "{":
                end = text.find("}", i + 1)
                name = text[i + 1 : end] if end != -1 else ""
                if end == -1 or not _NAME.fullmatch(name):
                    raise TemplateError(f"malformed placeholder at position {i}; write {{{{ for a literal brace")
                if buf:
                    self._parts.append((False, "".join(buf)))
                    buf = []
                self._parts.append((True, name))
                i = end + 1
            elif ch == "}":
                raise TemplateError(f"single '}}' at position {i}; write }}}} for a literal brace")
            else:
                buf.append(ch)
                i += 1
        if buf:
            self._parts.append((False, "".join(buf)))
        self.names = frozenset(value for is_name, value in self._parts if is_name)
        if allowed is not None:
            unknown = self.names - set(allowed)
            if unknown:
                raise TemplateError(f"unknown placeholder(s): {', '.join(sorted(unknown))}")

    def render(self, values: Mapping[str, object], *, keep_missing: bool = False) -> str:
        """Insert values as plain text. A missing name raises ``KeyError`` unless ``keep_missing``."""
        out: list[str] = []
        for is_name, value in self._parts:
            if not is_name:
                out.append(value)
            elif value in values:
                out.append(str(values[value]))
            elif keep_missing:
                out.append("{" + value + "}")
            else:
                raise KeyError(value)
        return "".join(out)
