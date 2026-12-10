# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Examples for part (c) of the service prompt, built from ``prompt_examples.yaml`` for the profile.

The prototype's tested prompt (90 % lossless tagging on Mistral Small 3.2, against 62–67 % without
examples) teaches the tag format by example. Its examples were Russian with English and Italian; here
they are built for any answer language A and the next output languages B1, B2 that have data:

- ``inline``: ", like this: <A>The word </A><B1>grazie</B1><A> means "thank you".</A>", or "." without
  another language with data, so the rule sentence always ends;
- ``dialogues``: "Examples:" with a mixed answer (needs B2), an answer in A alone, an answer in B1 because
  the user asks for it.

Without data for the answer language part (c) states the rules without examples.
"""

from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from tamakamo.core.files import load_yaml_file
from tamakamo.core.template import Template

EXAMPLES_FILE = Path(__file__).with_name("prompt_examples.yaml")
_NAMES = {f"{k}_{x}" for k in ("thanks", "station", "in", "In") for x in ("a", "b1", "b2")}


@lru_cache(maxsize=1)
def _data(path: Path = EXAMPLES_FILE) -> Mapping[str, Any]:
    return load_yaml_file(path).data.get("languages", {})


def _values(data: Mapping[str, Any], a: str, others: Sequence[str]) -> dict[str, str]:
    values: dict[str, str] = {}
    for slot, code in (("a", a), *zip(("b1", "b2"), others, strict=False)):
        values[f"thanks_{slot}"] = data[code]["thanks"]
        values[f"station_{slot}"] = data[code]["station"]
        phrase = data[a]["in"].get(code, "")
        values[f"in_{slot}"] = phrase
        values[f"In_{slot}"] = phrase[:1].upper() + phrase[1:]
    return values


def _fill(text: str, values: Mapping[str, str]) -> str:
    return Template(text, allowed=_NAMES).render(values)


def _tagged(segments: Sequence[Sequence[str]], codes: Mapping[str, str], values: Mapping[str, str]) -> str:
    return "".join(f"<{codes[part]}>{_fill(text, values)}</{codes[part]}>" for part, text in segments)


def build(answer: str, languages: Sequence[str]) -> tuple[str, str]:
    """(inline example, dialogues) for answer language ``answer`` and the output ``languages``."""
    data = _data()
    if answer not in data:
        return ".", ""
    others = [code for code in languages if code != answer and code in data and code in data[answer]["in"]][:2]
    a = data[answer]
    values = _values(data, answer, others)
    codes = {"A": answer, **dict(zip(("B1", "B2"), others, strict=False))}
    inline = "."  # without another language: the rule sentence just ends
    if others:
        inline = ", like this: " + _tagged(a["word_means"], codes, values)
    lines = ["Examples:"]
    if len(others) >= 2:
        lines += [f"User: {_fill(a['ask_station'], values)}", f"Assistant: {_tagged(a['answer_station'], codes, values)}"]
    lines += [f"User: {a['ask_colosseum']}", f"Assistant: <{answer}>{a['colosseum']}</{answer}>"]
    if others:
        b1 = others[0]
        lines += [f"User: {_fill(a['ask_only'], values)}", f"Assistant: <{b1}>{data[b1]['capital']}</{b1}>"]
    return inline, "\n" + "\n".join(lines)
