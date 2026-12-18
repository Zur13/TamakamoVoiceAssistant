# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Providers of the input module: engines and pipelines (architecture 3.4)."""

from tamakamo.input.providers import sherpa_runtime

sherpa_runtime.load()  # before any provider imports sherpa-onnx
