# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Provider ``faster_whisper`` (kind ``data_recognizer``, D14): cuBLAS loader and GPU probe entry point.

The recogniser itself comes at stage 2. ``ctypes`` is allowed here only for the cuBLAS loader
(architecture 3.3 rule 4).
"""
