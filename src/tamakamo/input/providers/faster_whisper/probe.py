# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU probe entry point, run as a child process (DL-8, D14).

    python -X utf8 -m tamakamo.input.providers.faster_whisper.probe --model DIR --cublas-dir DIR
           [--compute-type int8_float16] [--language en] [--clip WAV]

Loads cuBLAS by full path, imports ctranslate2, loads the model on the GPU and recognises a short clip.
Without ``--clip`` it uses a synthetic two-second clip, so the app ships no audio file for it.
Success is a model that loads and a recognition that returns; the text does not matter.

The last stdout line is one JSON object: ``{"ok": true, "ctranslate2": …, …}`` with exit code 0, or
``{"ok": false, "stage": …, "error": <exception type>}`` with exit code 3. A crash or hang produces
neither; the parent classifies those from the exit code and its own timeout. The parent never retries
the GPU in a process where it failed (later calls there can hang).
"""

import argparse
import json
import os
import sys
import time
import wave
from pathlib import Path

EXIT_EXCEPTION = 3
SAMPLE_RATE = 16000


def synthetic_clip(seconds: float = 2.0):  # type: ignore[no-untyped-def]
    import numpy as np

    t = np.arange(int(seconds * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    envelope = 0.5 - 0.5 * np.cos(2 * np.pi * t / seconds)
    voice_like = np.sin(2 * np.pi * (140 + 60 * np.sin(2 * np.pi * 3 * t)) * t)
    formant = 0.4 * np.sin(2 * np.pi * 900 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 5 * t))
    rng = np.random.default_rng(7)
    noise = 0.02 * rng.standard_normal(t.size).astype(np.float32)
    return (0.3 * envelope * (voice_like + formant) + noise).astype(np.float32)


def read_wav(path: Path):  # type: ignore[no-untyped-def]
    import numpy as np

    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != SAMPLE_RATE:
            raise ValueError("the probe clip must be 16 kHz mono 16-bit PCM")
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return data.astype(np.float32) / 32768.0


def run(args: argparse.Namespace) -> dict[str, object]:
    os.environ["HF_HUB_OFFLINE"] = "1"  # the probe never touches the network (DL-7)
    stage = "cublas"
    result: dict[str, object] = {"ok": False}
    try:
        if args.cublas_dir:
            from tamakamo.input.providers.faster_whisper.cublas import load_cublas

            load_cublas(Path(args.cublas_dir))
        stage = "import"
        import ctranslate2
        import faster_whisper
        from faster_whisper import WhisperModel

        result.update(ctranslate2=ctranslate2.__version__, faster_whisper=faster_whisper.__version__)
        stage = "audio"
        audio = read_wav(Path(args.clip)) if args.clip else synthetic_clip()
        stage = "load"
        start = time.monotonic()
        model = WhisperModel(
            args.model, device=args.device, compute_type=args.compute_type, cpu_threads=1, local_files_only=True
        )
        result["load_s"] = round(time.monotonic() - start, 2)
        stage = "transcribe"
        start = time.monotonic()
        segments, _ = model.transcribe(audio, language=args.language, beam_size=1, vad_filter=False)
        text = "".join(segment.text for segment in segments)
        result["transcribe_s"] = round(time.monotonic() - start, 2)
        result["chars"] = len(text)
        result["ok"] = True
    except BaseException as exc:  # noqa: BLE001 - the parent needs the failure class, never the text
        result.update(ok=False, stage=stage, error=type(exc).__name__)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="probe", description="faster-whisper GPU probe")
    parser.add_argument("--model", required=True)
    parser.add_argument("--cublas-dir", default="")
    parser.add_argument("--compute-type", default="int8_float16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--language", default="en")
    parser.add_argument("--clip", default="")
    args = parser.parse_args(argv)
    result = run(args)
    print(json.dumps(result), flush=True)
    return 0 if result["ok"] else EXIT_EXCEPTION


if __name__ == "__main__":
    sys.exit(main())
