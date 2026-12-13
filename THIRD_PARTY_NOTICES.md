<!-- Written by tools/notices.py; do not edit by hand. -->
# Third-party notices

Tamakamo Voice Assistant is licensed under GPL-3.0-or-later (see `LICENSE`). It uses the components below, each under its own licence. The installer also holds the CPython interpreter (PSF-2.0).

## Python packages

| Package | Version | Licence | Project |
|---|---|---|---|
| anyio | 4.16.0 | MIT | https://github.com/agronholm/anyio |
| av | 19.0.2 | BSD-3-Clause | https://github.com/PyAV-Org/PyAV |
| certifi | 2026.11.20 | MPL-2.0 | https://github.com/certifi/python-certifi |
| cffi | 2.1.1 | MIT-0 | https://github.com/python-cffi/cffi |
| charset-normalizer | 3.5.3 | MIT | https://pypi.org/project/charset-normalizer/ |
| click | 8.5.1 | BSD-3-Clause | https://github.com/pallets/click/ |
| colorama | 0.4.6 | BSD-3-Clause | https://github.com/tartley/colorama |
| comtypes | 1.5.0 | MIT | https://github.com/enthought/comtypes |
| ctranslate2 | 4.9.2 | MIT | https://github.com/OpenNMT/CTranslate2 |
| faster-whisper | 1.2.1 | MIT | https://github.com/SYSTRAN/faster-whisper |
| filelock | 4.4.2 | MIT | https://github.com/tox-dev/filelock |
| flatbuffers | 25.12.19 | Apache-2.0 | https://github.com/google/flatbuffers |
| fsspec | 2026.9.0 | BSD-3-Clause | https://github.com/fsspec/filesystem_spec |
| h11 | 0.16.0 | MIT | https://github.com/python-hyper/h11 |
| hf-xet | 1.8.2 | Apache-2.0 | https://github.com/huggingface/xet-core |
| httpcore2 | 2.18.1 | BSD-3-Clause | https://github.com/pydantic/httpx2 |
| httpx2 | 2.18.1 | BSD-3-Clause | https://github.com/pydantic/httpx2 |
| huggingface_hub | 2.7.0 | Apache-2.0 | https://github.com/huggingface/huggingface_hub |
| idna | 3.21 | BSD-3-Clause | https://github.com/kjd/idna |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | https://numpy.org |
| onnxruntime | 1.32.0 | MIT | https://onnxruntime.ai |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | https://github.com/pypa/packaging |
| pathvalidate | 3.3.1 | MIT | https://github.com/thombashi/pathvalidate |
| piper-tts | 1.9.0 | GPL-3.0-or-later | http://github.com/OHF-voice/piper1-gpl |
| protobuf | 7.37.0 | BSD-3-Clause | https://developers.google.com/protocol-buffers/ |
| psutil | 7.2.2 | BSD-3-Clause | https://github.com/giampaolo/psutil |
| pycaw | 20260927 | MIT | https://github.com/AndreMiras/pycaw |
| pycparser | 3.12 | BSD-3-Clause | https://github.com/eliben/pycparser |
| PyYAML | 6.0.4 | MIT | https://github.com/yaml/pyyaml |
| requests | 2.34.2 | Apache-2.0 | https://github.com/psf/requests |
| sherpa_onnx | 2.0.3 | Apache-2.0 | https://github.com/k2-fsa/sherpa-onnx |
| sherpa-onnx-core | 2.0.3 | Apache-2.0 | https://github.com/k2-fsa/sherpa-onnx |
| sounddevice | 0.5.6 | MIT | https://github.com/spatialaudio/python-sounddevice/ |
| srt | 3.5.3 | MIT | https://github.com/cdown/srt |
| tokenizers | 0.23.3 | Apache-2.0 | https://github.com/huggingface/tokenizers |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | https://tqdm.github.io |
| truststore | 0.10.5 | MIT | https://github.com/sethmlarson/truststore |
| typing_extensions | 4.16.0 | PSF-2.0 | https://github.com/python/typing_extensions |
| urllib3 | 2.8.0 | MIT | https://pypi.org/project/urllib3/ |
| vosk | 0.3.45 | Apache-2.0 | https://github.com/alphacep/vosk-api |
| websockets | 17.4 | BSD-3-Clause | https://github.com/python-websockets/websockets |
| winrt-runtime | 4.2.1 | MIT | https://github.com/pywinrt/pywinrt |
| winrt-Windows.Foundation | 4!10.0.28000.2957 | MIT | https://github.com/pywinrt/pywinrt |
| winrt-Windows.Foundation.Collections | 4!10.0.28000.2957 | MIT | https://github.com/pywinrt/pywinrt |
| winrt-Windows.Media.Control | 4!10.0.28000.2957 | MIT | https://github.com/pywinrt/pywinrt |
| winrt-Windows.Storage.Streams | 4!10.0.28000.2957 | MIT | https://github.com/pywinrt/pywinrt |

## Echo canceller: speexdsp 1.2.1 (BSD-3-Clause), built from the sources in `third_party/speexdsp`

```text
Copyright 2002-2008 	Xiph.org Foundation
Copyright 2002-2008 	Jean-Marc Valin
Copyright 2005-2007	Analog Devices Inc.
Copyright 2005-2008	Commonwealth Scientific and Industrial Research
                        Organisation (CSIRO)
Copyright 1993, 2002, 2006 David Rowe
Copyright 2003 		EpicGames
Copyright 1992-1994	Jutta Degener, Carsten Bormann

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

- Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

- Neither the name of the Xiph.org Foundation nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Native libraries inside the Python packages

- FFmpeg (in PyAV, `av`): this build includes x264 and x265 and is licensed GPL-2.0-or-later; with libopus
  and libvpx (BSD-3-Clause), dav1d (BSD-2-Clause), SVT-AV1 (BSD-3-Clause-Clear), libwebp (BSD-3-Clause),
  libvmaf (BSD-2-Clause-Patent), libiconv (LGPL-2.1-or-later), oneVPL (MIT), zlib (Zlib) and the MinGW-w64
  runtime libraries (GPL-3.0 with the GCC Runtime Library Exception; winpthreads MIT).
- OpenBLAS (in NumPy): BSD-3-Clause.
- Intel OpenMP runtime `libiomp5md.dll` (in CTranslate2): Intel Simplified Software License.

## Models and voices (downloaded by the user, not part of the app)

The app downloads models from their original sources after the user confirms. Their licences:

- Vosk command models (alphacep): Apache-2.0.
- faster-whisper models (Systran conversion of OpenAI Whisper weights): MIT.
- Silero VAD (Silero Team; ONNX re-export by k2-fsa): MIT.
- "Hey Tamakamo" keyword model `sherpa-onnx-kws-zipformer-gigaspeech-3.3M` (k2-fsa, trained on GigaSpeech): Apache-2.0.
- `speech-embedding.onnx` (Google speech embedding): Apache-2.0; converted to ONNX by the local-wake project (MIT).
- Piper voices (rhasspy/piper-voices): each voice's `MODEL_CARD`, kept next to it and shown on the About page,
  states its licence. The voices offered by the catalog are trained on CC0 data, except
  `fr_FR-siwis-medium`, trained on the SIWIS French Speech Synthesis Database (University of Edinburgh),
  CC BY 4.0.
