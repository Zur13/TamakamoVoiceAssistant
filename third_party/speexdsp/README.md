# speexdsp 1.2.1

The echo canceller of the app (decision D11) uses speexdsp 1.2.1 by the Xiph.Org Foundation, under the BSD-3-Clause licence: see `COPYING` (copied from the archive).

| | |
|---|---|
| Archive | `speexdsp-1.2.1.tar.gz` |
| Source | https://downloads.xiph.org/releases/speex/speexdsp-1.2.1.tar.gz |
| SHA-256 | `8c777343e4a6399569c72abc38a95b24db56882c83dbdb6c6424a5f4aeb54d3d` (matches the published checksum) |

The DLL is built by the project, never downloaded (D3):

```powershell
powershell -NoProfile -File tools\build_speexdsp.ps1
```

The script checks the archive checksum, unpacks it afresh, and compiles the floating-point build of `libspeexdsp` with MSVC (x64, static runtime, `/Brepro`). The result is `build\speexdsp\libspeexdsp.dll`, which depends only on `KERNEL32.dll`. The same sources and compiler version give the same DLL. The app loads it by full path (architecture 3.3, rule 4).
