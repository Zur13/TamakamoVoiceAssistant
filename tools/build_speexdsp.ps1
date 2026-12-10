# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Builds speexdsp 1.2.1 into build\speexdsp\libspeexdsp.dll for the echo canceller (D3, D11).
# Takes the archive from third_party\speexdsp, checks its SHA-256, unpacks it afresh every time and
# compiles it with MSVC (x64, static runtime, reproducible with /Brepro). Downloads nothing.
#
#   powershell -NoProfile -File tools\build_speexdsp.ps1
[CmdletBinding()]
param([string]$Root)

$ErrorActionPreference = "Stop"
if (-not $Root) { $Root = Join-Path $PSScriptRoot ".." }
$Root = (Resolve-Path -LiteralPath $Root).Path
$archive = Join-Path $Root "third_party\speexdsp\speexdsp-1.2.1.tar.gz"
$expected = "8c777343e4a6399569c72abc38a95b24db56882c83dbdb6c6424a5f4aeb54d3d"
$actual = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLower()
if ($actual -ne $expected) { throw "archive checksum mismatch: $actual" }

$out = Join-Path $Root "build\speexdsp"
$src = Join-Path $out "src"
$obj = Join-Path $out "obj"
$dll = Join-Path $out "libspeexdsp.dll"
# Sources come only from the checked archive; an old folder may have been changed or half unpacked.
if (Test-Path -LiteralPath $out) { Remove-Item -Recurse -Force -LiteralPath $out }
New-Item -ItemType Directory -Force $src, $obj | Out-Null
# tar and the compiler get relative paths, so the project path may contain any characters.
Push-Location -LiteralPath $src
try {
    & tar.exe -xzf $archive
    if ($LASTEXITCODE) { throw "unpacking failed" }
} finally { Pop-Location }

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "MSVC not found: Visual Studio Build Tools with C++ x64 are needed" }
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"

# The library as in libspeexdsp/Makefile.am (with smallft: the floating-point build, win32\config.h).
$s = "..\src\speexdsp-1.2.1"
$sources = ("preprocess", "jitter", "mdf", "fftwrap", "filterbank", "resample", "buffer", "scal", "smallft" |
    ForEach-Object { "$s\libspeexdsp\$_.c" }) -join " "
$cmd = @"
@echo off
call "$vcvars" >nul || exit /b 1
cl /nologo /O2 /MT /LD /Brepro /DHAVE_CONFIG_H /I $s\win32 /I $s\include $sources /Fe..\libspeexdsp.dll /link /Brepro /DEF:$s\win32\libspeexdsp.def /IMPLIB:libspeexdsp.lib || exit /b 1
dumpbin /nologo /dependents ..\libspeexdsp.dll || exit /b 1
exit /b 0
"@
Set-Content -LiteralPath (Join-Path $obj "build.cmd") -Value $cmd -Encoding Default
Push-Location -LiteralPath $obj    # object files go here, not into the sources
try {
    & cmd.exe /c .\build.cmd
    if ($LASTEXITCODE -or -not (Test-Path -LiteralPath $dll)) { throw "compilation failed" }
} finally { Pop-Location }

"DLL: $dll"
"size: $((Get-Item -LiteralPath $dll).Length) bytes"
"SHA-256: $((Get-FileHash -LiteralPath $dll -Algorithm SHA256).Hash.ToLower())"
