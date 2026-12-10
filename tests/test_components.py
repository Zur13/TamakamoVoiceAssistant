# SPDX-FileCopyrightText: 2026 Tamakamo Voice Assistant contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Components: catalog schema, confined unpacking, resuming downloads, install, verify (stage 1 exit:
"components install and resume")."""

import copy
import hashlib
import io
import json
import tarfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

import pytest

from tamakamo.components.catalog import Catalog, CatalogError, CatalogFile, Component, License, parse_catalog
from tamakamo.components.downloader import HttpDownloader
from tamakamo.components.installed import InstalledDb
from tamakamo.components.manager import ComponentManager
from tamakamo.components.unpack import UnsafeArchiveError, extract_archive
from tamakamo.contracts.components import GpuProbeResult
from tamakamo.contracts.errors import ProviderError
from tamakamo.core.clock import CancelFlag

SHA = "961d5ff98a17f4aa6de69864d0aa71fa5bac682301d2b5d17a3f24c5c99a46d4"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def direct_downloader() -> HttpDownloader:
    """No system proxy for the local test server."""
    return HttpDownloader(opener=urllib.request.build_opener(urllib.request.ProxyHandler({})), timeout=10)


def make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


# --- catalog --------------------------------------------------------------------------------------

GOOD = {
    "catalog_version": 1,
    "components": [
        {
            "id": "vosk-small-ru-0.22", "kind": "command_recognizer", "engine": "vosk", "languages": ["ru"],
            "files": [{"name": "vosk-model-small-ru-0.22.zip",
                       "url": "https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip",
                       "size": 46236750, "sha256": SHA}],
            "archive": "zip", "license": {"class": "attribution", "spdx": "Apache-2.0", "source": "Vosk models page"},
            "grammar": {"supported": True, "check": "live"}, "verified": True, "recommended": True,
        },
        {
            "id": "piper-en_us-amy-medium", "kind": "voice", "engine": "piper", "languages": ["en-US"],
            "revision": "abc123",
            "files": [{"name": "en_US-amy-medium.onnx", "url": "https://huggingface.co/x/resolve/abc123/a.onnx",
                       "size": 10, "sha256": SHA, "mirrors": ["https://mirror.example/a.onnx"]}],
            "license": {"class": "unknown", "source": "MODEL_CARD"},
            "voice": {"name": "amy", "quality": "medium"},
        },
    ],
    "llm_models": [{"key": "qwen3-14b", "quantization": "Q4_K_M", "context_length": 8192, "vram_mib": 9800}],
}  # fmt: skip


def test_catalog_parses_and_answers_queries() -> None:
    catalog = parse_catalog(GOOD)
    assert catalog.get("vosk-small-ru-0.22").grammar_supported  # type: ignore[union-attr]
    assert catalog.command_languages() == ["ru"]
    voice = catalog.for_language("voice", "en")[0]
    assert voice.app_languages == ("en",) and voice.needs_confirmation  # unknown licence (DL-12)
    assert voice.files[0].sources == ("https://huggingface.co/x/resolve/abc123/a.onnx", "https://mirror.example/a.onnx")
    assert catalog.llm_models[0].vram_mib == 9800


@pytest.mark.parametrize(
    ("mutate", "problem"),
    [
        (lambda c: c["components"][0]["files"][0].pop("sha256"), "sha256"),
        (lambda c: c["components"][0].pop("license"), "license is required"),
        (lambda c: c["components"][0]["license"].update({"class": "free"}), "license.class"),
        (lambda c: c["components"][0].update(languages=["ru", "en"]), "exactly one language"),
        (lambda c: c["components"][1].update(id="vosk-small-ru-0.22"), "duplicate id"),
        (lambda c: c["components"][0]["files"][0].update(url="http://plain"), "https"),
        (lambda c: c["components"][0]["files"][0].update(name="../evil.zip"), "plain file name"),
        (lambda c: c["components"][0].pop("grammar"), "grammar.supported"),
        (lambda c: c["components"][0].update(surprise=1), "unknown fields"),
        (lambda c: c.update(catalog_version=2), "catalog_version"),
    ],
)
def test_catalog_rejects_bad_entries(mutate, problem: str) -> None:  # type: ignore[no-untyped-def]
    data = copy.deepcopy(GOOD)
    mutate(data)
    with pytest.raises(CatalogError) as info:
        parse_catalog(data)
    assert any(problem in p for p in info.value.problems), info.value.problems


# --- unpacking ------------------------------------------------------------------------------------


def test_zip_slip_and_absolute_paths_are_refused(tmp_path: Path) -> None:
    for name in ("../outside.txt", "/abs.txt", "C:/win.txt", "a/../../b.txt"):
        archive = tmp_path / "evil.zip"
        archive.write_bytes(make_zip({name: b"x"}))
        with pytest.raises(UnsafeArchiveError):
            extract_archive(archive, "zip", tmp_path / "out")
    assert not (tmp_path / "outside.txt").exists()


def test_tar_links_are_refused(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tf:
        info = tarfile.TarInfo("model/link")
        info.type = tarfile.SYMTYPE
        info.linkname = "../../etc/passwd"
        tf.addfile(info)
    archive = tmp_path / "evil.tar.bz2"
    archive.write_bytes(buf.getvalue())
    with pytest.raises(UnsafeArchiveError):
        extract_archive(archive, "tar.bz2", tmp_path / "out")


def test_extract_list_takes_only_named_members_to_the_top(tmp_path: Path) -> None:
    archive = tmp_path / "nvidia_cublas_cu12.whl"
    archive.write_bytes(make_zip({
        "nvidia/cublas/bin/cublas64_12.dll": b"dll1",
        "nvidia/cublas/bin/cublasLt64_12.dll": b"dll2",
        "nvidia/cublas/bin/nvblas64_12.dll": b"other",
        "nvidia_cublas_cu12-12.9.2.10.dist-info/LICENSE.txt": b"licence",
    }))  # fmt: skip
    written = extract_archive(archive, "zip", tmp_path / "out", ["cublas64_12.dll", "cublasLt64_12.dll"])
    assert sorted(p.name for p in written) == ["cublas64_12.dll", "cublasLt64_12.dll"]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["cublas64_12.dll", "cublasLt64_12.dll"]
    with pytest.raises(UnsafeArchiveError, match="missing"):
        extract_archive(archive, "zip", tmp_path / "out2", ["cudnn64_9.dll"])


# --- downloader -----------------------------------------------------------------------------------

DATA = bytes(range(256)) * 4096  # 1 MiB


def test_download_checks_and_names_the_file(tmp_path: Path, file_server) -> None:  # type: ignore[no-untyped-def]
    file_server.state.files["/m.bin"] = DATA
    seen: list[tuple[int, int]] = []
    result = direct_downloader().fetch(
        file_server.url("/m.bin"), tmp_path / "m.bin", sha256=sha(DATA), max_size=len(DATA),
        progress=lambda d, t: seen.append((d, t)),
    )  # fmt: skip
    assert result.size == len(DATA) and result.sha256 == sha(DATA) and not result.resumed
    assert (tmp_path / "m.bin").read_bytes() == DATA
    assert not list(tmp_path.glob("*.part*"))
    assert seen[-1] == (len(DATA), len(DATA))


def test_download_resumes_after_a_break_with_range(tmp_path: Path, file_server) -> None:  # type: ignore[no-untyped-def]
    file_server.state.files["/m.bin"] = DATA
    file_server.state.cut_after["/m.bin"] = 300_000
    dl = direct_downloader()
    with pytest.raises(ProviderError):
        dl.fetch(file_server.url("/m.bin"), tmp_path / "m.bin", sha256=sha(DATA), max_size=len(DATA))
    part = tmp_path / "m.bin.part"
    assert part.exists() and 0 < part.stat().st_size <= 300_000
    result = dl.fetch(file_server.url("/m.bin"), tmp_path / "m.bin", sha256=sha(DATA), max_size=len(DATA))
    assert result.resumed and (tmp_path / "m.bin").read_bytes() == DATA
    assert file_server.state.requests[-1][1] == "bytes=300000-"


def test_resume_follows_the_redirect_again(tmp_path: Path, file_server) -> None:  # type: ignore[no-untyped-def]
    """Signed URLs expire; every attempt requests the original URL (DL-3)."""
    file_server.state.files["/signed-2"] = DATA
    file_server.state.redirects["/model"] = file_server.url("/signed-2")
    file_server.state.files["/signed-1"] = DATA
    file_server.state.cut_after["/signed-2"] = 100_000
    dl = direct_downloader()
    with pytest.raises(ProviderError):
        dl.fetch(file_server.url("/model"), tmp_path / "m.bin", sha256=sha(DATA), max_size=len(DATA))
    result = dl.fetch(file_server.url("/model"), tmp_path / "m.bin", sha256=sha(DATA), max_size=len(DATA))
    assert result.resumed
    ranged = [r for p, r in file_server.state.requests if p == "/signed-2" and r]
    assert ranged, "the resumed request did not carry Range through the redirect"


def test_server_ignoring_range_restarts_cleanly(tmp_path: Path, file_server) -> None:  # type: ignore[no-untyped-def]
    file_server.state.files["/m.bin"] = DATA
    file_server.state.cut_after["/m.bin"] = 200_000
    file_server.state.ignore_range.add("/m.bin")
    dl = direct_downloader()
    with pytest.raises(ProviderError):
        dl.fetch(file_server.url("/m.bin"), tmp_path / "m.bin", sha256=sha(DATA), max_size=len(DATA))
    result = dl.fetch(file_server.url("/m.bin"), tmp_path / "m.bin", sha256=sha(DATA), max_size=len(DATA))
    assert not result.resumed and (tmp_path / "m.bin").read_bytes() == DATA


def test_substituted_file_is_detected_and_deleted(tmp_path: Path, file_server) -> None:  # type: ignore[no-untyped-def]
    file_server.state.files["/m.bin"] = DATA
    file_server.state.corrupt.add("/m.bin")
    with pytest.raises(ProviderError) as info:
        direct_downloader().fetch(file_server.url("/m.bin"), tmp_path / "m.bin", sha256=sha(DATA), max_size=len(DATA))
    assert info.value.code == "check_failed"
    assert not list(tmp_path.iterdir())


def test_too_large_and_http_errors_are_distinct(tmp_path: Path, file_server) -> None:  # type: ignore[no-untyped-def]
    file_server.state.files["/m.bin"] = DATA
    with pytest.raises(ProviderError) as info:
        direct_downloader().fetch(file_server.url("/m.bin"), tmp_path / "m.bin", sha256=None, max_size=1000)
    assert info.value.code == "too_large"
    with pytest.raises(ProviderError) as info:
        direct_downloader().fetch(file_server.url("/missing"), tmp_path / "x.bin", sha256=None, max_size=1000)
    assert info.value.code == "http" and info.value.message == "404"
    with pytest.raises(ProviderError) as info:
        direct_downloader().fetch("http://127.0.0.1:1/x", tmp_path / "y.bin", sha256=None, max_size=10)
    assert info.value.code == "host_unreachable"


def test_cancel_keeps_the_partial_file_for_resume(tmp_path: Path, file_server) -> None:  # type: ignore[no-untyped-def]
    file_server.state.files["/m.bin"] = DATA
    token = CancelFlag()

    def progress(done: int, _: int) -> None:
        if done > 100_000:
            token.cancel()

    file_server.state.slow["/m.bin"] = 0.01
    with pytest.raises(ProviderError) as info:
        direct_downloader().fetch(
            file_server.url("/m.bin"), tmp_path / "m.bin", sha256=sha(DATA), max_size=len(DATA), progress=progress, cancel=token
        )
    assert info.value.code == "cancelled"
    assert (tmp_path / "m.bin.part").exists()


# --- manager --------------------------------------------------------------------------------------


def component(cid: str, files: list[CatalogFile], **kw) -> Component:  # type: ignore[no-untyped-def]
    return Component(
        id=cid, kind=kw.pop("kind", "vad"), engine=kw.pop("engine", "onnx"), languages=kw.pop("languages", ()),
        files=tuple(files), license=kw.pop("license", License("attribution", "test")), **kw,
    )  # fmt: skip


@pytest.fixture
def served_catalog(file_server):  # type: ignore[no-untyped-def]
    model_zip = make_zip({"vosk-model-small-xx/am/final.mdl": b"am" * 1000, "vosk-model-small-xx/conf/model.conf": b"conf"})
    file_server.state.files["/vosk.zip"] = model_zip
    file_server.state.files["/vad.onnx"] = DATA
    file_server.state.files["/voice.onnx"] = b"voice" * 100
    file_server.state.files["/voice.onnx.json"] = b'{"audio": {"sample_rate": 22050}}'
    catalog = Catalog((
        component("vosk-small-xx", [CatalogFile("vosk.zip", file_server.url("/vosk.zip"), len(model_zip), sha(model_zip))],
                  kind="command_recognizer", engine="vosk", languages=("xx",), archive="zip",
                  extra={"grammar": {"supported": True}}),
        component("silero-vad", [CatalogFile("silero_vad.onnx", file_server.url("/vad.onnx"), len(DATA), sha(DATA))],
                  revision="r1"),
        component("piper-xx-voice", [
            CatalogFile("voice.onnx", file_server.url("/voice.onnx"), 500, sha(b"voice" * 100)),
            CatalogFile("voice.onnx.json", file_server.url("/voice.onnx.json"), 33, sha(b'{"audio": {"sample_rate": 22050}}')),
        ], kind="voice", engine="piper", languages=("xx",), license=License("unknown", "MODEL_CARD")),
    ))  # fmt: skip
    return catalog


def manager(catalog: Catalog, models: Path, bus=None) -> ComponentManager:  # type: ignore[no-untyped-def]
    return ComponentManager(catalog, models, bus=bus, downloader=direct_downloader())


def test_install_unpacks_registers_and_reports(tmp_path: Path, served_catalog, recording_bus) -> None:  # type: ignore[no-untyped-def]
    models = tmp_path / "models"
    mgr = manager(served_catalog, models, recording_bus)
    plan = mgr.install(["vosk-small-xx", "silero-vad"])
    assert plan.ok, plan
    assert mgr.wait(30)
    assert mgr.state("vosk-small-xx") == "installed" and mgr.state("silero-vad") == "installed"
    folder = mgr.path("vosk-small-xx")
    assert folder == models / "vosk-small-xx" and (folder / "am" / "final.mdl").exists()  # single root flattened
    assert (models / "silero-vad" / "silero_vad.onnx").read_bytes() == DATA
    assert not (models / ".downloads" / "silero-vad").exists()
    record = json.loads((models / "installed.json").read_text(encoding="utf-8"))["components"]["vosk-small-xx"]
    assert record["state"] == "installed" and "am/final.mdl" in record["content"]
    states = [(e.component_id, e.state) for e in recording_bus.of("component.state")]
    assert ("silero-vad", "downloading") in states and states[-1][1] == "installed"
    assert recording_bus.of("component.progress")[-1].done_bytes > 0
    mgr.close()


def test_download_resumes_after_restart(tmp_path: Path, served_catalog, file_server) -> None:  # type: ignore[no-untyped-def]
    """A break leaves the partial file; a new manager (app restart) continues it with Range (DL-3)."""
    models = tmp_path / "models"
    file_server.state.cut_after["/vad.onnx"] = 400_000
    first = manager(served_catalog, models)
    first.install(["silero-vad"])
    assert first.wait(30)
    assert first.state("silero-vad") == "not_installed" and first.last_error("silero-vad") == "host_unreachable"
    assert (models / ".downloads" / "silero-vad" / "silero_vad.onnx.part").exists()
    first.close()

    second = manager(served_catalog, models)
    assert second.install(["silero-vad"]).ok
    assert second.wait(30)
    assert second.state("silero-vad") == "installed"
    vad_requests = [r for p, r in file_server.state.requests if p == "/vad.onnx"]
    assert vad_requests[-1] is not None and vad_requests[-1].startswith("bytes=")
    second.close()


def test_pause_and_resume(tmp_path: Path, served_catalog, file_server) -> None:  # type: ignore[no-untyped-def]
    models = tmp_path / "models"
    file_server.state.slow["/vad.onnx"] = 0.05
    mgr = manager(served_catalog, models)
    mgr.install(["silero-vad"])
    deadline = time.monotonic() + 10
    part = models / ".downloads" / "silero-vad" / "silero_vad.onnx.part"
    while (not part.exists() or part.stat().st_size == 0) and time.monotonic() < deadline:
        time.sleep(0.02)
    mgr.pause("silero-vad")
    assert mgr.wait(10)
    assert mgr.state("silero-vad") == "paused" and part.exists()
    file_server.state.slow.pop("/vad.onnx")
    mgr.resume("silero-vad")
    assert mgr.wait(30)
    assert mgr.state("silero-vad") == "installed"
    mgr.close()


def test_failed_source_falls_back_to_the_mirror(tmp_path: Path, file_server) -> None:  # type: ignore[no-untyped-def]
    file_server.state.files["/mirror/vad.onnx"] = DATA
    file_server.state.fail["/primary/vad.onnx"] = 503
    catalog = Catalog((component("vad", [CatalogFile(
        "vad.onnx", file_server.url("/primary/vad.onnx"), len(DATA), sha(DATA), (file_server.url("/mirror/vad.onnx"),)
    )]),))  # fmt: skip
    mgr = manager(catalog, tmp_path / "models")
    mgr.install(["vad"])
    assert mgr.wait(30) and mgr.state("vad") == "installed"
    mgr.close()


def test_substituted_download_is_not_installed(tmp_path: Path, served_catalog, file_server) -> None:  # type: ignore[no-untyped-def]
    file_server.state.corrupt.add("/vad.onnx")
    mgr = manager(served_catalog, tmp_path / "models")
    mgr.install(["silero-vad"])
    assert mgr.wait(30)
    assert mgr.state("silero-vad") == "not_installed" and mgr.last_error("silero-vad") == "check_failed"
    assert mgr.path("silero-vad") is None
    assert not (tmp_path / "models" / ".downloads" / "silero-vad").exists()
    mgr.close()


def test_verify_finds_damage_and_reinstall_fixes_it(tmp_path: Path, served_catalog) -> None:  # type: ignore[no-untyped-def]
    models = tmp_path / "models"
    mgr = manager(served_catalog, models)
    mgr.install(["silero-vad"])
    assert mgr.wait(30)
    (models / "silero-vad" / "silero_vad.onnx").write_bytes(b"broken")
    assert mgr.verify("silero-vad") == "damaged"
    assert mgr.path("silero-vad") is None
    mgr.install(["silero-vad"])
    assert mgr.wait(30) and mgr.verify("silero-vad") == "installed"
    mgr.close()


def test_outdated_is_decided_by_revision_and_hash(tmp_path: Path, served_catalog) -> None:  # type: ignore[no-untyped-def]
    models = tmp_path / "models"
    mgr = manager(served_catalog, models)
    mgr.install(["silero-vad"])
    assert mgr.wait(30)
    mgr.close()
    old = served_catalog.get("silero-vad")
    newer = Catalog((Component(**{**{f: getattr(old, f) for f in old.__slots__}, "revision": "r2"}),))
    assert manager(newer, models).state("silero-vad") == "outdated"


def test_marked_licences_need_their_own_confirmation(tmp_path: Path, served_catalog) -> None:  # type: ignore[no-untyped-def]
    mgr = manager(served_catalog, tmp_path / "models")
    plan = mgr.install(["piper-xx-voice"])
    assert not plan.ok and plan.reason == "needs_confirmation" and plan.needs_confirmation == ("piper-xx-voice",)
    assert mgr.state("piper-xx-voice") == "not_installed"  # nothing downloaded (DL-2)
    assert mgr.install(["piper-xx-voice"], confirmed=["piper-xx-voice"]).ok
    assert mgr.wait(30) and mgr.state("piper-xx-voice") == "installed"
    mgr.close()


def test_space_and_latin_path_are_checked_first(tmp_path: Path, served_catalog, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    mgr = manager(served_catalog, tmp_path / "models")
    monkeypatch.setattr(mgr, "_free_bytes", lambda: 1000)
    plan = mgr.install(["silero-vad"])
    assert not plan.ok and plan.reason == "no_space" and plan.free_bytes == 1000
    mgr.close()
    cyrillic = manager(served_catalog, tmp_path / "модели")
    assert cyrillic.install(["silero-vad"]).reason == "models_dir_not_latin"
    cyrillic.close()


def test_engine_bounds_make_a_component_unavailable(tmp_path: Path) -> None:
    cublas = component("cublas-12.9.2.10", [CatalogFile("w.whl", "https://x/w.whl", 1, SHA)], kind="gpu_runtime",
                       engine="ctranslate2", min_engine="4.9.2", max_engine="4.9.2", license=License("custom", "NVIDIA"))  # fmt: skip
    catalog = Catalog((cublas,))
    ok = ComponentManager(catalog, tmp_path, engine_versions={"ctranslate2": "4.9.2"})
    other = ComponentManager(catalog, tmp_path, engine_versions={"ctranslate2": "4.10.0"})
    assert ok.available(cublas) and not other.available(cublas)
    assert other.plan(["cublas-12.9.2.10"], confirmed=["cublas-12.9.2.10"]).reason == "unavailable"
    ok.close()
    other.close()


def test_manual_installation_passes_the_same_checks(tmp_path: Path, served_catalog, file_server) -> None:  # type: ignore[no-untyped-def]
    source = tmp_path / "usb" / "nested"
    source.mkdir(parents=True)
    (source / "silero_vad.onnx").write_bytes(DATA)
    mgr = manager(served_catalog, tmp_path / "models")
    assert mgr.install_manual("silero-vad", tmp_path / "usb").ok
    assert mgr.wait(30) and mgr.state("silero-vad") == "installed"
    assert not [p for p, _ in file_server.state.requests if p == "/vad.onnx"]  # offline (INS-10)
    (source / "silero_vad.onnx").write_bytes(b"wrong")
    mgr.delete("silero-vad")
    mgr.install_manual("silero-vad", tmp_path / "usb")
    assert mgr.wait(30) and mgr.last_error("silero-vad") == "check_failed"
    mgr.close()


def test_installed_json_keeps_the_gpu_probe(tmp_path: Path) -> None:
    db = InstalledDb(tmp_path)
    result = GpuProbeResult(ok=False, at="2026-12-10T10:00:00Z", reason="timeout", ctranslate2="4.9.2", cublas="12.9.2.10", driver="621.40")
    db.set_gpu_probe(result)
    assert InstalledDb(tmp_path).gpu_probe() == result
    (tmp_path / "installed.json").write_text("{broken", encoding="utf-8")
    assert InstalledDb(tmp_path).gpu_probe() is None  # an unreadable file only means: check again


def test_parallel_downloads_are_limited_to_two(tmp_path: Path, file_server) -> None:  # type: ignore[no-untyped-def]
    active = 0
    peak = 0
    lock = threading.Lock()
    files = []
    for i in range(4):
        file_server.state.files[f"/f{i}"] = DATA
        files.append(component(f"c{i}", [CatalogFile(f"f{i}.bin", file_server.url(f"/f{i}"), len(DATA), sha(DATA))]))

    class CountingDownloader(HttpDownloader):
        def fetch(self, *a, **kw):  # type: ignore[no-untyped-def]
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.1)
                return super().fetch(*a, **kw)
            finally:
                with lock:
                    active -= 1

    mgr = ComponentManager(Catalog(tuple(files)), tmp_path / "m",
                           downloader=CountingDownloader(opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))))  # fmt: skip
    mgr.install([c.id for c in files])
    assert mgr.wait(30)
    assert peak == 2 and all(mgr.state(c.id) == "installed" for c in files)
    mgr.close()
