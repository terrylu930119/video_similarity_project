"""Unit and integration tests for source adapters and error classification."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.sources._ytdlp_helpers import classify_http_error, classify_ytdlp_error, temporary_cookie_file
from core.sources.base import (
    AccessDeniedError,
    AuthRequiredError,
    FormatUnavailableError,
    GeoBlockedError,
    NetworkError,
    RateLimitError,
    SessionExpiredError,
    UnavailableError,
)
from core.decode import JobCanceledError
from core.sources.bilibili import BilibiliAdapter, extract_bvid
from core.sources.generic import GenericAdapter
from core.sources.local import LocalFileAdapter, scan_local_directory
from core.sources.registry import SourceRegistry
from core.sources.youtube import YouTubeAdapter, extract_youtube_id


def test_url_id_extractors_and_routing(tmp_path: Path):
    assert extract_youtube_id("https://www.youtube.com/watch?v=YGU9vC7QTDE") == "YGU9vC7QTDE"
    assert extract_youtube_id("https://youtu.be/WIqEWB2eLnI?t=12") == "WIqEWB2eLnI"
    assert extract_youtube_id("https://www.youtube.com/shorts/abcdefghijk") == "abcdefghijk"
    assert extract_bvid("https://www.bilibili.com/video/BV1xx411c7mD?p=2") == "BV1xx411c7mD"

    reg = SourceRegistry()
    assert isinstance(reg.resolve("https://www.youtube.com/watch?v=YGU9vC7QTDE"), YouTubeAdapter)
    assert isinstance(reg.resolve("https://www.bilibili.com/video/BV1xx411c7mD"), BilibiliAdapter)
    dummy = tmp_path / "sample.mp4"
    dummy.write_bytes(b"00")
    assert isinstance(reg.resolve(str(dummy)), LocalFileAdapter)


def test_error_classification():
    import io
    import urllib.error
    assert isinstance(classify_ytdlp_error("Sign in to confirm you're not a bot"), AuthRequiredError)
    assert isinstance(classify_ytdlp_error("cookies are no longer valid", used_auth=True), SessionExpiredError)
    assert isinstance(classify_ytdlp_error("HTTP Error 429: Too Many Requests"), RateLimitError)
    assert isinstance(classify_ytdlp_error("ERROR: unable to download video data: HTTP Error 403: Forbidden"), AccessDeniedError)
    assert isinstance(classify_ytdlp_error("ERROR: [youtube] xyz: The page needs to be reloaded."), AccessDeniedError)
    assert isinstance(classify_ytdlp_error("ERROR: Requested format is not available"), FormatUnavailableError)
    assert isinstance(classify_ytdlp_error("This video is not available in your country"), GeoBlockedError)
    assert isinstance(classify_ytdlp_error("Private video. Sign in if you've been granted access"), UnavailableError)
    assert isinstance(classify_ytdlp_error("Connection timed out"), NetworkError)
    err_567 = classify_ytdlp_error("ERROR: [download] Got error: HTTP Error 567: Unknown Status")
    assert isinstance(err_567, NetworkError)
    assert err_567.code == "network_error"

    assert isinstance(classify_http_error(urllib.error.HTTPError("http://x", 403, "Forbidden", {}, io.BytesIO())), AccessDeniedError)
    assert isinstance(classify_http_error(urllib.error.HTTPError("http://x", 404, "Not Found", {}, io.BytesIO())), UnavailableError)
    assert isinstance(classify_http_error(urllib.error.HTTPError("http://x", 429, "Too Many", {}, io.BytesIO())), RateLimitError)
    assert isinstance(classify_http_error(urllib.error.URLError("dns fail")), NetworkError)


def test_temporary_cookie_file_is_wiped():
    leaked_path: Path | None = None
    with temporary_cookie_file("secret_cookie_line") as p:
        assert p is not None
        leaked_path = Path(p)
        assert leaked_path.exists()
        assert leaked_path.read_text(encoding="utf-8") == "secret_cookie_line"
    assert leaked_path is not None and not leaked_path.exists()


def test_local_adapter_on_corpus_video():
    corpus_sample = Path("benchmarks/corpus/base/base_00.mp4")
    if not corpus_sample.exists():
        pytest.skip("Benchmark corpus not present")
    adapter = LocalFileAdapter()
    meta = adapter.probe(str(corpus_sample))
    assert meta.source_type == "local"
    assert meta.duration > 20.0
    assert meta.width == 1280
    assert meta.height == 720

    acq = adapter.acquire(str(corpus_sample), Path("downloads"))
    assert acq.from_cache is True
    assert Path(acq.file_path).exists()

    found = scan_local_directory("benchmarks/corpus/base")
    assert len(found) >= 8


def test_youtube_subtitle_decoupled_and_429_resilient(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    adapter = YouTubeAdapter()
    opts = adapter._build_opts(str(tmp_path / "out.%(ext)s"), "480p")
    assert opts["writesubtitles"] is False
    assert opts["writeautomaticsub"] is False

    class BoomYDL:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def extract_info(self, url: str, download: bool = False):
            raise RuntimeError("ERROR: Unable to download video subtitles for 'zh-Hant': HTTP Error 429: Too Many Requests")

    import yt_dlp
    monkeypatch.setattr(yt_dlp, "YoutubeDL", BoomYDL)
    txt, lang = adapter._try_fetch_subtitles("https://www.youtube.com/watch?v=D8Ja9TCzD2o", tmp_path, "youtube_D8Ja9TCzD2o")
    assert txt is None and lang is None


def test_youtube_403_cascade_and_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import shutil
    import threading
    corpus_sample = Path("benchmarks/corpus/base/base_00.mp4")
    if not corpus_sample.exists():
        pytest.skip("Benchmark corpus not present")

    adapter = YouTubeAdapter()
    attempts = []

    def fake_attempt(source, out_tmpl, resolution, client_profile=None, prefer_mp4_sort=True, fmt_override=None, **kwargs):
        attempts.append((client_profile, prefer_mp4_sort))
        # Leave a stale .part file to verify cleanup
        (tmp_path / "youtube_RWSUBQyXlaE.mp4.part").write_bytes(b"stale")
        if client_profile != ["android_vr"]:
            if prefer_mp4_sort:
                raise AccessDeniedError("HTTP 403")
            raise FormatUnavailableError("Requested format is not available")
        shutil.copy2(corpus_sample, tmp_path / "youtube_RWSUBQyXlaE.mp4")
        return {"id": "RWSUBQyXlaE", "title": "Recovered Song", "duration": 24.0}

    monkeypatch.setattr(adapter, "_download_attempt", fake_attempt)
    monkeypatch.setattr(adapter, "_try_fetch_subtitles", lambda *a, **kw: (None, None))
    acq = adapter.acquire("https://www.youtube.com/watch?v=RWSUBQyXlaE", tmp_path)
    assert acq.metadata.title == "Recovered Song"
    assert Path(acq.file_path).exists()
    assert not (tmp_path / "youtube_RWSUBQyXlaE.mp4.part").exists()
    assert (["android_vr"], False) in attempts

    ev = threading.Event()
    ev.set()
    with pytest.raises(JobCanceledError):
        adapter.acquire("https://www.youtube.com/watch?v=NewVid12345", tmp_path, cancel_ev=ev)


def test_bilibili_format_fallback_and_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import shutil
    import threading
    import yt_dlp
    corpus_sample = Path("benchmarks/corpus/base/base_00.mp4")
    if not corpus_sample.exists():
        pytest.skip("Benchmark corpus not present")

    seen_formats = []

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=True):
            assert self.opts.get("http_chunk_size") == 2 * 1024 * 1024
            seen_formats.append(self.opts.get("format"))
            if "+" in (self.opts.get("format") or ""):
                raise RuntimeError("ERROR: Requested format is not available")
            shutil.copy2(corpus_sample, tmp_path / "bilibili_BV1xx411c7mD.mp4")
            return {"id": "BV1xx411c7mD", "title": "Bili OK", "duration": 24.0}

    monkeypatch.setattr(yt_dlp, "YoutubeDL", FakeYDL)
    adapter = BilibiliAdapter()
    acq = adapter.acquire("https://www.bilibili.com/video/BV1xx411c7mD", tmp_path)
    assert acq.metadata.canonical_id == "bilibili:BV1xx411c7mD"
    assert len(seen_formats) == 3

    ev = threading.Event()
    ev.set()
    with pytest.raises(JobCanceledError):
        adapter.acquire("https://www.bilibili.com/video/BV1xx411c7mE", tmp_path, cancel_ev=ev)


def test_generic_http_streaming_errors_and_cancel(tmp_path: Path):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    corpus_sample = Path("benchmarks/corpus/base/base_00.mp4")
    if not corpus_sample.exists():
        pytest.skip("Benchmark corpus not present")
    payload = corpus_sample.read_bytes()
    cancel_ev = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            if self.path == "/ok.mp4":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
            else:
                self.send_response(403 if "403" in self.path else 404)
                self.end_headers()

        def do_GET(self):
            if self.path == "/ok.mp4":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path == "/cancel.mp4":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload) * 10))
                self.end_headers()
                self.wfile.write(payload[:1024])
                cancel_ev.set()
            elif self.path == "/403.mp4":
                self.send_response(403)
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        g = GenericAdapter()
        ok_url = f"http://127.0.0.1:{port}/ok.mp4"
        assert g.test_access(ok_url).title == "ok"
        acq = g.acquire(ok_url, tmp_path / "ok")
        assert Path(acq.file_path).exists() and acq.metadata.duration > 20.0

        with pytest.raises(AccessDeniedError):
            g.acquire(f"http://127.0.0.1:{port}/403.mp4", tmp_path / "d403")
        assert not list((tmp_path / "d403").glob("*.part"))

        with pytest.raises(UnavailableError):
            g.acquire(f"http://127.0.0.1:{port}/404.mp4", tmp_path / "d404")
        assert not list((tmp_path / "d404").glob("*.part"))

        with pytest.raises(JobCanceledError):
            g.acquire(f"http://127.0.0.1:{port}/cancel.mp4", tmp_path / "dcan", cancel_ev=cancel_ev)
        assert not list((tmp_path / "dcan").glob("*.part"))
    finally:
        srv.shutdown()
        srv.server_close()


def test_source_test_endpoint_uses_stream_access(monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient
    from backend.main import app
    from backend.deps import registry

    def fail_access(url: str):
        raise AccessDeniedError("串流存取遭平台拒絕 (HTTP 403)")

    monkeypatch.setattr(registry, "test_access", fail_access)
    with TestClient(app) as client:
        r = client.post("/api/sources/youtube/test", json={"url": "https://www.youtube.com/watch?v=RWSUBQyXlaE"})
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is False
        assert body["error_code"] == "access_denied"
