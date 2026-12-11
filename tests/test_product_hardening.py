"""Product hardening regression tests for V4.1."""

from __future__ import annotations

import csv
import io
import json
import shutil
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.db import Database
from backend.main import app
from backend.services.job_manager import JobManager
from backend.services.media_service import MediaService
from core.cache import FeatureCache
from core.decode import JobCanceledError
from core.pipeline import VideoSimilarityEngine


def test_cache_isolation_and_atomic_concurrent_save(tmp_path: Path):
    b0 = Path("benchmarks/corpus/base/base_00.mp4")
    if not b0.exists():
        pytest.skip("Benchmark corpus not present")

    v1 = tmp_path / "clip.mp4"
    shutil.copy2(b0, v1)

    eng = VideoSimilarityEngine(cache_dir=tmp_path / "cache")
    k_a = eng._config_tag(1.0, subtitle_text="WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nHello", subtitle_lang="en")
    k_b = eng._config_tag(1.0, subtitle_text="WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nHello", subtitle_lang="zh-TW")
    k_c = eng._config_tag(1.0, subtitle_text="WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nWorld", subtitle_lang="en")
    assert len({k_a, k_b, k_c}) == 3

    # Atomic concurrent save of identical feature bundle
    fc = FeatureCache(tmp_path / "atomic_cache")
    dummy_feat = {
        "meta": {"duration": 5.0},
        "visual_embs": np.ones((4, 384), dtype=np.float32),
        "visual_ts": np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32),
        "video_desc": np.ones((384,), dtype=np.float32),
        "fp": np.ones((10, 24), dtype=np.float32),
        "fp_ts": np.arange(10, dtype=np.float32),
        "pann": np.empty((0, 2048), dtype=np.float32),
        "pann_ts": np.empty((0,), dtype=np.float32),
        "text_embs": None,
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda _: fc.save("same_key", dummy_feat), range(4)))
    assert all(p.exists() for p in paths)
    assert fc.load("same_key") is not None
    assert list((tmp_path / "atomic_cache").glob("*.tmp.npz")) == []


def test_cooperative_cancellation_aborts_extract(tmp_path: Path):
    b0 = Path("benchmarks/corpus/base/base_00.mp4")
    if not b0.exists():
        pytest.skip("Benchmark corpus not present")
    eng = VideoSimilarityEngine(cache_dir=tmp_path / "cache")
    ev = threading.Event()
    ev.set()
    with pytest.raises(JobCanceledError):
        eng.extract_features(str(b0), cancel_ev=ev)


def test_crash_recovery_and_legacy_db_backfill(tmp_path: Path):
    db_file = tmp_path / "legacy.db"
    db = Database(db_file)

    # Simulate interrupted running job from prior process crash
    db.upsert_media({
        "id": "m_ref", "source_type": "local", "source_uri": "a.mp4",
        "canonical_id": "local:a", "title": "A", "status": "ready",
    })
    db.upsert_media({
        "id": "m_tgt", "source_type": "local", "source_uri": "b.mp4",
        "canonical_id": "local:b", "title": "B", "status": "ready",
    })
    # Re-upserting with pending_download when file_path exists must NOT clobber ready
    db.upsert_media({
        "id": "m_ref2", "source_type": "youtube", "source_uri": "https://youtu.be/x",
        "canonical_id": "yt:x", "title": "YT", "file_path": __file__, "status": "ready",
    })
    m_after = db.upsert_media({
        "id": "m_ref2_dup", "source_type": "youtube", "source_uri": "https://youtu.be/x",
        "canonical_id": "yt:x", "title": "YT", "status": "pending_download",
    })
    assert m_after["status"] == "ready"

    job = db.create_job(
        {"id": "j_stuck", "mode": "one_to_many", "pipeline_mode": "multimodal", "status": "running", "ref_media_id": "m_ref", "total_pairs": 1},
        [{"id": "j_stuck_ref", "media_id": "m_ref", "role": "ref", "status": "running"},
         {"id": "j_stuck_t0", "media_id": "m_tgt", "role": "target", "status": "queued"}],
    )
    assert job["status"] == "running"
    recovered = db.recover_stale_jobs()
    assert recovered == 1
    after = db.get_job("j_stuck")
    assert after["status"] == "failed"
    assert all(it["error_code"] == "interrupted_restart" for it in after["items"])

    # Legacy pre-V4.0 comparison_results row with empty modalities_json
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute(
            """
            INSERT INTO comparison_results (
                id, job_id, ref_media_id, target_media_id,
                overall_score, visual_score, audio_score, text_score,
                match_type, audio_available, text_meaningful, modalities_json,
                review_status, review_note, created_at
            ) VALUES ('r_old', 'j_stuck', 'm_ref', 'm_tgt', 85.0, 90.0, 0.0, 0.0, 'visual_match_only', 0, 0, '{}', 'unreviewed', '', ?)
            """,
            (int(time.time()),),
        )
        conn.commit()
    res = db.get_result("r_old")
    assert res is not None
    assert res["modalities"]["audio"]["available"] is False
    assert res["modalities"]["audio"]["score"] is None
    assert res["modalities"]["text"]["available"] is False
    assert res["modalities"]["text"]["score"] is None


def test_modality_failure_isolation(tmp_path: Path):
    b0 = Path("benchmarks/corpus/base/base_00.mp4")
    if not b0.exists():
        pytest.skip("Benchmark corpus not present")
    eng = VideoSimilarityEngine(cache_dir=tmp_path / "cache")
    with patch("core.pipeline.extract_band_fingerprint", side_effect=RuntimeError("boom audio")), \
         patch("core.pipeline.transcribe_in_memory", side_effect=RuntimeError("boom text")):
        f1 = eng.extract_features(str(b0), media_id="iso_test")
    assert f1["meta"]["audio_state"] == "error"
    assert f1["meta"]["text_state"] == "error"
    assert len(f1["visual_embs"]) > 0
    comp = eng.compare_features(f1, f1)
    assert comp["visual_score"] >= 95.0
    assert comp["modalities"]["audio"]["status"] == "error"
    assert comp["modalities"]["audio"]["score"] is None
    assert comp["modalities"]["text"]["status"] == "error"
    assert comp["modalities"]["text"]["score"] is None


def test_corrupt_upload_invalid_url_cjk_filename_and_csv_export(tmp_path: Path):
    b0 = Path("benchmarks/corpus/base/base_00.mp4")
    if not b0.exists():
        pytest.skip("Benchmark corpus not present")

    # CJK + spaces + special char local filename
    cjk_dir = tmp_path / "測試 資料夾"
    cjk_dir.mkdir(parents=True, exist_ok=True)
    cjk_vid = cjk_dir / "中文 測試_日本語(1).mp4"
    shutil.copy2(b0, cjk_vid)

    with TestClient(app) as client:
        # Invalid URL rejected
        bad_url = client.post("/api/media/import-urls", json={"urls": ["not_a_url", "ftp://example.com/a.mp4"]}).json()
        assert len(bad_url["imported"]) == 0
        assert len(bad_url["errors"]) == 2

        # Corrupt upload rejected & zero orphan files left in uploads dir
        from backend.config import UPLOADS_DIR
        before_uploads = set(UPLOADS_DIR.glob("*")) if UPLOADS_DIR.exists() else set()
        bad_up = client.post("/api/media/upload", files={"file": ("corrupt.mp4", b"not a valid mp4 binary", "video/mp4")})
        assert bad_up.status_code == 400
        after_uploads = set(UPLOADS_DIR.glob("*")) if UPLOADS_DIR.exists() else set()
        assert after_uploads == before_uploads

        # Import CJK filename & stream it
        imp = client.post("/api/media/import-local", json={"paths": [str(cjk_vid)]})
        assert imp.status_code == 200
        m = imp.json()["imported"][0]
        assert "中文 測試_日本語(1)" in m["title"]
        sr = client.get(f"/api/media/{m['id']}/stream", headers={"Range": "bytes=0-511"})
        assert sr.status_code == 206
        assert len(sr.content) == 512

        # CSV export blank unavailable scores & includes text_relation
        jobs = client.get("/api/jobs").json()["jobs"]
        if jobs:
            jid = jobs[0]["id"]
            csv_r = client.get(f"/api/jobs/{jid}/export?format=csv")
            assert csv_r.status_code == 200
            rows = list(csv.reader(io.StringIO(csv_r.text.lstrip("\ufeff"))))
            assert "text_relation" in rows[0]
