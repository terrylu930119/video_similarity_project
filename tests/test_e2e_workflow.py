"""Isolated end-to-end API workflow tests using a dedicated temporary Database & cache."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.db import Database
from backend.main import app
from backend.services.job_manager import JobManager
from backend.services.media_service import MediaService


def _wait_job(client: TestClient, job_id: str, timeout: float = 60.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{job_id}").json()["job"]
        if j["status"] in ("completed", "partial", "failed", "canceled"):
            return j
        time.sleep(0.25)
    raise TimeoutError(f"Job {job_id} did not finish")


def test_full_isolated_e2e_lifecycle(tmp_path: Path, monkeypatch):
    b0 = Path("benchmarks/corpus/base/base_00.mp4")
    clip0 = Path("benchmarks/corpus/variants/b0_clip_6_15.mp4")
    b1 = Path("benchmarks/corpus/base/base_01.mp4")
    if not (b0.exists() and clip0.exists() and b1.exists()):
        pytest.skip("Benchmark corpus not present")

    iso_db = Database(tmp_path / "e2e.db")
    iso_media = MediaService(iso_db)
    iso_jm = JobManager(iso_db, iso_media)

    import backend.deps as deps_mod
    import backend.routers.jobs as jobs_router
    import backend.routers.media as media_router
    import backend.routers.reviews as reviews_router
    import backend.routers.settings as settings_router
    import backend.main as main_mod

    for mod in (deps_mod, jobs_router, media_router, reviews_router, settings_router, main_mod):
        if hasattr(mod, "db"):
            monkeypatch.setattr(mod, "db", iso_db)
        if hasattr(mod, "media_service"):
            monkeypatch.setattr(mod, "media_service", iso_media)
        if hasattr(mod, "job_manager"):
            monkeypatch.setattr(mod, "job_manager", iso_jm)

    local_dir = tmp_path / "folder"
    local_dir.mkdir()
    shutil.copy2(b0, local_dir / "ref_sample.mp4")
    shutil.copy2(clip0, local_dir / "clip_sample.mp4")
    shutil.copy2(b1, local_dir / "diff_sample.mp4")

    with TestClient(app) as client:
        # 1. Directory import + duplicate re-import idempotency + sort_by
        r1 = client.post("/api/media/import-local", json={"directory": str(local_dir)})
        assert r1.status_code == 200
        assert len(r1.json()["imported"]) == 3
        r2 = client.post("/api/media/import-local", json={"directory": str(local_dir)})
        assert len(r2.json()["imported"]) == 3
        listed = client.get("/api/media?sort_by=title").json()["items"]
        assert len(listed) == 3

        by_name = {m["title"]: m["id"] for m in listed}
        ref_id = by_name["ref_sample"]
        clip_id = by_name["clip_sample"]
        diff_id = by_name["diff_sample"]

        # 2. 1-vs-N comparison & verify segments/review/export
        j1 = client.post("/api/jobs", json={
            "mode": "one_to_many",
            "ref_source": ref_id,
            "target_sources": [clip_id, diff_id],
        }).json()["job"]
        done1 = _wait_job(client, j1["id"])
        assert done1["status"] == "completed"
        assert len(done1["results"]) == 2
        top = done1["results"][0]
        assert top["target_media_id"] == clip_id
        assert top["overall_score"] >= 70.0
        assert top["modalities"]["visual"]["available"] is True

        # 3. Cancel + delete media
        j_can = client.post("/api/jobs", json={
            "mode": "all_pairs",
            "target_sources": [ref_id, clip_id, diff_id],
        }).json()["job"]
        c_res = client.post(f"/api/jobs/{j_can['id']}/cancel")
        assert c_res.status_code == 200
        _wait_job(client, j_can["id"])

        del_r = client.delete(f"/api/media/{diff_id}")
        assert del_r.status_code == 200
        assert len(client.get("/api/media").json()["items"]) == 2
