"""End-to-end API tests for Media, Jobs (1-vs-N & N-vs-N), Reviews, Export, and Settings."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app


def _wait_job_done(client: TestClient, job_id: str, timeout: float = 45.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        job = r.json()["job"]
        if job["status"] in ("completed", "partial", "failed", "canceled"):
            return job
        time.sleep(0.3)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")


def test_api_health_settings_and_telemetry():
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert h["ok"] is True
        assert h["version"] == "4.1.0"
        assert h["pipeline_version"] == "v4.1"
        st = client.get("/api/settings").json()["settings"]
        assert "resolution" in st
        patched = client.patch("/api/settings", json={"resolution": "720p"}).json()["settings"]
        assert patched["resolution"] == "720p"
        client.patch("/api/settings", json={"resolution": "480p"})

        tel = client.get("/api/system/telemetry").json()
        assert "ram_process_mb" in tel
        assert "gpu_available" in tel

        srcs = client.get("/api/sources/status").json()["sources"]
        sites = {s["site"] for s in srcs}
        assert {"local", "youtube", "bilibili"}.issubset(sites)


def test_api_media_job_review_and_export():
    b0 = Path("benchmarks/corpus/base/base_00.mp4")
    clip0 = Path("benchmarks/corpus/variants/b0_clip_6_15.mp4")
    b1 = Path("benchmarks/corpus/base/base_01.mp4")
    if not (b0.exists() and clip0.exists() and b1.exists()):
        pytest.skip("Benchmark corpus not present")

    with TestClient(app) as client:
        # 1. Import local files
        imp = client.post("/api/media/import-local", json={"paths": [str(b0), str(clip0), str(b1)]})
        assert imp.status_code == 200
        items = imp.json()["imported"]
        assert len(items) == 3
        ref_id, clip_id, diff_id = items[0]["id"], items[1]["id"], items[2]["id"]

        # 2. Thumbnail & HTTP Range video streaming
        tr = client.get(f"/api/media/{ref_id}/thumbnail")
        assert tr.status_code == 200
        assert tr.headers["content-type"].startswith("image/")

        sr = client.get(f"/api/media/{ref_id}/stream", headers={"Range": "bytes=0-1023"})
        assert sr.status_code == 206
        assert len(sr.content) == 1024

        # 3. Create 1-vs-N job
        jr = client.post("/api/jobs", json={
            "mode": "one_to_many",
            "pipeline_mode": "fast",
            "ref_source": ref_id,
            "target_sources": [clip_id, diff_id],
        })
        assert jr.status_code == 200
        job_id = jr.json()["job"]["id"]
        job = _wait_job_done(client, job_id)
        assert job["status"] == "completed"
        assert len(job["results"]) == 2

        # Top result should be clip_id with high score
        top = job["results"][0]
        assert top["target_media_id"] == clip_id
        assert top["overall_score"] >= 70.0

        # 4. Human Review update
        rev = client.patch(f"/api/results/{top['id']}/review", json={
            "review_status": "confirmed",
            "review_note": "Verified clip excerpt",
        })
        assert rev.status_code == 200
        assert rev.json()["result"]["review_status"] == "confirmed"

        # 5. CSV & JSON export
        csv_r = client.get(f"/api/jobs/{job_id}/export?format=csv")
        assert csv_r.status_code == 200
        assert "confirmed" in csv_r.text

        json_r = client.get(f"/api/jobs/{job_id}/export?format=json")
        assert json_r.status_code == 200
        assert json_r.json()["id"] == job_id

        # 6. N x N all-pairs job
        nxn = client.post("/api/jobs", json={
            "mode": "all_pairs",
            "pipeline_mode": "fast",
            "target_sources": [ref_id, clip_id, diff_id],
        })
        assert nxn.status_code == 200
        nxn_job = _wait_job_done(client, nxn.json()["job"]["id"])
        assert nxn_job["status"] == "completed"
        assert len(nxn_job["results"]) == 3

        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["version"] == "4.1.0"
        assert h.json()["pipeline_version"] == "v4.1"
