"""Error recovery & partial failure tests for backend JobManager."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app


def test_partial_failure_and_cancellation():
    b0 = Path("benchmarks/corpus/base/base_00.mp4")
    b1 = Path("benchmarks/corpus/base/base_01.mp4")
    if not (b0.exists() and b1.exists()):
        pytest.skip("Benchmark corpus not present")

    with TestClient(app) as client:
        # 1. Invalid local source in import-local returns structured error without crashing
        bad_imp = client.post("/api/media/import-local", json={"paths": ["C:/nonexistent/video_404.mp4"]})
        assert bad_imp.status_code == 200
        assert len(bad_imp.json()["errors"]) == 1

        # 2. Partial failure: valid ref + 1 valid target + 1 nonexistent/invalid URL target
        jr = client.post("/api/jobs", json={
            "mode": "one_to_many",
            "pipeline_mode": "fast",
            "ref_source": str(b0),
            "target_sources": [str(b1), "https://invalid.local.example/missing_video_404.mp4"],
        })
        assert jr.status_code == 200
        job_id = jr.json()["job"]["id"]

        deadline = time.time() + 30.0
        job = None
        while time.time() < deadline:
            job = client.get(f"/api/jobs/{job_id}").json()["job"]
            if job["status"] in ("completed", "partial", "failed", "canceled"):
                break
            time.sleep(0.3)

        assert job is not None
        assert job["status"] == "partial"
        assert job["failed_items"] == 1
        assert len(job["results"]) == 1  # valid target still succeeded!

        # 3. Cancel endpoint works cleanly
        cr = client.post(f"/api/jobs/{job_id}/cancel")
        assert cr.status_code == 200
        assert cr.json()["ok"] is True
