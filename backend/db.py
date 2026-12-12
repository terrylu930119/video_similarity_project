"""
Thread-safe SQLite (WAL mode) persistence layer for media, jobs, results, and settings.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import DB_PATH, DEFAULT_SETTINGS


class Database:
    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS media_items (
                    id TEXT PRIMARY KEY,
                    source_type TEXT NOT NULL,
                    source_uri TEXT NOT NULL,
                    canonical_id TEXT UNIQUE,
                    title TEXT NOT NULL,
                    duration REAL DEFAULT 0.0,
                    width INTEGER DEFAULT 0,
                    height INTEGER DEFAULT 0,
                    fps REAL DEFAULT 0.0,
                    file_path TEXT,
                    thumbnail_path TEXT,
                    sha256 TEXT,
                    status TEXT NOT NULL DEFAULT 'ready',
                    metadata_json TEXT DEFAULT '{}',
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    pipeline_mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    ref_media_id TEXT,
                    config_json TEXT DEFAULT '{}',
                    total_pairs INTEGER DEFAULT 0,
                    completed_pairs INTEGER DEFAULT 0,
                    failed_items INTEGER DEFAULT 0,
                    started_at INTEGER,
                    finished_at INTEGER,
                    created_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS job_items (
                    id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    media_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    status TEXT NOT NULL,
                    phase TEXT NOT NULL DEFAULT 'queued',
                    percent INTEGER DEFAULT 0,
                    message TEXT DEFAULT '',
                    error_code TEXT,
                    error_detail TEXT,
                    logs_json TEXT DEFAULT '[]',
                    updated_at INTEGER NOT NULL,
                    FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS comparison_results (
                    id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    ref_media_id TEXT NOT NULL,
                    target_media_id TEXT NOT NULL,
                    overall_score REAL NOT NULL,
                    visual_score REAL NOT NULL,
                    audio_score REAL NOT NULL,
                    text_score REAL NOT NULL,
                    match_type TEXT NOT NULL,
                    coverage_ref REAL DEFAULT 0.0,
                    coverage_target REAL DEFAULT 0.0,
                    speed_ratio REAL DEFAULT 1.0,
                    lag_seconds REAL DEFAULT 0.0,
                    text_meaningful INTEGER DEFAULT 0,
                    text_status TEXT DEFAULT '',
                    audio_available INTEGER DEFAULT 1,
                    weights_json TEXT DEFAULT '{}',
                    matched_segments_json TEXT DEFAULT '[]',
                    ref_transcript TEXT DEFAULT '',
                    target_transcript TEXT DEFAULT '',
                    modalities_json TEXT DEFAULT '{}',
                    review_status TEXT NOT NULL DEFAULT 'unreviewed',
                    review_note TEXT DEFAULT '',
                    reviewed_at INTEGER,
                    created_at INTEGER NOT NULL,
                    FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_items_job ON job_items(job_id, role);
                CREATE INDEX IF NOT EXISTS idx_results_job_score ON comparison_results(job_id, overall_score DESC);
                CREATE INDEX IF NOT EXISTS idx_media_updated ON media_items(updated_at DESC);

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(comparison_results)").fetchall()}
            if "modalities_json" not in cols:
                conn.execute("ALTER TABLE comparison_results ADD COLUMN modalities_json TEXT DEFAULT '{}'")
            for k, v in DEFAULT_SETTINGS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO settings (key, value_json) VALUES (?, ?)",
                    (k, json.dumps(v)),
                )
            conn.commit()

    # --------------- Media CRUD ---------------
    def legacy_local_paths(self) -> Dict[str, str]:
        with self._connect() as conn:
            return dict(conn.execute(
                "SELECT canonical_id, file_path FROM media_items WHERE source_type='local' "
                "AND length(canonical_id)=30 AND file_path IS NOT NULL"
            ))

    def upgrade_local_id(self, old_id: str, path: str, digest: str) -> bool:
        # Check the path again after hashing outside the DB lock. A competing
        # import may already own the new key, in which case upsert will find it.
        with self._lock, self._connect() as conn:
            return bool(conn.execute(
                "UPDATE OR IGNORE media_items SET canonical_id=?, sha256=? "
                "WHERE canonical_id=? AND file_path=? AND source_type='local'",
                ("local:" + digest, digest, old_id, path),
            ).rowcount)

    def upsert_media(self, item: Dict[str, Any]) -> Dict[str, Any]:
        now = int(time.time())
        with self._lock, self._connect() as conn:
            existing = None
            if item.get("canonical_id"):
                existing = conn.execute(
                    "SELECT * FROM media_items WHERE canonical_id = ?", (item["canonical_id"],)
                ).fetchone()
            if existing:
                mid = existing["id"]
                conn.execute(
                    """
                    UPDATE media_items SET
                        source_uri = COALESCE(?, source_uri),
                        title = COALESCE(?, title),
                        duration = CASE WHEN ? > 0 THEN ? ELSE duration END,
                        width = CASE WHEN ? > 0 THEN ? ELSE width END,
                        height = CASE WHEN ? > 0 THEN ? ELSE height END,
                        fps = CASE WHEN ? > 0 THEN ? ELSE fps END,
                        file_path = COALESCE(?, file_path),
                        thumbnail_path = COALESCE(?, thumbnail_path),
                        sha256 = COALESCE(?, sha256),
                        status = CASE
                            WHEN ? = 'pending_download' AND file_path IS NOT NULL AND status = 'ready' THEN status
                            ELSE COALESCE(?, status)
                        END,
                        metadata_json = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        item.get("source_uri"),
                        item.get("title"),
                        item.get("duration", 0.0), item.get("duration", 0.0),
                        item.get("width", 0), item.get("width", 0),
                        item.get("height", 0), item.get("height", 0),
                        item.get("fps", 0.0), item.get("fps", 0.0),
                        item.get("file_path"),
                        item.get("thumbnail_path"),
                        item.get("sha256"),
                        item.get("status"), item.get("status"),
                        json.dumps(item.get("metadata") or json.loads(existing["metadata_json"] or "{}")),
                        now,
                        mid,
                    ),
                )
                conn.commit()
                return self.get_media(mid)  # type: ignore[return-value]

            conn.execute(
                """
                INSERT INTO media_items (
                    id, source_type, source_uri, canonical_id, title, duration,
                    width, height, fps, file_path, thumbnail_path, sha256,
                    status, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item["id"],
                    item["source_type"],
                    item["source_uri"],
                    item.get("canonical_id"),
                    item["title"],
                    float(item.get("duration") or 0.0),
                    int(item.get("width") or 0),
                    int(item.get("height") or 0),
                    float(item.get("fps") or 0.0),
                    item.get("file_path"),
                    item.get("thumbnail_path"),
                    item.get("sha256"),
                    item.get("status", "ready"),
                    json.dumps(item.get("metadata") or {}),
                    now,
                    now,
                ),
            )
            conn.commit()
        return self.get_media(item["id"])  # type: ignore[return-value]

    def _row_to_media(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
        return d

    def get_media(self, media_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            r = conn.execute("SELECT * FROM media_items WHERE id = ?", (media_id,)).fetchone()
            return self._row_to_media(r) if r else None

    def list_media(
        self,
        source_type: Optional[str] = None,
        q: Optional[str] = None,
        sort_by: str = "updated_at",
        limit: int = 200,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM media_items WHERE 1=1"
        params: List[Any] = []
        if source_type and source_type != "all":
            sql += " AND source_type = ?"
            params.append(source_type)
        if q:
            sql += " AND (title LIKE ? OR source_uri LIKE ?)"
            params.extend([f"%{q}%", f"%{q}%"])
        order_col = {
            "updated_at": "updated_at DESC",
            "title": "LOWER(title) ASC, updated_at DESC",
            "duration": "duration DESC, updated_at DESC",
        }.get(sort_by, "updated_at DESC")
        sql += f" ORDER BY {order_col}, id LIMIT ? OFFSET ?"
        params.extend((limit, offset))
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_media(r) for r in rows]

    def delete_media(self, media_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM media_items WHERE id = ?", (media_id,))
            conn.commit()
            return cur.rowcount > 0

    # --------------- Jobs & Items CRUD ---------------
    def create_job(self, job: Dict[str, Any], items: List[Dict[str, Any]]) -> Dict[str, Any]:
        now = int(time.time())
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (id, mode, pipeline_mode, status, ref_media_id, config_json, total_pairs, completed_pairs, failed_items, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, ?)
                """,
                (
                    job["id"],
                    job["mode"],
                    job["pipeline_mode"],
                    job.get("status", "queued"),
                    job.get("ref_media_id"),
                    json.dumps(job.get("config") or {}),
                    int(job.get("total_pairs") or 0),
                    now,
                ),
            )
            for it in items:
                conn.execute(
                    """
                    INSERT INTO job_items (id, job_id, media_id, role, status, phase, percent, message, logs_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        it["id"],
                        job["id"],
                        it["media_id"],
                        it["role"],
                        it.get("status", "queued"),
                        it.get("phase", "queued"),
                        int(it.get("percent") or 0),
                        it.get("message", "排隊中"),
                        "[]",
                        now,
                    ),
                )
            conn.commit()
        return self.get_job(job["id"])  # type: ignore[return-value]

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        cols = []
        vals: List[Any] = []
        for k, v in fields.items():
            if k == "config":
                cols.append("config_json = ?")
                vals.append(json.dumps(v))
            else:
                cols.append(f"{k} = ?")
                vals.append(v)
        vals.append(job_id)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(cols)} WHERE id = ?", vals)
            conn.commit()

    def update_job_item(self, item_id: str, append_log: Optional[str] = None, **fields: Any) -> None:
        now = int(time.time())
        with self._lock, self._connect() as conn:
            if append_log:
                row = conn.execute("SELECT logs_json FROM job_items WHERE id = ?", (item_id,)).fetchone()
                logs = json.loads(row["logs_json"]) if row else []
                logs.append(append_log)
                if len(logs) > 200:
                    logs = logs[-200:]
                fields["logs_json"] = json.dumps(logs, ensure_ascii=False)
            fields["updated_at"] = now
            cols = [f"{k} = ?" for k in fields]
            vals = list(fields.values()) + [item_id]
            conn.execute(f"UPDATE job_items SET {', '.join(cols)} WHERE id = ?", vals)
            conn.commit()

    def insert_result(self, res: Dict[str, Any], completed_pairs: Optional[int] = None) -> Dict[str, Any]:
        now = int(time.time())
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO comparison_results (
                    id, job_id, ref_media_id, target_media_id,
                    overall_score, visual_score, audio_score, text_score,
                    match_type, coverage_ref, coverage_target, speed_ratio, lag_seconds,
                    text_meaningful, text_status, audio_available,
                    weights_json, matched_segments_json, ref_transcript, target_transcript, modalities_json,
                    review_status, review_note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unreviewed', '', ?)
                """,
                (
                    res["id"],
                    res["job_id"],
                    res["ref_media_id"],
                    res["target_media_id"],
                    float(res["overall_score"]),
                    float(res["visual_score"]),
                    float(res["audio_score"]),
                    float(res["text_score"]),
                    res["match_type"],
                    float(res.get("coverage_ref", 0.0)),
                    float(res.get("coverage_target", 0.0)),
                    float(res.get("speed_ratio", 1.0)),
                    float(res.get("lag_seconds", 0.0)),
                    1 if res.get("text_meaningful") else 0,
                    res.get("text_status", ""),
                    1 if res.get("audio_available", True) else 0,
                    json.dumps(res.get("weights_used") or {}),
                    json.dumps(res.get("matched_segments") or []),
                    res.get("ref_transcript", ""),
                    res.get("target_transcript", ""),
                    json.dumps(res.get("modalities") or {}, ensure_ascii=False),
                    now,
                ),
            )
            if completed_pairs is not None:
                conn.execute("UPDATE jobs SET completed_pairs=? WHERE id=?", (completed_pairs, res["job_id"]))
            row = conn.execute("SELECT * FROM comparison_results WHERE id=?", (res["id"],)).fetchone()
            return self._row_to_result(row)

    def cancel_pending(self, job_id: str) -> bool:
        now = int(time.time())
        with self._lock, self._connect() as conn:
            changed = conn.execute(
                "UPDATE jobs SET status='canceled', finished_at=? WHERE id=? AND status IN ('queued','running')",
                (now, job_id),
            ).rowcount
            if changed:
                conn.execute(
                    """UPDATE job_items SET status='canceled', phase='canceled', message='已取消', updated_at=?
                       WHERE job_id=? AND status IN ('queued','running')""", (now, job_id)
                )
            return bool(changed)

    def recover_stale_jobs(self) -> int:
        """Mark interrupted queued/running jobs from prior crash/restart as failed so users can retry."""
        now = int(time.time())
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE jobs SET status = 'failed', finished_at = ? WHERE status IN ('queued', 'running')",
                (now,),
            )
            conn.execute(
                """
                UPDATE job_items
                SET status = 'failed',
                    phase = 'error',
                    error_code = 'interrupted_restart',
                    message = '應用程式重新啟動，任務已中斷，可點擊重試',
                    updated_at = ?
                WHERE status IN ('queued', 'running')
                  AND job_id IN (SELECT id FROM jobs WHERE status = 'failed' AND finished_at = ?)
                """,
                (now, now),
            )
            conn.commit()
            return cur.rowcount

    def _row_to_result(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["text_meaningful"] = bool(d["text_meaningful"])
        d["audio_available"] = bool(d["audio_available"])
        d["weights_used"] = json.loads(d.pop("weights_json") or "{}")
        d["matched_segments"] = json.loads(d.pop("matched_segments_json") or "[]")
        mods = json.loads(d.pop("modalities_json", "{}") or "{}")
        if not mods:
            vis = float(d.get("visual_score") or 0.0)
            aud_ok = d["audio_available"]
            aud = float(d.get("audio_score") or 0.0)
            txt_ok = d["text_meaningful"]
            txt = float(d.get("text_score") or 0.0)
            mods = {
                "visual": {
                    "status": "matched" if vis >= 55.0 else "not_matched",
                    "available": True,
                    "score": vis,
                    "confidence": round(vis / 100.0, 4),
                    "coverage_ref": float(d.get("coverage_ref") or 0.0),
                    "coverage_target": float(d.get("coverage_target") or 0.0),
                    "matched_segments": d["matched_segments"],
                    "detail": "歷史紀錄（視覺比對）",
                },
                "audio": {
                    "status": ("matched" if aud >= 60.0 else "not_matched") if aud_ok else "unavailable",
                    "available": aud_ok,
                    "score": aud if aud_ok else None,
                    "confidence": round(aud / 100.0, 4) if aud_ok else 0.0,
                    "coverage_ref": 0.0,
                    "coverage_target": 0.0,
                    "matched_segments": [],
                    "detail": "歷史紀錄（音訊比對）" if aud_ok else "無有效音軌",
                },
                "text": {
                    "status": ("matched" if txt >= 60.0 else "not_matched") if txt_ok else "insufficient_data",
                    "available": txt_ok,
                    "score": txt if txt_ok else None,
                    "confidence": round(txt / 100.0, 4) if txt_ok else 0.0,
                    "coverage_ref": 0.0,
                    "coverage_target": 0.0,
                    "matched_segments": [],
                    "detail": d.get("text_status") or ("歷史紀錄" if txt_ok else "資料不足"),
                },
            }
        d["modalities"] = mods
        return d

    def get_result(self, result_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            r = conn.execute("SELECT * FROM comparison_results WHERE id = ?", (result_id,)).fetchone()
            return self._row_to_result(r) if r else None

    def update_review(self, result_id: str, review_status: str, review_note: str = "") -> Optional[Dict[str, Any]]:
        now = int(time.time())
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE comparison_results SET review_status = ?, review_note = ?, reviewed_at = ? WHERE id = ?",
                (review_status, review_note, now, result_id),
            )
            conn.commit()
        return self.get_result(result_id)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            j = conn.execute(
                """
                SELECT j.*, m.title AS ref_title
                FROM jobs j
                LEFT JOIN media_items m ON j.ref_media_id = m.id
                WHERE j.id = ?
                """,
                (job_id,),
            ).fetchone()
            if not j:
                return None
            jd = dict(j)
            jd["config"] = json.loads(jd.pop("config_json") or "{}")

            items = conn.execute(
                """
                SELECT ji.*, m.title, m.source_type, m.source_uri, m.duration, m.width, m.height
                FROM job_items ji
                LEFT JOIN media_items m ON ji.media_id = m.id
                WHERE ji.job_id = ?
                ORDER BY ji.role ASC, ji.rowid ASC
                """,
                (job_id,),
            ).fetchall()
            jd["items"] = []
            for it in items:
                itd = dict(it)
                itd["logs"] = json.loads(itd.pop("logs_json") or "[]")
                jd["items"].append(itd)

            res_rows = conn.execute(
                """
                SELECT r.*,
                       mr.title AS ref_title, mr.source_type AS ref_source_type, mr.source_uri AS ref_source_uri, mr.duration AS ref_duration,
                       mt.title AS target_title, mt.source_type AS target_source_type, mt.source_uri AS target_source_uri, mt.duration AS target_duration
                FROM comparison_results r
                LEFT JOIN media_items mr ON r.ref_media_id = mr.id
                LEFT JOIN media_items mt ON r.target_media_id = mt.id
                WHERE r.job_id = ?
                ORDER BY r.overall_score DESC
                """,
                (job_id,),
            ).fetchall()
            jd["results"] = [self._row_to_result(r) for r in res_rows]
            return jd

    def list_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT j.*,
                       m.title AS ref_title,
                       (SELECT COUNT(*) FROM comparison_results r WHERE r.job_id = j.id AND r.match_type != 'different') AS match_count,
                       (SELECT COUNT(*) FROM comparison_results r WHERE r.job_id = j.id) AS result_count
                FROM jobs j
                LEFT JOIN media_items m ON j.ref_media_id = m.id
                ORDER BY j.created_at DESC, j.rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["config"] = json.loads(d.pop("config_json") or "{}")
                out.append(d)
            return out

    # --------------- Settings CRUD ---------------
    def get_settings(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
            return {r["key"]: json.loads(r["value_json"]) for r in rows}

    def update_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            for k, v in patch.items():
                conn.execute(
                    "INSERT INTO settings (key, value_json) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                    (k, json.dumps(v)),
                )
            conn.commit()
        return self.get_settings()


db = Database()
