# Video Similarity Studio V4.2 — API 整合指南

所有端點皆掛載於 `/api` 前綴下（預設 `http://127.0.0.1:8000/api`，前端開發模式由 Vite proxy 轉發，可透過 `VITE_API_TARGET` 環境變數覆寫）。透過 `VSS_DATA_DIR` 可指定獨立資料庫與快取目錄。

## 1. 媒體庫 (`/api/media`)

- `GET /api/media?source_type=&q=&sort_by=updated_at&limit=200&offset=0`：列出已匯入媒體（`sort_by`: `"updated_at"` | `"title"` | `"duration"`）。
- `POST /api/media/upload` (`multipart/form-data`, field `file`)：上傳本機影片，驗證可解碼後寫入並自動產生縮圖（損壞檔案直接拒絕且不留暫存檔）。
- `POST /api/media/import-local` (`{ paths, directory, recursive }`)：免複製直接索引本機檔案或資料夾。
- `POST /api/media/import-urls` (`{ urls, probe_metadata }`)：驗證 `http://`/`https://` 網址並匯入 YouTube / Bilibili / 直連來源。
- `GET /api/media/{id}/thumbnail` / `GET /api/media/{id}/stream`：縮圖與支援 `HTTP Range (206)` 的影片串流。
- `DELETE /api/media/{id}`：刪除媒體項目。

## 2. 比對任務與多模態輸出契約 (`/api/jobs`, `/api/events`)

- `POST /api/jobs`：建立並啟動統一多模態比對任務（固定執行完整 Visual + Audio + Text 分析；`pipeline_mode` 欄位僅保留向後相容）。
  - `mode`: `"one_to_many"` | `"all_pairs"`
  - `ref_source`: 參考影片 ID、路徑或網址（`one_to_many` 必填）
  - `target_sources`: 目標影片 ID、路徑或網址陣列
  - `resolution`: `"480p"`（預設）| `"360p"` | `"720p"` | `"1080p"`
  - `sample_fps` 接受大於 0 且至多 10 的數字。省略會沿用設定，明確傳 `null` 切回自動。
  - `match_threshold` 介於 0 和 100，預設 60。套用在最終比對分類，三模態都會執行。
  - `weights` 須同時提供 `visual`、`audio`、`text`，各值大於 0 且不超過 1。系統依可用證據正規化。選項也可由 `PATCH /api/settings` 儲存。
- `GET /api/jobs` / `GET /api/jobs/{id}`：查詢任務進度、項目日誌與比對結果。每筆結果包含獨立 `modalities` 物件（`visual`、`audio`、`text`）：
  - `status`: `"matched"` | `"not_matched"` | `"semantic_only"` | `"unavailable"` | `"insufficient_data"` | `"error"`
  - `score`: 不可用或失敗時固定為 `null`（不會回傳 `0%`）
  - `confidence`、`coverage_ref`、`coverage_target`、`matched_segments`
  - `text` 額外包含 `relation`（`verbatim_overlap` / `cross_lingual_match` / `semantic_similar` / `unrelated`）、`semantic_score` 與 `lexical_score`。
- `GET /api/jobs/{id}/events` / `GET /api/events`：SSE 即時事件串流（`snapshot`, `item_progress`, `item_error`, `result`, `job_status`）。使用 message 事件的 JSON `type`。單一任務連線或訂閱落後時以完整 snapshot 同步，全域串流收到 resync 後應重新查詢任務。
- `POST /api/jobs/{id}/cancel`：協作式取消進行中的任務（含 FFmpeg / PyAV 解碼）。
- `POST /api/jobs/{id}/retry-failed`：可接續部分完成、失敗、中斷或已取消的任務。重讀特徵並略過已寫入的配對，保留審核。工作執行中或正在釋放資源時回傳 409。
- `GET /api/jobs/{id}/export?format=json|csv`：匯出報表（CSV 包含 `visual_status`, `audio_status`, `text_status`, `text_relation`，不可用模態分數輸出空白）。

## 3. 人工審核 (`/api/results`)

- `PATCH /api/results/{id}/review` (`{ review_status, review_note }`)：更新人工審核狀態（`unreviewed` | `confirmed` | `false_positive` | `flagged`）。
- `POST /api/results/batch-review` (`{ result_ids, review_status, review_note }`)：批次更新審核狀態。

## 4. 來源授權、設定與硬體監控

- `GET /api/sources/status`、`POST /api/sources/{site}/auth`、`DELETE /api/sources/{site}/auth`、`POST /api/sources/{site}/test`
- `GET /api/settings`、`PATCH /api/settings`
- `GET /api/system/telemetry`、`POST /api/system/models/unload`、`POST /api/system/cache/clear`
- `GET /api/health`：回傳 `{"ok": true, "version": "4.2.0", "pipeline_version": "v4.2"}`。
