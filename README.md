# Video Similarity Studio 4.2 後端

透過 FastAPI 或 CLI，以參考影片找出相同片段，或對一批影片做兩兩比對。支援本機上傳、檔案路徑、資料夾、YouTube、Bilibili 與影片直連。API 提供比對片段、審核與 CSV 或 JSON 匯出。

## 資料流

1. FastAPI 的 `MediaService` 處理來源、縮圖與串流，相同來源的下載會依序執行。使用本機路徑匯入可同時讀入同名 VTT 或 SRT。
2. `JobManager` 排程擷取與配對，`JobEvents` 透過 SSE 傳送進度。SQLite WAL 保存任務、配對與審核。取消後或啟動時發現中斷的任務可手動接續，略過已儲存的配對。
3. `core/pipeline.py` 每支影片擷取一份特徵，按完整內容雜湊、字幕、模型、取樣與版本快取。每組都走視覺、音訊及文本分析。缺音軌、語音不足和模型失敗在各模態分開標示。
4. 視覺使用 DINOv2-S、分塊空間比對和局部時間對齊。音訊以 32 頻帶差分指紋搭配 Chroma 比對變速或變調。文本優先採字幕，否則以 Faster-Whisper 轉錄，結合字詞重合、多語 MPNet 與時間順序判斷。
5. `core/fusion.py` 整合各模態證據，保留個別時間軸。預設門檻 60%，分數用於排序與篩查，並非重複機率。

## 資料與驗證

資料預設放在 `.local_data`，可用 `VSS_DATA_DIR` 指向獨立目錄。4.2 會重建特徵快取。重新匯入 4.1 本機媒體時，僅在舊檔可讀且完整雜湊相同時沿用原 ID。

首次使用模型時會將權重下載到專案根目錄的 `model/`。DINOv2-S 和多語 MPNet 依模型的 Hugging Face 名稱存放，Faster-Whisper 存放在 `model/faster-whisper/<模型大小>/`。下載完成後可離線載入。

- [配對驗證結果與限制](benchmarks/RESULTS.md)
- [API 整合指南](API_GUIDE.md)

## 系統需求、安裝與啟動

- **環境需求**：Windows 10/11 x64、Python 3.11–3.13、uv、FFmpeg 7.0+。YouTube 來源需要 Node.js 20+ 執行影片擷取所需的 JavaScript。Windows x64 安裝的 PyTorch 支援 CUDA 12.6，無 GPU 時可自動回退 CPU。
- **安裝依賴**：
  ```powershell
  uv sync --locked
  ```
  `uv sync --locked` 會依 `pyproject.toml` 與 `uv.lock` 建立或同步 `.venv`，並移除未宣告的套件。僅執行應用程式時可使用 `uv sync --locked --no-dev` 省略測試依賴。
- **啟動 API**：
  ```powershell
  .venv/Scripts/python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
  ```
  啟動後可從本機的 `/docs` 查看互動式 API 文件。
- **統一多模態 CLI**：
  ```bash
  # 1 對多比對
  .venv/Scripts/python.exe -m cli.main --ref video_a.mp4 --comp video_b.mp4 https://youtu.be/...

  # N×N 批次去重並輸出 JSON
  .venv/Scripts/python.exe -m cli.main --comp a.mp4 b.mp4 c.mp4 --all-pairs --json
  ```
- **執行自動化測試**：
  ```bash
  .venv/Scripts/python.exe -m pytest -v
  ```
