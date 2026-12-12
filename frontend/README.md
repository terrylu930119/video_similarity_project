# 工作台開發與瀏覽器測試

在專案根目錄執行 `npm --prefix frontend ci` 安裝依賴。`npm --prefix frontend run build` 執行型別檢查與建置。開發時由 Vite 代理 `/api` 到 `VITE_API_TARGET`。

## 使用 Chrome 驗證完整流程

需已安裝 Google Chrome、Playwright、後端依賴與 FFmpeg。若沒有 `benchmarks/corpus/manifest.json`，先執行 `.venv/Scripts/python.exe benchmarks/dataset_builder.py`。初次模型下載可能超過測試等待時間，請先備妥模型。

在三個 PowerShell 視窗分別從專案根目錄執行以下命令。測試會匯入影片、建立任務並寫入審核，請使用空的測試資料目錄。

```powershell
$env:VSS_DATA_DIR = Join-Path $env:TEMP ("vss-browser-" + [guid]::NewGuid())
Write-Output $env:VSS_DATA_DIR
.venv/Scripts/python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 18042
```

```powershell
$env:VITE_API_TARGET = 'http://127.0.0.1:18042'
npm --prefix frontend run dev -- --host 127.0.0.1 --port 15173 --strictPort
```

```powershell
# 可將 Playwright 裝在暫存目錄，避免變動應用程式依賴
$toolDir = Join-Path $env:TEMP "vss-browser-tools"
npm install --prefix $toolDir playwright
$env:NODE_PATH = Join-Path $toolDir "node_modules"
node tests/browser.cjs
```

設定環境變數 `SHOTS` 指向截圖資料夾可保留畫面。測試涵蓋雙片播放與同步、時間軸、文本、劇院、審核、CSV、歷史、響應式版面、HTTP 失敗重試、資料夾匯入與取消接續。結束後停止兩個服務，清理本次產生的測試目錄。
