# Video Similarity Studio V4.1 — 統一多模態影片相似度比對與去重系統

Video Similarity Studio V4.1 是一套面向桌面端工作流程的統一多模態影片相似度比對與重複偵測系統。系統預設對每組配對**完整執行視覺、音訊與文本三模態分析**（已移除舊版 Fast / Smart / Full 手動模式切換），結合 **DINOv2-Small + Spatial Chamfer + Smith-Waterman 局部時間對齊**、**24-band 聲學差分指紋 + ±2 半音變調容忍 Chroma FFT** 與 **官方字幕 / Faster-Whisper + 4-Way 文本關聯與時間定位**，並提供 SQLite WAL 持久化、Windows DPAPI 加密憑證庫與 Vue 3 + TypeScript 專業桌面工作台。

## V4.1 Champion 核心架構

- **視覺模態**：`facebook/dinov2-small`（CUDA FP16 批次推論）+ 一致性黑邊自動裁切 + 雙向運動濾波 + Symmetric Spatial Chamfer 重排 + Smith-Waterman 局部時間對齊（支援 0.5×–2.0× 變速與多段不連續定位）。
- **音訊模態**：24-band 零均值聲學能量差分指紋（10 Hz FFT 互相關 + 0.75×/1.25×/1.50× 多倍速 + Block-Pooled Smith-Waterman 備援）搭配 **Stage B ±2 半音變調容忍 Chroma FFT**。
- **文本模態**：優先擷取本地 `.vtt/.srt` 或平台官方字幕（含 `subtitle_lang` + `subtitle_text` SHA-1 快取隔離），無字幕時使用記憶體內 `Faster-Whisper BatchedInferencePipeline (small, int8_float16, vad_filter=True)` + `paraphrase-multilingual-mpnet-base-v2`（FP16）。區分 `verbatim_overlap`、`cross_lingual_match`、`semantic_similar`（不誤判為重複）與 `unrelated`，並採拉丁語系 Word 3-gram / CJK Char 4-gram 與時間戳 Cue 視窗對齊。
- **工程防護**：`VSS_DATA_DIR` 測試環境隔離、原子化 `.npz` 快取寫入與同鍵執行緒鎖、協作式任務與 FFmpeg 子程序取消、啟動自動恢復中斷任務（`recover_stale_jobs`）、單模態失敗隔離（`score=null`、`status="error"`）。

## 回歸基準與驗證指標（Champion `4.1.0` / `v4.1`）

- **`dev_v5`（365 組，119 聚類）**：Overall Accuracy **92.60%**、F1 **0.9476**、FPR **12.15%**、Visual TS-Verified IoU **0.9303**、Text Accuracy **100.00% (8/8)**。
- **`holdout_v3` 回歸集（31 組）**：Overall Accuracy **100.00%**、F1 **1.0000**、Visual IoU **0.9382**、Audio IoU **0.8667**、Text IoU **0.7955**。
- **已知限制**：早期 FIVR-200K / VCSL YouTube 來源多數已下架或受限；同場景極端跨視角（`fivr_CS`）仍有部分誤判；無字幕影片依賴 Whisper 語音品質。

## 系統需求、安裝與啟動

- **環境需求**：Windows 10/11、Python 3.10+、Node.js 20+、FFmpeg 7.0+、NVIDIA CUDA（建議，無 GPU 可自動回退 CPU）。
- **安裝依賴**：
  ```bash
  pip install -r requirements.txt
  cd frontend && npm install
  ```
- **一鍵啟動（後端 `:8000` + 前端 `:5173`）**：
  ```bash
  python start_project.py
  ```
- **統一多模態 CLI**：
  ```bash
  # 1 對多比對
  python -m cli.main --ref video_a.mp4 --comp video_b.mp4 https://youtu.be/...

  # N×N 批次去重並輸出 JSON
  python -m cli.main --comp a.mp4 b.mp4 c.mp4 --all-pairs --json
  ```
- **執行自動化測試**：
  ```bash
  pytest -v
  ```
