# Video Similarity Benchmark & Research Reference (`V4.1` Champion)

本目錄僅保留精簡、可重現且具長期參考價值的 **V4.1 Champion 研究結論、基準指標與可重複執行腳本**。大型測試集、原始預測 JSON 與逐筆 CSV 明細皆排除於 Git 追蹤之外。

## 保留檔案清單（共 11 項，含 `benchmarks/` 根目錄腳本）

- `benchmarks/dataset_builder.py`：生成基礎合成與變形測試素材至 `benchmarks/corpus/`（供 `pytest` 與 `runner.py` 使用）。
- `benchmarks/runner.py`：執行 `benchmarks/corpus/` 基準比對測試。
- `benchmarks/stress_stability_bench.py`：4K / 180s / 120 筆資料庫 / 併行 / 10 輪穩定度與 CPU 回退壓力測試。
- `benchmarks/independent_eval/V4_1_MULTIMODAL_RESEARCH_REPORT.md`：V4.1 消融實驗與多模態評估結論報告。
- `benchmarks/independent_eval/v41_champion_baseline.json`：凍結 V4.1 模型設定、指標彙總與 31 組回歸基準。
- `benchmarks/independent_eval/v41_stress_report.json`：V4.1 壓力測試彙總結果。
- `benchmarks/independent_eval/run_v41_benchmark.py` & `evaluate.py`：可重現之基準評估腳本（原始輸出預設寫入受 `.gitignore` 忽略的 `.local_data/research_runs/v41`）。
- `benchmarks/independent_eval/charts/09_*.png`, `10_*.png`：V4.1 消融與多模態比較圖表。

## 常用驗證指令

```powershell
uv sync --locked --group benchmark

# 1. Corpus 基準與壓力穩定度測試
.\.venv\Scripts\python.exe benchmarks\runner.py
.\.venv\Scripts\python.exe benchmarks\stress_stability_bench.py

# 2. 對自訂測試集執行 V4.1 評估（輸出至 .local_data/research_runs/v41）
.\.venv\Scripts\python.exe benchmarks\independent_eval\run_v41_benchmark.py --manifest <manifest.json> --gt <ground_truth.json>
```
