# V4.1 統一多模態影片相似度比對引擎：消融實驗、獨立模態驗證與研究報告

**Git Branch**: `feat/v2-full-upgrade`  
**Engine Version**: `4.1.0` (`PIPELINE_VERSION = "v4.1"`)  
**Hardware**: AMD Ryzen 9 7940HX · NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM) · 32GB RAM

---

## 1. 研究動機與設計原則

1. **保留 V4.0 統一多模態產品架構**：不恢復 Fast/Smart/Full 模式選擇，每次比對皆完整執行視覺、音訊、文本三模態分析，保留各自獨立分數、狀態（`matched` / `not_matched` / `semantic_only` / `unavailable` / `insufficient_data` / `error`）、可信度、重合時間區間與 `text_match_only` 支援。
2. **演算法與產品架構解耦**：建立 **`V4-Base`**（V4.0 統一產品架構 + V3.0 已驗證演算法）作為對照基準，在 `dev_v5`（365 組，含原 `dev_v4` 307 組 + `holdout_v2` 58 組）進行受控單因子與組合消融實驗。
3. **只保留有實證收益的改動**：凡未能改善（或導致退步、不成比例耗時）之 V4.0 實驗演算法一律撤回，僅保留經過驗證且無迴歸的改動，最後在嚴格隔離的全新 **`holdout_v3`**（31 組未見過測試配對）凍結驗證。

---

## 2. `dev_v5`（365 組，119 Clusters）受控消融實驗

| 實驗代號 | 配置說明 | Accuracy | F1 | FPR | FIVR DS Recall | FIVR CS FPR | Text Acc | Compare 耗時 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`F0_V4_Base`** | Sym Chamfer, Geom Off, Text V3, Audio V3 | **0.9260** | **0.9476** | 0.1215 | **15/24** | 7/20 | 7/8 (0.8750) | 35.92s |
| `F1_Chamfer_Off` | 關閉 Spatial Chamfer | 0.9123 | 0.9360 | 0.0748 | 10/24 | 4/20 | 7/8 (0.8750) | 11.76s |
| `F2_Chamfer_Asym` | 非對稱 Chamfer | 0.9260 | 0.9476 | 0.1215 | 14/24 | 7/20 | 7/8 (0.8750) | 35.31s |
| `F3_Geom_Hard` | V4.0 硬式 SIFT+RANSAC 幾何閘門 | 0.9205 | 0.9426 | 0.0841 | 12/24 | 6/20 | 7/8 (0.8750) | 132.64s |
| `F4_Geom_Tristate` | 3-State SIFT (`confirmed`/`refuted`/`inconclusive`) | 0.9260 | 0.9470 | 0.0935 | 12/24 | 6/20 | 7/8 (0.8750) | 133.91s |
| **`F5_Text_V41`** | Latin Word 3-gram + 4-Way Relation + Cue Alignment | **0.9260** | **0.9476** | 0.1215 | **15/24** | 7/20 | **8/8 (1.0000)** | 36.47s |
| **`F6_Audio_Pitch`** | Stage B ±2 半音 Chroma 循環位移容忍 | **0.9260** | **0.9476** | 0.1215 | **15/24** | 7/20 | 7/8 (0.8750) | 36.46s |
| `F7_V41_Combined` | Sym Chamfer + Tri-state Geom + Text V4.1 + Audio Pitch | 0.9260 | 0.9470 | 0.0935 | 12/24 | 6/20 | 8/8 (1.0000) | 136.50s |

![Factorial Ablations on dev_v5](charts/09_factorial_ablations_and_modalities.png)

### 模型微基準診斷（`dev_v5`）
- **Whisper (`int8_float16, beam=1` vs `float16, beam=5`)**：3 段語音片段總耗時 `3.766s` vs `3.297s`，平均轉錄字數 `691.7` vs `684.3`，語音品質幾乎一致且 `int8_float16` 顯著節省 VRAM。
- **Text Embedder (`FP16` vs `FP32`)**：餘弦相似度最大差異僅 `0.000488`（`0.0205s`），安全維持 `FP16` 推理。

### 演算法取捨與結論
- **採用 Symmetric Spatial Chamfer**：關閉 Chamfer 使 FIVR DS 召回率從 `15/24` 驟降至 `10/24`（Accuracy `0.9260 -> 0.9123`）；改為非對稱亦損失 1 組 DS（`14/24`）。
- **撤回 SIFT+RANSAC 幾何閘門（預設 `geometry_mode="off"`）**：即使是改進後的 3-State SIFT (`confirmed`/`refuted`/`inconclusive`)，仍因跨鏡頭/子母畫面重製的高紋理背景無單應性內點，使 DS 召回率由 `15/24` 降至 `12/24`，且 Compare 耗時暴增 `3.7x`（`35.9s -> 133.9s`）。保留 `verify_segment_geometry` 供進階診斷使用，預設不介入裁決。
- **採用 V4.1 文本比對 (`text_v41_matching=True`)**：
  1. 拉丁語系改用 **Word 3-gram**（CJK 維持 Char 4-gram），消除英文長文本功能詞 4-gram 飽和誤判，將 `dev_v5` 文本準確率由 `7/8 (87.5%)` 提升至 **`8/8 (100%)`**。
  2. 新增 4-Way `text_relation`（`verbatim_overlap` / `cross_lingual_match` / `semantic_similar` / `unrelated`），嚴格禁止低字面重合的 `semantic_similar` 觸發 `text_match_only` 或拉高綜合分數。
  3. 新增時間戳 Cue 視窗對齊（`_align_text_segments`），實現真實的部分文本重合時間定位。
  4. 修正 `core/pipeline.py` `_config_tag`：納入 `subtitle_text` SHA-1 前 10 碼雜湊，防止同影片掛載不同字幕時命中錯誤快取。
- **採用音訊 ±2 半音變調容忍 (`audio_pitch_shift=True`)**：在 `dev_v5` 上零誤判增加（FPR 維持 `0.1215`）、零明顯延遲成本（`+0.54s` / 365 組），並完整支援變調音訊配對。

---

## 3. 總體比較：`dev_v5`（365 組）與未見過 `holdout_v3`（31 組）

### A. `dev_v5`（365 組，119 Clusters）

| 版本 | Overall Acc [95% CI] | F1 | FPR | Visual Acc | Audio Acc | Text Acc | TS-Verified IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V3.0` | 0.9260 | 0.9472 | 0.1028 | — | — | — | — |
| `V4.0` | 0.9178 | 0.9405 | 0.0841 | — | — | — | — |
| **`V4-Base`** | **0.9260** [0.8839, 0.9541] | **0.9476** | 0.1215 | 0.9096 | 0.9662 | 0.8750 (7/8) | 0.9303 |
| **`V4.1`** | **0.9260** [0.8839, 0.9541] | **0.9476** | 0.1215 | 0.9096 | 0.9662 | **1.0000 (8/8)** | 0.9303 |

### B. 獨立未見過 `holdout_v3`（31 組，20 Clusters — 凍結後單次正式驗證）

`holdout_v3` 與 `dev_v5` 624 個來源 ID 完全隔離，涵蓋真實 FIVR/VCSL 剩餘可用配對、專用音訊變換（0.75/1.25/1.5x 變速、±2 半音變調、+10dB 粉紅噪音、-14dB 音量、48k AAC、12 秒部分重疊、同背景音樂不同旁白）、專用文本變換（逐字重複、同講稿異影音、20 秒部分文本重合、同主題語意相似負樣本、EN↔ZH-TW 跨語言、無關演講）及真實困難負樣本。

| 指標 | `V4-Base` | `V4.1` (Locked) |
| :--- | :---: | :---: |
| **Overall Accuracy** | 0.9677 (30/31) | **1.0000 (31/31)** |
| **Overall F1 / FPR / ROC-AUC** | 0.9697 / 0.0000 / 1.0000 | **1.0000 / 0.0000 / 1.0000** |
| **Visual-Only Accuracy** | 1.0000 (7 TP, 24 TN) | **1.0000 (7 TP, 24 TN)** |
| **Audio-Only Accuracy** (25 組) | 0.9200 | **1.0000 (12 TP, 13 TN)** |
| **Text-Only Accuracy** (17 組) | 1.0000 | **1.0000 (8 TP, 9 TN)** |
| **4-Way `text_relation` Accuracy** | 0.8750 (7/8) | **0.8750 (7/8)** |
| **Visual Localization IoU (TS-Verified)** | 0.9382 | **0.9382** |
| **Audio Localization IoU** (2 組) | 0.8667 | **0.8667** |
| **Text Localization IoU** (`ho3_txt_partial_20s`) | 0.3889 (0% recall) | **0.7955 (100% recall)** |

![V4-Base vs V4.1 on Unseen holdout_v3](charts/10_v4base_vs_v41_holdout_v3.png)

---

## 4. 配對統計檢定（`v41_paired_stats.json`）

- **`dev_v5` (`V4.0` vs `V4-Base`)**：`delta_acc = -0.0082`（Clustered Bootstrap 95% CI `[-0.0270, 0.0060]`），不一致配對 `7 vs 4`，McNemar `p = 0.5488`。
- **`dev_v5` (`V4.1` vs `V4-Base`)**：`delta_acc = 0.0000`（95% CI `[0.0000, 0.0000]`，McNemar `p = 1.0000`）— 證明 `V4.1` 在綜合分類上零退步，同時修正文本獨立分類至 8/8。
- **`holdout_v3` (`V4.1` vs `V4-Base`)**：`delta_acc = +0.0323`（95% CI `[0.0000, 0.1304]`），`delta_f1 = +0.0303`（95% CI `[0.0000, 0.2224]`），不一致配對 `0 vs 1`（`V4.1` 修補 `ho3_txt_partial_20s` 與音訊變調邊界）。

---

## 5. 效能與資源消耗遙測（`holdout_v3`，31 組 / 41 獨特素材）

| 指標 | `V4-Base` | `V4.1` |
| :--- | :---: | :---: |
| **冷快取總耗時（含提取+比對）** | 82.891s (`78.58s` 提取 + `4.31s` 比對) | **64.817s** (`60.60s` 提取 + `4.21s` 比對) |
| **熱快取總耗時** | 5.003s | **5.087s** |
| **單對比對 P50 / P95 延遲** | 86.25ms / 681.52ms | **86.12ms / 668.15ms** |
| **平均 CPU 使用率** | 18.37% | **13.61%** |
| **RAM 峰值** | 2276.7 MB | 2386.7 MB |
| **GPU VRAM 峰值** | 1479.5 MB | **808.7 MB** |

---

## 6. 限制與後續方向

1. **YouTube 公開資料集連結失效（Link-Rot）**：FIVR-200K 與 VCSL 為較早期 YouTube 影片 ID，於 `holdout_v3` 嘗試下載時多數來源已下架或遭人機驗證擋下，最終取得 2 組 FIVR IS 與 4 組 VCSL 有效配對，其餘真實配對透過未重複下載之 TED-Ed 雙語演講與公開領域片段補充。
2. **極端同場景不同視角 (`fivr_CS`) 與跨鏡頭剪輯 (`fivr_DS`) 權衡**：`dev_v5` 上移除 SIFT+RANSAC 後 DS 維持 `15/24`，但 `fivr_CS` 仍有 `7/20` 誤判，後續若需再降 CS 誤判，需研究專為跨視角語意區分設計的時序-結構模型，而非單應性 2D 平面驗證。
3. **`text_relation` 細分類邊界**：`holdout_v3` `text_relation_acc = 0.875`（1 組 `semantic_similar` 與邊界樣本），跨語言無詞組輔助時的語意相似與逐字翻譯區分仍依賴嵌入閾值校準。
