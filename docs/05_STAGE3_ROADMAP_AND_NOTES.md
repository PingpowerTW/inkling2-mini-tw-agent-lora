# 05. Stage 3 精準微調藍圖、AI Skill 規範筆記與 GSQ-RCO 效率研究

本文件記錄後續兩階段進化路線：**第一階段（精準與確實：Stage 3）** 與 **第二階段（推論效率：GSQ-RCO 全進 12GB 顯存＋Prompt Cache＋Code Mode）**。

---

## 一、 Stage 3 精準微調與規範重點（整合自三支 AI Skill 實戰案例）

### 1. Oh My Hermes 工作流與實證門禁（`rlaope/oh-my-hermes`）
- **Verification Gate（結案門禁）**：AI 口頭說「改好了」不算完成，必須實際跑過測試或驗證指令（`pest` / `cargo check` / `tsc` / `curl`）並貼出真實輸出才算結案。
- **輕量前綴指令（納入 Stage 3 訓練集，適合 Telegram `永全 PIP`）**：
  - `/interview`：需求模糊時先追問關鍵決策點，不急著寫扣。
  - `/plan`：複雜相依任務先交【規劃與驗證閉環】，等阿全點頭再動手。
  - `/verify`：強制執行實際驗證並回報結果。
- **避坑**：不把 150 個 skill 全塞進 System Prompt，避免稀釋注意力與拖慢 pre-fill。

### 2. Anthropic Prompt Audit / Prompt Cache / Hillclimb（Lance Martin）
- **刪除冗餘與互相打架的提示詞（`prompt-audit`）**：
  - 官方實測寫「再檢查一次 (`verify twice`)」導致成本 +48%、準確率 0 提升；寫「要非常徹底 (`be maximally thorough`)」使無謂工具呼叫從 `0.07` 暴增到 `0.95`。
  - 規則互相衝突會直接導致模型卡住或誤判。
- **顧好 Prompt Cache（R26 `llama-server` 必做）**：
  - **嚴禁把動態時間戳記（如「現在時間 09:41」）或變動快照放在 System Prompt 最前面**，差一個字整段 KV Cache 前綴就作廢（官方實測顧好快取最多省 ~72%）。
  - 靜態 `SOUL.inkling2.md` 與工具宣告固定置頂；動態時間與 `CONTEXT_SNAPSHOT.md` 放對話後段。
- **練習題 vs 考試題分家（`hillclimb`）**：
  - Stage 3 獨立切出 **10～15 題 Hold-out 盲測集**（不進訓練集），專門檢驗去 AI 味、禁 `**` 加粗、防空 `【 】`、證據優先與工具呼叫準確率，防止死背訓練題。

### 3. Claude Code「Code Mode」批量工具思維
- 傳統 Agent 讀 40 個檔案需連續呼叫 40 次工具，中間雜訊全部塞爆 Context 且每輪重複傳完整工具清單。
- **納入 Stage 3 多輪工具訓練**：遇到批次掃描 log、檢查多檔、篩選搜尋結果時，優先寫一段**單次執行的精簡 Python / Shell 腳本**直接回傳篩選後的結果，把 10 輪工具壓成 1 輪（大幅減少 R26 等待輪數與 Context 污染）。

### 4. Stage 3 訓練目標（接續 V2 `inkling2-tw-7phase-lora-hf.tar.gz`）
- 補齊真實多輪 `tool_calls` → `tool` → `assistant` 軌跡（`CONTEXT_SNAPSHOT.md` 過期重產、MCP 先讀 `--schema` 與 3 次失敗停手回報、Bob 排障實證）。
- 補齊「拒絕瞎編日期/檔名」負樣本與修復 V2 殘留瑕疵（空 `【 】` 括號、程式碼下方誤用 `**`）。

---

## 二、 效率優化候選基底：`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`

- **來源**：https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF （2026/11/26 發布，Apache 2.0）
- **核心技術**：由 IST Austria DASLab 以 **GSQ（Gumbel-Softmax Quantization）** ＋ **RCO（Riemannian Constrained Optimization）** 依各張量敏感度動態分配混合低位元精度，產出標準 GGUF（相容 `llama.cpp` 與我們的 `--lora` FP16 外掛）。
- **關鍵設計**：`token_embd.weight`（0.93 GB）保留 BF16 且由 `llama.cpp` 自動放系統 RAM，**不佔任何 GPU VRAM**。

### RTX 3060 12GB 適配分析（突破 12 tok/s CPU Offload 瓶頸）

| 版本 | 平均 bpw | GPU 佔用 | CPU Embedding | 總大小 | 與 RTX 3060 12GB + 64K Q8 KV (~1.16 GB) 適配 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `IQ2_S` | 2.75 | **8.05 GB** | 0.93 GB | 8.98 GB | 全模型進 GPU + 64K KV + DSpark 草稿，餘裕極大 |
| `Q2_K_XL` | 3.00 | **8.86 GB** | 0.93 GB | 9.79 GB | 全模型進 GPU (~10.0 GB) + 64K KV + 選配 DSpark (0.40 GB) |
| `IQ3_XXS` | 3.25 | **9.68 GB** | 0.93 GB | 10.61 GB | **極推薦平衡點**：全模型 100% 進 GPU (~10.84 GB) + 64K KV，**免 CPU 專家卸載** |
| `IQ3_S` | 3.50 | **10.50 GB** | 0.93 GB | 11.43 GB | **精度最高（99.2% 原版平均分）**：32K 可全進 GPU，64K 僅需把 1～2 層外圍專家放 CPU |

- **附帶加分項**：同一倉庫已提供 **`dspark-Inkling-2-Mini-Q8_0.gguf`（0.40 GB）** 投機解碼草稿模型與 `mmproj-Inkling-2-Mini-BF16.gguf`（0.64 GB）。
- **第二階段（效率優化）實測計畫**：等 Stage 3 精準 LoRA 完訓後，在 R26 上將 `UD-Q4_K_M` 與 `GSQ-RCO-IQ3_XXS` / `IQ3_S` 掛上同一支 V3 FP16 LoRA 進行實戰品質與 `tok/s` 對比測試。
