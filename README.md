# Inkling 2 Mini — Taiwan Dev Partner & Agent LoRA (V1 → V3)

將 **Thinking Machines Lab `Inkling-2-Mini` (26.4B Looped Multimodal MoE，3.4B～5.4B active)** 在 **Google Colab L4 (22GB VRAM)** 完成低資源專項微調，並無損部署至 **RTX 3060 12GB + CPU (`llama.cpp`)** 的完整實戰專案。

本專案完整記錄從 **V1（踩坑）→ V2（去客服純淨化）→ V3（Agent 多輪工具 / Verification Gate / Code Mode）→ RTX 3060 21.82 tok/s + 97.3% Prompt Cache 實測調校** 的全過程。

> 📦 **預訓練權重下載（FP16 GGUF LoRA + HF PEFT 備份）**：
> - **Rust / TypeScript / PHP + 7-Phase 版 (`v3.0.0`)**：前往 **[GitHub Releases v3.0.0](https://github.com/PingpowerTW/inkling2-mini-tw-agent-lora/releases/tag/v3.0.0)** 下載 `inkling2-tw-7phase-v3-lora-f16.gguf`（33.4 MB，240 個 F16 張量）。
> - **ASP.NET Core / C# (.NET 8/9) 專項版（排除 7-Phase，`v3.1.0-aspnet`）**：前往 **[GitHub Releases v3.1.0-aspnet](https://github.com/PingpowerTW/inkling2-mini-tw-agent-lora/releases/tag/v3.1.0-aspnet)** 下載 `inkling2-tw-aspnet-lora-f16.gguf`（33.4 MB，240 個 F16 張量）。

---

## 一、 演進歷程：從踩坑到專精（V1 → V2 → V3 → ASP.NET C# 分支）

| 版本 | 訓練資料重點 | 關鍵修正與實測觀察 |
| :--- | :--- | :--- |
| **V1** | 混入 PipBot 智慧客服 (`[FLEX_CARD]`) + HF 百科問答 + 7-Phase（120 筆） | 客服與百科說教腔稀釋工程語氣，Telegram 實測出現「`您好！😊✨ ... 我很樂意給您建議和協助`」的僵硬套話。 |
| **V2** | 徹底移除客服與 HF 語料，純手工三合一（144 筆：`tw_partner_tone` + `Rust/TS/PHP` + `7-Phase/Hermes`），同步設計精簡版 `SOUL.inkling2.md` | 消除客服腔（Loss `1.4565` → `1.1281`）；修正詞彙表全局替換 `"配置"` / `"水平"` 的誤傷；發現單詞短訊仍偶爾輸出空 `【 】`。 |
| **V3 (現行全端推薦)** | 接續 V2 HF LoRA 增量微調（120 筆）：加入 **24 筆多輪原生 `tool_calls` 軌跡**、Verification Gate、`/interview` `/plan` `/verify` 前綴、Code Mode 批量腳本與防幻覺樣本 | Loss 收斂至 **`1.2708`**；**10 題獨立 Hold-out 盲測 `** 違規=0｜空 【 】=0｜AI 客套詞=0`**，具備原生呼叫單次批次腳本與 MCP 3 次停損能力。 |
| **ASP.NET C# (`v3.1.0-aspnet`)** | 從原生基底獨立重練（120 筆 = 60 核心×2，**嚴格排除 7-Phase / Ponytail**）：Minimal API、`TypedResults`、EF Core `.AsNoTracking()` / N+1 / 交易鎖、Dapper、`IServiceScopeFactory`、`Channel<T>`、`FixedTimeEquals` + 24 筆 `dotnet test` / Serilog Code Mode / MCP 多輪軌跡 | Stage 1 Loss `1.3752` → Stage 2 Loss **`1.0065`**；**10 題 ASP.NET Hold-out 盲測 `** 違規=0｜空 【 】=0｜AI 客套詞=0`**。 |

---

## 二、 核心技術突破：在 Colab L4 (22GB) 練 26.4B Looped MoE

`Inkling-2-Mini`（`inkling2_loop`）直接 `from_pretrained` 會撐爆 83GB RAM 與 22GB VRAM，[`colab/train_inkling2_colab.py`](colab/train_inkling2_colab.py) 實作了四道關鍵解法：

1. **串流凍結專家壓縮 (`load_inkling2_with_streaming_experts`)**：關閉多執行緒異步載入（`HF_DEACTIVATE_ASYNC_LOAD=1`），逐層於 GPU 即時將 24 層 MoE Experts 壓為 Per-Group-64 INT4（L4 22GB）或 Per-Row INT8（A100 40GB），將模型基底壓進 `15.14 GB VRAM`。
2. **`ChunkedLossTrainer`**：僅針對 Assistant / Tool-Call tokens（讀取 `chat_template.jinja` 的 `{% generation %}` mask）分塊每 128 tokens 投影 `lm_head` + `logit_softcap`，省下 ~1.5 GB 峰值顯存（Stage 3 峰值 `21.69 GB`）。
3. **精準 LoRA 目標層**：只掛語言骨幹 `self_attn`（`q_proj.linear`、`k_proj.linear`、`v_proj.linear`、`o_proj.linear`、`o_proj.gate_proj`，`r=32, lora_alpha=64`），完整避開視覺塔避免汙染多模態能力。
4. **無損 FP16 GGUF LoRA 轉換**：自動重映射鍵名至 `llama.cpp` `inkling2_loop` 規格（`wq_du` / `wk_dv` / `wv_dv` / `wo_ud` / `gate_attn`），並繞過 `dequant_model` 遠端依賴，產出 **33.4 MB** FP16 `.gguf` 直接外掛，完全免去二次量化失真。

### 10 題獨立 Hold-out 盲測（[`dataset/eval_inkling2_v3_holdout.jsonl`](dataset/eval_inkling2_v3_holdout.jsonl)）
與訓練集 `0` 重疊的實戰檢驗結果（自動化稽核 `** 違規=0 | 空 【 】=0 | AI 客套詞=0`）：
- **Telegram 短訊（`"Alice，inkling 2 mini"`）**：直出 `「收到，Alice 在線。」`（零問候套話、零幻覺日期）。
- **`/interview` / `/plan`**：模糊需求先問清邊界、多系統拆分先出【規劃先行】待確認。
- **Verification Gate 陷阱**：拒絕「口頭宣布改完結案」，要求先貼真實 diff 與測試輸出。
- **Code Mode（40 天 log 統計）**：不逐檔呼叫 `read_file`，直接發出單次 `run_command` 批次腳本篩出結果。
- **MCP 3 次停損**：連續 3 次 `401 Unauthorized` 後立刻停止重試並回報處理方式。
- **Rust / PHP 8.3 / TypeScript**：遵循 Ponytail 極簡階梯、無 `any`、無生產接縫。

---

## 三、 RTX 3060 12GB + CPU 實測效能調校（不換模型提速 2.85×）

在 R26（Windows / RTX 3060 12GB + 6C12T CPU）搭配 `Inkling-2-Mini-UD-Q4_K_M.gguf` + `mmproj-BF16.gguf` + `V3 FP16 LoRA` + `64K Context (-c 65536 -ctk q8_0 -ctv q8_0)` 實測：

### 1. 分層 `-ot` 梯度實測對照（核心策略：循環 3 次的 `blk.6`～`17` 全進 GPU）

因 `Inkling-2-Mini` 中間 12 層（`blk.6`～`17`）每生成 1 個 token 會循環跑 **3 輪**，把這 12 層優先塞滿 RTX 3060 剩餘 VRAM 帶來的加速遠大於外圍層（務必加上 `--fit off` 避免被自動配置覆蓋）：

| 檔位 | `-ot` 卸載策略（GPU 保留核心層數） | VRAM 佔用 / 剩餘 | Prompt `tok/s` | Eval `tok/s` | TTFT 首字 | 總耗時 (220 tok) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **A (基準)** | `.ffn_.*_exps.=CPU`（0 層核心） | 4,489 / 7,627 MiB | 9.71 | **7.65** | 8.687s | 32.011s |
| **B** | 留 `blk.6–11`（6 層核心） | 7,767 / 4,349 MiB | 14.58 | 10.96 | 5.845s | 25.538s |
| **C** | 留 `blk.6–13`（8 層核心） | 8,863 / 3,253 MiB | 16.63 | 13.42 | 5.137s | 21.194s |
| **D** | 留 `blk.6–15`（10 層核心） | 9,957 / 2,159 MiB | 19.08 | 17.67 | 4.479s | 16.644s |
| **E (勝出)** | 留 `blk.6–17`（**全 12 層核心**） | 11,055 / **1,061 MiB** | **23.13** | **21.82** | **3.723s** | **13.540s** |

### 2. CPU 執行緒與 Prompt Cache 實證
- **執行緒甜蜜點**：`-t 6 -tb 12 -np 1`（生成鎖實體核數、讀取開邏輯執行緒數）跑出最高 **`21.83 tok/s`**。
- **Prompt Cache（首字快 7.5 倍）**：固定無動態時間戳記的 [`deploy/SOUL.inkling2.md`](deploy/SOUL.inkling2.md) 前綴在連續請求命中 **`768 / 789 tokens`（97.3%）**，TTFT 從 `5.620s` 降至 **`0.747s`**（總回覆 **`3.893s`**）。
- **為什麼 64K Context 裝得進 12GB？**：24 層中有 20 層為 `sliding_window_size: 1024`，僅 4 個實體全注意力層隨長度成長，開啟 `-fa on -ctk q8_0 -ctv q8_0` 後 64K KV Cache 僅多佔 ~`1.16 GB`。

---

## 四、 快速開始（Deploy on RTX 3060 12GB）

1. 更新並編譯 `llama.cpp`（2026/11/20 以後包含 `inkling2_loop` 之 `master`）。
2. 下載基底 GGUF（如 `unsloth/Inkling-2-Mini-GGUF` 的 `UD-Q4_K_M` 或 `ggml-org/Inkling-2-Mini-GGUF` 的 `Q8_0` / `NVFP4`）與 [Release v3.0.0](https://github.com/PingpowerTW/inkling2-mini-tw-agent-lora/releases/tag/v3.0.0) 的 `inkling2-tw-7phase-v3-lora-f16.gguf` 放入 `lora/`。
3. 執行對應啟動腳本（已預帶檔位 E `-ot`、`--fit off`、`-c 65536`、`--reasoning-format deepseek`）：
   - Windows（V3 Rust/TS/PHP）：[`deploy/run_pipbot_llm_rtx3060.bat`](deploy/run_pipbot_llm_rtx3060.bat)
   - Windows（ASP.NET C# 專項）：[`deploy/run_aspnet_llm_rtx3060.bat`](deploy/run_aspnet_llm_rtx3060.bat)
   - Linux / WSL：[`deploy/run_pipbot_llm_rtx3060.sh`](deploy/run_pipbot_llm_rtx3060.sh)
   - Agent System Prompt 範本：[`deploy/SOUL.inkling2.md`](deploy/SOUL.inkling2.md)

---

## 五、 專案目錄與詳細文件

- **微調與資料工具**：
  - [`config/tw_anti_ai_rules.json`](config/tw_anti_ai_rules.json)：台灣開發詞彙轉換表與去 AI 味黑名單
  - [`scripts/tw_anti_ai_linter.py`](scripts/tw_anti_ai_linter.py)：用語清洗、去 AI 廢話與 `**` 違規檢查
  - [`scripts/build_v2_dataset.py`](scripts/build_v2_dataset.py) / [`scripts/build_v3_precision_dataset.py`](scripts/build_v3_precision_dataset.py)：V2 與 Stage 3 資料集與 Hold-out 建置腳本
  - [`scripts/build_aspnet_dataset.py`](scripts/build_aspnet_dataset.py)：ASP.NET Core / C# 純淨資料集（[`dataset/train_inkling2_aspnet.jsonl`](dataset/train_inkling2_aspnet.jsonl)）與盲測集（[`dataset/eval_inkling2_aspnet_holdout.jsonl`](dataset/eval_inkling2_aspnet_holdout.jsonl)）建置腳本
  - [`colab/train_inkling2_colab.py`](colab/train_inkling2_colab.py)：Colab 低顯存串流壓縮訓練＋FP16 GGUF 轉換核心腳本
- **文件指南 (`docs/`)**：
  - [`01_INSTALL_AND_DEPLOY.md`](docs/01_INSTALL_AND_DEPLOY.md)：RTX 3060 安裝、64K Context 與 Systemd 部署指南
  - [`02_TRAINING_GUIDE.md`](docs/02_TRAINING_GUIDE.md)：Colab 訓練細節與 `INIT_ADAPTER_DIR` 增量續訓流程
  - [`03_NOTES_AND_PITFALLS.md`](docs/03_NOTES_AND_PITFALLS.md)：`torchao` 衝突、Chat Template、詞彙誤傷等實戰避坑紀錄
  - [`04_AI_HANDOFF_PROMPT.md`](docs/04_AI_HANDOFF_PROMPT.md)：交辦 AI 驗收與續訓標準手冊
  - [`05_STAGE3_ROADMAP_AND_NOTES.md`](docs/05_STAGE3_ROADMAP_AND_NOTES.md)：Skill 規範萃取與後續 `GSQ-RCO` 效率研究

## License

Apache License 2.0（與上游 [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) 一致），詳見 [`LICENSE`](LICENSE)。
