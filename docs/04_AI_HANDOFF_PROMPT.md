# 04. 交辦 AI 執行文件 (AI Agent Handoff SOP)

本文件為「交辦下一位 AI Agent（或本機／遠端運維 Agent）」直接執行的標準作業手冊。當您需要由 AI 接手**主機部署、`llama.cpp` 升級、PipBot 聯調測試或下一輪資料擴增續訓**時，可直接將本文件內容連同任務指令交給 AI 執行。

---

## 一、 專案背景與關鍵事實（不可自行臆測）

- **專案來源（GitHub 公開倉庫與 Releases，可直接抓檔）**：
  - GitHub Repository：https://github.com/PingpowerTW/inkling2-mini-tw-agent-lora
  - GitHub Releases (`v3.0.0`)：https://github.com/PingpowerTW/inkling2-mini-tw-agent-lora/releases/tag/v3.0.0 （含 `inkling2-tw-7phase-v3-lora-f16.gguf` 與 `inkling2-tw-7phase-v3-lora-hf.tar.gz`）
  - 目錄結構：`deploy/`、`docs/`、`scripts/`、`config/`、`dataset/`、`colab/`
- **模型架構**：`thinkingmachines/Inkling-2-Mini`（26.4B Looped Multimodal MoE，`inkling2_loop`）
- **已訓練完成之 V3 精準多輪無損產物（純台灣夥伴口氣 × 多輪 Agent 工具 / Code Mode / Verification Gate × Rust/TS/PHP × 7-Phase）**：
  - GGUF FP16 LoRA：`inkling2-tw-7phase-v3-lora-f16.gguf`（33.4 MB，240 個 `F16` 張量，從 Release `v3.0.0` 下載至 `lora/`）
  - HF PEFT LoRA 備份：`inkling2-tw-7phase-v3-lora-hf.tar.gz`
  - 精簡系統提示：`deploy/SOUL.inkling2.md`（對齊 Telegram `【 】` 禁用 `**` 排版與 Hermes/7-Phase 紀律）
- **目標部署硬體**：R26 / R3600 主機搭載 **NVIDIA RTX 3060 12GB VRAM + 多核 CPU + ≥32GB RAM**，監聽 `Port 8080`。

---

## 二、 任務 A：交辦 AI 於主機完成部署與 PipBot 聯調驗收

> **請 AI 嚴格依序執行以下步驟，未通過驗收門禁前嚴禁宣稱上線完成：**

### Step 1：檢查與升級 `llama.cpp`
1. 確認主機 `llama-server` 路徑（優先檢查 `~/llama.cpp/build/bin/llama-server`）。
2. 檢查 `llama.cpp` git commit 日期是否涵蓋 `inkling2_loop`（2026/11/20 後）；若為舊版，執行：
   ```bash
   cd ~/llama.cpp && git pull && cmake -B build -DGGML_CUDA=ON && cmake --build build -j$(nproc)
   ```

### Step 2：準備基底模型與微調 LoRA
1. 檢查 `df -h` 與 `free -h`：
   - 若可用 RAM ≥ 48GB：下載 `ggml-org/Inkling-2-Mini-GGUF` 的 `Inkling-2-Mini-Q8_0.gguf`（25.91 GB）。
   - 若可用 RAM 為 32GB：下載 `Inkling-2-Mini-IQ4_NL.gguf`（16.42 GB）。
   - 若需圖片 OCR：同步下載 `mmproj-Inkling-2-Mini-Q8_0.gguf`（0.32 GB）。
2. 將 `inkling2-tw-7phase-v3-lora-f16.gguf` 複製到主機模型目錄（Windows 建議 `D:\AI\Model\lora\`，Linux 建議 `~/models/`）。
3. 若主機為 Telegram / OpenClaw (`Alice / 永全 PIP`)，建議同步更新使用精簡版 `deploy/SOUL.inkling2.md`。

### Step 3：啟動 `llama-server`（必須開啟專家 CPU 卸載與 64K+ Context 支援）
1. 檢查 `Port 8080` 是否被舊服務佔用；若有舊服務請先優雅停止。
2. 執行啟動腳本 `deploy/run_pipbot_llm_rtx3060.bat`（Windows）或 `.sh`（Linux），確認帶齊 `-ngl 99 -ot ".ffn_.*_exps.=CPU" -c 65536 -b 1024 -ub 512 -fa on -ctk q8_0 -ctv q8_0 --lora ...inkling2-tw-7phase-v3-lora-f16.gguf --jinja --reasoning-format deepseek --port 8080`。
   - 若基底使用 `UD-Q4_K_M` 且 12GB VRAM 還有餘裕，可用分層 `-ot` 將循環 3 次的核心層 `blk.6`～`blk.17` 留回 GPU，實測對比 `tok/s`。

### Step 4：四項強制驗收測試（貼出真實 `curl` 回應作為證據）
1. **健康與模型別名檢查**：`curl -s http://127.0.0.1:8080/v1/models` 必須回傳 `200 OK`。
2. **Telegram 短訊去 AI 口吻測試**：送出「`inkling 2 mini`」或「`在嗎？測一下`」，確認無「您好！」「😊✨」「我很樂意協助」，且無 `**` 粗體星號。
3. **7-Phase Planning Ritual 測試**：送出模糊重構需求，確認模型先停下來反問關鍵邊界與權衡，不直接瞎寫。
4. **Rust / TS / PHP Ponytail 實戰測試**：請模型寫一段 Rust `Axum` 或 Laravel `lockForUpdate()` 程式碼，確認使用台灣正統技術詞彙（陣列、物件、非同步、快取、記憶體），並確認 `reasoning_effort: "low"` 正確分離 `reasoning_content` 與 `content`。

---

## 三、 任務 B：交辦 AI 執行下一輪資料擴增與續訓

> **當使用者提供新的開發實戰語料時執行：**

1. **禁止從頭重練**，應接續 `inkling2-tw-7phase-v3-lora-hf.tar.gz` 進行增量微調（`INIT_ADAPTER_DIR`）。
2. 所有新語料**必須**先經過 `scripts/tw_anti_ai_linter.py` 清洗與 `**` 禁用檢查。
3. 使用 Google Colab CLI（`0.8.0+`）前先確認 `colab usage` 與剩餘點數（若預裝 `torchao` 衝突需先 `pip uninstall -y torchao`）。
4. **強制安全紀律**：
   - 嚴禁使用無監控背景 `nohup` 後斷開（Colab Pro 無互動約 15~20 分鐘會回收 VM）。
   - 必須保留 `HF_DEACTIVATE_ASYNC_LOAD=1` 與 `ChunkedLossTrainer`，防止 83GB RAM / 22GB L4 VRAM OOM。
   - 訓練與 GGUF 轉換完成並下載回本機後，**第一時間執行 `colab stop -s <session>` 並檢查 `Active assignments: 0`**。
