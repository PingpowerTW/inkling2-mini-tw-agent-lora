# 02. 微調訓練指南 (Google Colab × Inkling-2-Mini)

本文件詳述如何擴增資料集、執行台灣用語／去 AI 化過濾，以及在 Google Colab GPU 上重新訓練或接力續訓 `thinkingmachines/Inkling-2-Mini`（26.4B Looped Multimodal MoE）。

---

## 一、 資料集建置與淨化管線

### 1. 用語守則與去 AI 化規則
- 規則檔：[`config/tw_anti_ai_rules.json`](../config/tw_anti_ai_rules.json)
- 過濾腳本：[`scripts/tw_anti_ai_linter.py`](../scripts/tw_anti_ai_linter.py)
  - 強制轉換 110+ 組兩岸技術／商務詞彙（如 `數組 -> 陣列`、`異步 -> 非同步`、`緩存 -> 快取`、`包郵 -> 免運`）。
  - 自動移除 AI 罐頭說教開頭與結尾（如「當然可以！」、「這是一個非常好的問題」、「總而言之」、「希望這對您有幫助」）。
  - 嚴格驗證 PipBot `[FLEX_CARD]` JSON 結構與按鈕長度（2~15 字）。

### 2. 建置 V2 純淨開發夥伴資料集（徹底去除 RAG 客服與說教腔）
V1 經驗證實：混入 PipBot 客服話術、`[FLEX_CARD]` 與未改寫的 HF 百科語料，會使模型產生「您好！😊✨ 我很樂意給您建議和協助」的僵硬客服口氣。
V2 已改由 [`scripts/build_v2_dataset.py`](../scripts/build_v2_dataset.py) 專精產出純淨三合一訓練集 [`dataset/train_inkling2_v2.jsonl`](../dataset/train_inkling2_v2.jsonl)：

```powershell
# 產出 V2 純淨 144 筆訓練集（72 筆不重複核心樣本 × 2）並驗證 0 客服與 0 ** 違規加粗
python d:\AI\Model\scripts\build_v2_dataset.py
```

三大核心比例：
- **純台灣夥伴口氣 & 去 AI 化（~42%）**：Telegram 日常短訊接球、Evidence First、禁用 `**` 加粗（改用 `【 】`）。
- **Rust / TypeScript / PHP (Laravel) 實戰（~44%）**：台灣正統技術詞彙 × Ponytail 精簡代碼七階梯。
- **7-Phase × Hermes 工作流（~14%）**：Phase 0 規劃確認、Phase 1 根因定位、外科手術式編輯、MCP 連敗 3 次停損、Phase 5 審查。

---

## 二、 核心訓練架構設計（`train_inkling2_colab.py`）

由於 `Inkling-2-Mini` 剛釋出且採用混合精度 NVFP4 / MXFP8 與循環層（`Inkling2LoopForConditionalGeneration`），[`colab/train_inkling2_colab.py`](../colab/train_inkling2_colab.py) 實作了以下關鍵機制：

1. **串流專家壓縮 (`load_inkling2_with_streaming_experts`)**：
   - 強制 `HF_DEACTIVATE_ASYNC_LOAD=1`，避免多執行緒同時解包 24 層 MoE Experts 成 BF16（~53 GB）撐爆系統 RAM。
   - 逐層解包當下於 GPU 即時將凍結的 `Inkling2LoopExperts` (`gate_up_proj`, `down_proj`) 轉為：
     - **L4 (22 GB VRAM)**：Per-Group-64 對稱 **INT4** 打包（約佔 13 GB VRAM）。
     - **A100 40GB**：Per-Row 對稱 **INT8**（約佔 24.5 GB VRAM）。
     - **A100 80GB / H100**：原生 **BF16**。
2. **原生對話模板與精準 Loss Mask**：
   - 使用 `AutoProcessor.apply_chat_template(..., tools=tools, reasoning_effort="low", return_assistant_tokens_mask=True)`。
   - 自動識別 `chat_template.jinja` 內建的 `{% generation %}` 標記，僅對 Assistant（含原生 Tool Calls）計算梯度，不浪費算力背誦 User 輸入或長篇 RAG Context。
3. **`ChunkedLossTrainer`（省下 ~1.5 GB VRAM）**：
   - 過濾掉 `labels == -100` 的 Token 後，以每批 `128` 個有效 Token 分塊送入 `lm_head` + `logit_softcap` 計算 Cross-Entropy，避免產生整段 `(1, S, 201024)` FP32 Logits 造成 OOM。
4. **LoRA 目標層**：
   - 鎖定語言骨幹之 `q_proj.linear`、`k_proj.linear`、`v_proj.linear`、`o_proj.linear`、`o_proj.gate_proj`（`r=32, lora_alpha=64`），完整避開 `visual` 視覺模組。

---

## 三、 本次訓練實測基準（V2 → V3 精準多輪增量版，2026/11/24～11/28）

- **訓練環境**：Google Colab `NVIDIA L4`（22.0 GB VRAM），`MAX_SEQ_LENGTH=1280`
- **V2 純淨基底訓練**：[`dataset/train_inkling2_v2.jsonl`](../dataset/train_inkling2_v2.jsonl)（144 筆）
  - Stage 1（Steps 1–15, `lr=1.8e-4`）：`2771.0s` | Peak VRAM `21.21 GB` | Loss `1.4565`
  - Stage 2（Steps 16–30, `lr=1.0e-4`）：`2667.9s` | Peak VRAM `21.21 GB` | Loss `1.1281`
- **V3 Stage 3 精準與 Agent 增量訓練**（接續 V2 HF LoRA）：[`dataset/train_inkling2_v3.jsonl`](../dataset/train_inkling2_v3.jsonl)（120 筆 = 36 筆新增核心×2 + 48 筆 V2 重播，含 24 筆多輪 `tool_calls` 軌跡）
  - Stage 3（15 Steps, `lr=6e-5`）：`2820.9s` | Peak VRAM `21.69 GB` | Loss `1.2708`
  - **10 題獨立 Hold-out 盲測**（[`dataset/eval_inkling2_v3_holdout.jsonl`](../dataset/eval_inkling2_v3_holdout.jsonl)）：`** 違規=0 | 空 【 】=0 | AI 客套詞=0`
- **最新輸出產物**：[`inkling2-tw-7phase-v3-lora-f16.gguf`](https://github.com/PingpowerTW/inkling2-mini-tw-agent-lora/releases/tag/v3.0.0)（33.4 MB，240 個 F16 張量）

---

## 四、 透過 `colab` CLI 接力續訓操作流程

若未來要從 [`inkling2-tw-7phase-v3-lora-hf.tar.gz`](https://github.com/PingpowerTW/inkling2-mini-tw-agent-lora/releases/tag/v3.0.0) 繼續增量微調：

1. 開啟 Colab（優先 `A100`，無資源時自動退回 `L4`）並安裝依賴（注意需重啟 Kernel 且若環境有舊版 `torchao` 會與 `peft` 衝突須先 `pip uninstall -y torchao`）：
   ```bash
   pip install -q --upgrade git+https://github.com/huggingface/transformers.git hf_transfer gguf
   ```
2. 解壓 `inkling2-tw-7phase-v3-lora-hf.tar.gz` 至 `/content/prev_lora`。
3. 設定環境變數啟動續訓：
   ```bash
   INIT_ADAPTER_DIR=/content/prev_lora \
   LEARNING_RATE=5e-5 \
   OUTPUT_NAME=inkling2-tw-7phase-v4-lora \
   DATASET_PATH=/content/new_dataset.jsonl \
   EVAL_DATASET_PATH=/content/eval_inkling2_v3_holdout.jsonl \
   python3 -u /content/train_inkling2_colab.py
   ```
4. 腳本會自動完成訓練、V2 三合一驗收測試，並將 PEFT 權重鍵名對齊 `llama.cpp` 規範後轉出新的 FP16 `.gguf`。
