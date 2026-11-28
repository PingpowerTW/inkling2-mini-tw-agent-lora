---
name: colab-moe-finetune
description: >
  大型稀疏 MoE / Looped Transformer（如 Inkling-2-Mini 26.4B）於 Google Colab (L4 22GB / A100 40GB) 之端到端低資源微調、台灣用語與去 AI 化資料淨化、FP16 無損 LoRA GGUF 匯出，以及 RTX 3060 12GB + CPU `llama.cpp` 無損部署指南。
  觸發詞：微調模型, Inkling-2-Mini, inkling2_loop, Colab 微調, colab-cli 訓練, MoE LoRA, 台灣用語微調, 去AI化語料, PipBot SFT, FP16 LoRA GGUF, convert_lora_to_gguf, RTX 3060 卸載, -ot exps=CPU.
---

# 🧠 Colab MoE & Inkling-2 Fine-Tuning + Lossless LoRA Deployment

將實戰踩坑驗證過的 **「Google Colab 串流壓縮訓練 ➔ FP16 無損 GGUF LoRA 轉換 ➔ RTX 3060 12GB + CPU 專家卸載上線」** 固化為零浪費算力的標準作業流。

---

## 📚 內附資源與腳本 (`./scripts/`, `./references/`)

- [`scripts/tw_anti_ai_linter.py`](scripts/tw_anti_ai_linter.py)：台灣正統軟工/商務詞彙強制轉換 + 去 AI 化說教切除 + PipBot `[FLEX_CARD]` JSON 驗證器。
- [`references/tw_anti_ai_rules.json`](references/tw_anti_ai_rules.json)：110+ 組兩岸用語替換表與 AI 罐頭句型黑名單。
- [`scripts/train_inkling2_colab.py`](scripts/train_inkling2_colab.py)：支援 `Inkling2LoopForConditionalGeneration` 之串流專家壓縮（L4 INT4 / A100 INT8）、`ChunkedLossTrainer`、原生 `{% generation %}` 遮罩與 GGUF 鍵名自動映射腳本。
- [`references/pitfalls_and_architecture.md`](references/pitfalls_and_architecture.md)：深度除錯紀錄與實測 VRAM / 速度基準。

---

## 1. Colab CLI 算力紀律（防斷線與防空燒鐵律）

1. **CLI 版本強制門禁**：`google-colab-cli` 必須為 **`0.8.0+`**（`0.7.4` 在 GPU `POST /tun/m/assign` 會持續回傳 `503 Service Unavailable`）。升級指令：`uv tool install google-colab-cli@latest --force`。
2. **嚴禁無監控 `nohup` 背景放生**：Google AI Pro 在無瀏覽器互動約 **15～20 分鐘**會回收 VM 並清空 `/content`。
   - 一律使用 **前景同步 `colab exec --timeout 4200`** 串流輸出，搭配 `schedule` 定時檢查。
   - 若總訓練超過 45 分鐘，務必拆為 **15~20 Steps 分段接力**（Stage 1 完畢立刻 `colab download` 抓回 Checkpoint，Stage 2 透過 `INIT_ADAPTER_DIR` + 降學習率續訓）。
3. **3 分鐘探針先行**：首次跑新模型或新序列長度前，先設 `MAX_STEPS=3` 實測真實 `s/step` 與 Peak VRAM，過關才開全量。
4. **完訓立刻關機查帳**：抓回產物後第一時間執行 `colab stop -s <session>` 並以 `colab usage` 確認 `Active assignments: 0`、`Usage rate: 0.00/hr`。

---

## 2. 資料集建置與去 AI 化淨化

1. **對齊原生對話模板（絕不盲猜 ChatML）**：
   - 啟動訓練前必先檢視模型倉庫的 `config.json` 與 `chat_template.jinja`。
   - `Inkling-2-Mini` 使用 `<|message_system|>` / `<|message_user|>` / `<|message_model|>` / `<|content_text|>` 與 `{% generation %}` Mask，不可套用 `<|im_start|>`。
   - 工具呼叫樣本直接寫為標準 OpenAI `tools` + `tool_calls` 結構，交由 `processor.apply_chat_template(..., tools=tools, reasoning_effort="low", return_assistant_tokens_mask=True)` 原生渲染。
2. **台灣用語與去 AI 化過濾**：
   - 所有自建、合成或 HuggingFace 抽樣（如 `TaiwanChat` / `tw-instruct-500k`）語料，訓練前必跑 `tw_anti_ai_linter.py` 清洗。
   - 核心領域樣本（如 PipBot RAG、`[FLEX_CARD]`、7-Phase Ponytail 代碼）採 `2x~3x` 權重混入精選台灣通識語料，兼顧專業強化與泛化不退化。

---

## 3. 低顯存 MoE 訓練核心解法（L4 22GB / A100 40GB）

當目標為 26B 級別 MoE（`Inkling2LoopExperts` 採 3D `nn.Parameter` 且含 NVFP4/MXFP8 反量化）時，直接 `from_pretrained` 會撐爆 83GB RAM 與 22GB VRAM，必須啟用以下四道防線（已實作於 `scripts/train_inkling2_colab.py`）：

1. **同步串流載入**：設定 `HF_DEACTIVATE_ASYNC_LOAD=1`，關閉多執行緒預載，防止同時將 24 層 Experts 解包成 BF16（~53GB）撐爆系統 RAM。
2. **逐層凍結專家壓縮**：在 `core_model_loading.set_param_for_module` 逐層賦值當下，於 GPU 即時將 `gate_up_proj` 與 `down_proj` 壓為：
   - **L4 (22 GB VRAM)**：Per-Group-64 對稱 **INT4** 打包（~13 GB）。
   - **A100 (40 GB VRAM)**：Per-Row 對稱 **INT8**（~24.5 GB）。
   - 同時保留 0-byte 佔位參數、設定 `mod._is_hf_initialized = True` 並呼叫 `loading_info.missing_keys.discard(target_name)`，避免 `transformers` 初始化收尾報錯。
3. **精準 LoRA 目標層**：鎖定語言骨幹之 `q_proj.linear`、`k_proj.linear`、`v_proj.linear`、`o_proj.linear`、`o_proj.gate_proj`（避開 `visual` / `vision_tower`，並將純視覺塔移回 CPU 省 ~0.8GB）。
4. **`ChunkedLossTrainer`（省下 ~1.5GB VRAM）**：先遮罩過濾 `labels == -100`，再以 `128` token 分塊送入 `lm_head` + `logit_softcap` 計算 Cross-Entropy，搭配 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 與 `MAX_SEQ_LENGTH=1280`（L4 實測峰值 `21.64 GB` 穩定完訓）。

---

## 4. FP16 無損 LoRA GGUF 轉換（`llama.cpp` 相容）

**原則**：絕不將 LoRA 合併進 4-bit 基底再二次量化。改為產出獨立的 **FP16 LoRA GGUF（~33 MB）**，推理期動態外掛於高精度基底。

1. **PEFT 鍵名對齊 `tensor_mapping.py`**：
   - `model.language_model.layers.` ➔ `model.layers.`
   - `.self_attn.q_proj.linear.` ➔ `.attn.wq_du.`（`k_proj` ➔ `wk_dv`，`v_proj` ➔ `wv_dv`，`o_proj.linear` ➔ `wo_ud`，`o_proj.gate_proj` ➔ `gate_attn`）
2. **繞過遠端 `dequant_model` 檢查**：呼叫 `llama.cpp/convert_lora_to_gguf.py` 前，先將 `conversion.inkling2.Inkling2Model.dequant_model = lambda self: None`，即可免下載 `hf_quant_config.json` 直接產出 `inkling2_loop` 規格之 240 個 `F16` 張量。

---

## 5. RTX 3060 (12GB) + CPU 無損精度部署範本

1. **升級 `llama.cpp`**：確認伺服器編譯版本為 **2026/11/20 後之 `master`**（支援 `inkling2_loop`）。
2. **依伺服器系統 RAM 挑選官方 GGUF（`ggml-org/Inkling-2-Mini-GGUF`）**：
   - RAM ≥ 48GB：`Inkling-2-Mini-Q8_0.gguf`（25.91 GB，無損）
   - RAM 32GB：`Inkling-2-Mini-IQ4_NL.gguf`（16.42 GB）
   - 視覺多模態（選配）：`mmproj-Inkling-2-Mini-Q8_0.gguf`（0.32 GB）
3. **啟動參數核心（專家放 CPU、Attention/KV Cache 鎖 GPU、支援 Telegram 64K+ Context）**：
   ```bash
   llama-server \
     -m ~/models/Inkling-2-Mini-Q8_0.gguf \
     --mmproj ~/models/mmproj-Inkling-2-Mini-Q8_0.gguf \
     --lora ~/models/inkling2-pipbot-7phase-lora-f16.gguf \
     --host 0.0.0.0 --port 8080 \
     -ngl 99 -ot ".ffn_.*_exps.=CPU" \
     -c 65536 -b 1024 -ub 512 -t 8 \
     -fa on -ctk q8_0 -ctv q8_0 \
     --jinja --reasoning-format deepseek
   ```
   > 因 24 層中有 20 層使用 `1024` SWA 滑動視窗，搭配 `-fa on -ctk q8_0 -ctv q8_0` 時 64K KV Cache 僅佔 ~1.16GB VRAM，可穩跑於 3060 12GB；`-fa on` 不可省略 `on`（否則會吃掉下一個參數），`--reasoning-format deepseek` 可避免思考標籤外洩至 Telegram / PipBot。
4. **磁碟空間分配提醒**：本機剩餘空間不足 26GB 之磁區僅放置 ~33MB LoRA 與腳本，將 20GB+ 基底 GGUF 放至大容量磁區跨槽載入。
