# 03. 注意事項與實戰避坑指南

本文件彙整本次開發與微調 `Inkling-2-Mini` 過程中實際踩過並驗證解決的所有技術坑點，供後續維護與擴充時避免重複消耗算力點數。

---

## 一、 Colab CLI 與雲端算力注意事項

1. **`google-colab-cli` 必須升級至 `0.8.0+`**：
   - 舊版 `0.7.4` 在 GPU 分配請求上會持續回傳 `503 Service Unavailable`，升級至 `0.8.0`（`uv tool install google-colab-cli@latest --force`）即可恢復正常申請。
   - `0.8.0` 將登入憑證從明文 `token.json` 改存系統 `keyring`（`google-colab-cli / oauth_token`）。
2. **禁止無監控背景放生 (`nohup`)**：
   - Google AI Pro 方案在無瀏覽器互動前景下，若缺乏活躍 WebSocket 輸出，約 **15～20 分鐘**會回收 VM 並清空 `/content`。
   - **正確作法**：務必使用前景同步 `colab exec --timeout 4200` 串流輸出，並以 **15~20 Steps 為一個階段**即時將 Checkpoint 打包下載回本機。
3. **結束務必執行 `colab stop -s <session>` 並檢查 `colab usage`**：
   - 確認 `Active assignments: 0` 與 `Usage rate: 0.00/hr`，避免閒置持續扣點。

---

## 二、 `Inkling-2-Mini` 模型架構四大陷阱

1. **絕對不要使用 ChatML (`<|im_start|>`)**：
   - `Inkling-2-Mini` 原生模板為 `<|message_system|>`、`<|message_user|>`、`<|message_model|>`、`<|content_text|>`、`<|content_thinking|>`、`<|content_invoke_tool_json|>`、`<|end_message|>`。
   - 務必透過 `processor.apply_chat_template(..., tools=..., reasoning_effort="low")` 渲染。
2. **不可使用 `target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]`**：
   - `Inkling2Loop` 將注意力層包裝為 `Inkling2LoopQueryProjection` 等子模組，真正線性層為 `q_proj.linear`、`k_proj.linear`、`v_proj.linear`、`o_proj.linear`、`o_proj.gate_proj`。
   - 同時必須排除 `vision_tower` / `visual`（視覺塔使用 `q_proj` 與 `out_proj`），否則會汙染視覺層並導致 GGUF 轉換失敗。
3. **83 GiB CPU RAM OOM 陷阱**：
   - 直接呼叫 `from_pretrained(..., device_map="cpu")` 時，若未設定 `HF_DEACTIVATE_ASYNC_LOAD=1`，`transformers` 多執行緒會同時把 24 層 MoE Experts 解包成 BF16（~53GB + 20GB 檔案快取）直接撐爆 83GB RAM。
   - 解法：使用 [`train_inkling2_colab.py`](../colab/train_inkling2_colab.py) 內的 `load_inkling2_with_streaming_experts()` 逐層於 GPU 壓縮。
4. **22 GB L4 顯存臨界點**：
   - `MAX_SEQ_LENGTH=2048` 加上整段 logits 轉 FP32 會突破 22 GB 造成 `818~984 MiB` OOM；必須搭配 **`ChunkedLossTrainer`** 與 `MAX_SEQ_LENGTH=1280`（峰值鎖定在 `21.64 GB`）。

---

## 三、 `llama.cpp` GGUF LoRA 轉換注意事項

1. **PEFT 鍵名映射**：
   - `transformers` 訓練存出的鍵名為 `model.language_model.layers.{i}.self_attn.{q,k,v,o}_proj.linear`，但 `llama.cpp/gguf-py/gguf/tensor_mapping.py` 期待的是 `model.layers.{i}.attn.{wq_du,wk_dv,wv_dv,wo_ud,gate_attn}`。
   - `export_gguf_compatible_lora()` 已內建正規表示式自動轉譯。
2. **`convert_lora_to_gguf.py` 的 `dequant_model` Bug 繞過**：
   - 使用 `--base-model-id thinkingmachines/Inkling-2-Mini` 遠端轉換 LoRA 時，`Inkling2Model` 預設會呼叫 `dequant_model()` 尋找 `hf_quant_config.json` 而報錯。
   - 在呼叫轉換前設定 `conversion.inkling2.Inkling2Model.dequant_model = lambda self: None` 即可安全產出 `inkling2_loop` 專屬之 `F16` LoRA GGUF（共 240 個張量）。

---

## 四、 本機空間、口氣防呆與線上運用注意

1. **本機 `D:` 槽剩餘空間有限（約 17.3 GB）**：
   - 25.91 GB 的 `Inkling-2-Mini-Q8_0.gguf` 基底檔無法放進 `D:` 槽，請放至獨立伺服器或空間較大的 `C:\AI_Models\`；`D:\AI\Model\lora\inkling2-tw-7phase-lora-f16.gguf` 僅 33.4 MB，可直接跨槽掛載。
2. **避免 `😊✨ 我很樂意協助` 客服僵硬腔與 `SOUL.md` 衝突**：
   - 實測發現：在微調集中混入客服/說教語料，加上 `SOUL.md` 寫了「體貼與溫柔並存」與過時的 DeepSeek-R1 `<think>` 區塊，會使 `Inkling-2-Mini` 在短訊測試時退化成客服罐頭語氣。
   - **解法**：改用純淨 **V3 LoRA (`inkling2-tw-7phase-v3-lora-f16.gguf`)**，並於 Telegram / OpenClaw 換上精簡版 [`deploy/SOUL.inkling2.md`](../deploy/SOUL.inkling2.md)（禁用 `**` 加粗改用 `【 】`，移除 `<think>` 規則）。
3. **Colab 環境 `torchao` 與 `peft` 衝突避坑**：
   - 若新開的 Colab VM 預裝 `torchao 0.10.0` 但 `peft >= 0.21` 要求 `torchao > 0.16`，會在 `get_peft_model` 直接噴 `ImportError`。啟動訓練前先 `pip uninstall -y torchao` 並重啟 Kernel 即可解掉。
4. **詞彙替換誤傷避坑 (`tw_anti_ai_rules.json`)**：
   - 不可將「配置」全局替換為「設定」，否則會誤傷「配置記憶體 (allocate memory)」；不可將「水平」全局替換為「水準」，否則會誤傷「水平置中」。目前 V2 已改為片語級安全替換。
5. **Telegram Bot / OpenClaw 64K+ 長上下文設定**：
   - `Inkling-2-Mini` 原生支援 1M Context 且 24 層中有 20 層採 `1024` 滑動視窗注意力 (SWA)，僅 4 層全注意力層隨長度線性增長；因此在 RTX 3060 12GB 搭配 `-c 65536 -fa on -ctk q8_0 -ctv q8_0 -b 1024 -ub 512`，64K KV Cache 僅佔約 **1.16 GB VRAM**，依然可穩穩裝進 12GB 顯卡內。
   - 務必加上 `--reasoning-format deepseek`（把思考草稿分離至 `reasoning_content`）與 `reasoning_effort: "low"` / `"minimal"`，避免 `<|content_thinking|>` 塞進 `message.content` 觸及 Telegram 單則訊息 4096 字上限或拖慢首字延遲。
