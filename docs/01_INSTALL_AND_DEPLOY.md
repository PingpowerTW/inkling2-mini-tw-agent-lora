# 01. 安裝與 RTX 3060 (12GB) 無損部署指南

本文件說明如何在您的 Linux / Windows 主機上更新 `llama.cpp`、下載 `Inkling-2-Mini` 官方基底模型，並外掛本次微調產出的 **FP16 無損 LoRA**，直接以 `Port 8080` 無縫接管 `PipBot-main` 的智慧客服與開發輔助服務。

---

## 一、 伺服器硬體與版本需求

| 項目 | 規格建議 | 說明 |
| :--- | :--- | :--- |
| **GPU** | NVIDIA RTX 3060 12GB (或以上) | 負責常駐循環 3 次的 Looped Attention 層與 KV Cache（約佔 8~10 GB VRAM） |
| **系統記憶體 (RAM)** | • **48 GB ~ 64 GB**（跑無損 `Q8_0`）<br>• **32 GB**（跑平衡 `IQ4_NL`） | 透過 `-ot ".ffn_.*_exps.=CPU"` 將 128 個稀疏 MoE Experts 卸載至系統 RAM，完全不壓縮 LoRA 精度 |
| **`llama.cpp` 版本** | **2026/11/20 以後之最新 `master`** | 必須包含 `inkling2_loop` 架構與 `conversion/inkling2.py` 支援 |

---

## 二、 更新與編譯 `llama.cpp`（Linux CUDA 主機）

> ⚠️ `Inkling-2-Mini` 於 2026/11/20 釋出。若您主機上的 `llama-server` 為舊版編譯，啟動時會因不認識 `inkling2_loop` 架構而失敗。

依照您的 `PipBot-main/scripts/setup_rag_services.sh` 目錄慣例，在伺服器執行：

```bash
cd ~/llama.cpp   # 若位於 ~/文件/llama.cpp 請切換至該目錄
git pull origin master
cmake -B build -DGGML_CUDA=ON
cmake --build build -j$(nproc)

# 驗證版本可正常執行
~/llama.cpp/build/bin/llama-server --version
```

---

## 三、 下載官方基底 GGUF 模型

官方 `llama.cpp` GGUF 倉庫位置：https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF

請在主機 `~/models`（Windows 建議放空間充足之 `C:\AI_Models`）下載對應版本：

```bash
mkdir -p ~/models && cd ~/models

# 【推薦 A：完全無損 Q8_0 (25.91 GB) — 主機 RAM >= 48 GB 選此項】
curl -L -o Inkling-2-Mini-Q8_0.gguf \
  "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-Q8_0.gguf"

# 【推薦 B：輕量高速 IQ4_NL (16.42 GB) — 主機 RAM 32 GB 或磁碟空間有限選此項】
# curl -L -o Inkling-2-Mini-IQ4_NL.gguf \
#   "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-IQ4_NL.gguf"

# 【視覺模組（選配，0.32 GB）：啟用 PipBot 顧客上傳匯款截圖 / 菜單 OCR】
curl -L -o mmproj-Inkling-2-Mini-Q8_0.gguf \
  "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/mmproj-Inkling-2-Mini-Q8_0.gguf"
```

---

## 四、 放置微調 LoRA 檔案並啟動服務

將本專案產出的最新 **V3 精準專項 LoRA `inkling2-tw-7phase-v3-lora-f16.gguf`（33.4 MB，FP16 無損精度，含 Agent 多輪工具／Code Mode／Verification Gate 與 Hold-out 零違規過關）** 上傳至主機 `~/models/`（或本機 `D:\AI\Model\lora\`）。
若搭配 Telegram / OpenClaw（`Alice / 永全 PIP`），建議一併採用精簡版 [`deploy/SOUL.inkling2.md`](../deploy/SOUL.inkling2.md) 作為系統提示，避免舊版 DeepSeek `<think>` 規則或客服禮貌設定干擾口吻。

### 方式 1：使用本專案啟動腳本
- Linux：`bash deploy/run_pipbot_llm_rtx3060.sh`
- Windows：`deploy\run_pipbot_llm_rtx3060.bat`（已優先支援 `C:\AI_Models\Inkling-2-Mini-UD-Q4_K_M.gguf` 與 `Q8_0`）

### 方式 2：手動執行核心指令（已針對 Telegram 64K+ 長上下文 & 7-Phase 開發雙用最佳化）
```bash
~/llama.cpp/build/bin/llama-server \
  -m ~/models/Inkling-2-Mini-Q8_0.gguf \
  --mmproj ~/models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --lora ~/models/inkling2-tw-7phase-v3-lora-f16.gguf \
  --host 0.0.0.0 --port 8080 \
  -ngl 99 \
  -ot ".ffn_.*_exps.=CPU" \
  -c 65536 -b 1024 -ub 512 -t 8 \
  -fa on -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning-format deepseek \
  --alias "Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf"
```

### 參數關鍵說明
- `--lora ...`: 直接於推理期動態套用 FP16 LoRA，避免把基底反量化再重新壓縮造成的二次精度失真（同時完全相容 `Q8_0`、`IQ4_NL` 與 `UD-Q4_K_M`）。
- `-ot ".ffn_.*_exps.=CPU"`: 將 MoE 稀疏專家層留在系統 RAM，Attention 與 Looped Layers 全數進 RTX 3060 GPU。若採用較小的 `UD-Q4_K_M` 且 12GB VRAM 仍有剩餘空間，可改用分層 regex 只卸載部分外圍層，優先把循環 3 次的核心層 `blk.6`～`blk.17` 留回 GPU 以提升 `tok/s`。
- `-c 65536 -fa on -ctk q8_0 -ctv q8_0`: 支援 **64K+ 上下文**（供 Telegram Bot / OpenClaw 載入長系統提示與檔案）。因 `Inkling-2-Mini` 24 層中有 20 層採用 `1024` 滑動視窗注意力 (SWA)，僅 4 層全注意力層隨長度成長，搭配 KV Cache Q8 量化後，**64K Context 僅多佔約 1.16 GB VRAM**，整卡總佔用仍可控制在 `~8.5 ~ 9.5 GB / 12 GB`。
- `--reasoning-format deepseek`: 將模型內部思考拆分至 `message.reasoning_content`，確保回傳給 Telegram Bot 與 PipBot 的 `message.content` 乾淨俐落不夾雜草稿。
- `--alias "Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf"` + `--port 8080`: 完全對齊 `PipBot-main` 預設的 `LlmService.php` 設定，**免改任何一行 PHP 代碼**即可無縫切換。

---

## 五、 Linux Systemd 常駐背景服務範例（對齊 PipBot 風格）

建立 `~/.config/systemd/user/inkling2-llm.service`：

```ini
[Unit]
Description=Inkling 2 Mini (PipBot & 7-Phase TW LoRA) via llama-server (Port 8080)
After=network.target

[Service]
Type=simple
WorkingDirectory=%h/llama.cpp
ExecStart=%h/llama.cpp/build/bin/llama-server \
  -m %h/models/Inkling-2-Mini-Q8_0.gguf \
  --mmproj %h/models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --lora %h/models/inkling2-pipbot-7phase-lora-f16.gguf \
  --host 0.0.0.0 --port 8080 \
  -ngl 99 -ot ".ffn_.*_exps.=CPU" \
  -c 65536 -b 1024 -ub 512 -t 8 -fa on -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning-format deepseek \
  --alias "Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf"
Restart=always
RestartSec=5

[Install]
WantedBy=default.target
```

啟用服務與即時檢視日誌：
```bash
systemctl --user daemon-reload
systemctl --user enable --now inkling2-llm.service
journalctl --user -u inkling2-llm.service -f
```
