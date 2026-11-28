#!/usr/bin/env bash
# ==============================================================================
# Inkling 2 Mini (26.4B Looped MoE) × PipBot × 7-Phase 無損精度啟動腳本 (Linux / WSL)
# 專為 RTX 3060 12GB VRAM + 多核 CPU 伺服器打造
#
# 核心無損技術：
# 1. 使用 Unsloth 官方動態高精度基底 (UD-Q6_K_XL 或 UD-Q8_K_XL / UD-Q4_K_XL)
# 2. 透過 --lora 外掛 Colab 訓練出的 FP16 滿血 LoRA (inkling2-pipbot-7phase-lora-f16.gguf)，零二次量化失真！
# 3. 透過 -ot ".ffn_.*_exps.=CPU" 將稀疏 MoE 專家層留在系統 RAM，將高頻循環 3 次的 Looped Attention 層與 KV Cache 100% 鎖定在 RTX 3060 12GB VRAM 內！
# 4. 直接綁定 Port 8080，無縫接管 PipBot LlmService.php (http://172.18.0.1:8080/v1)
# ==============================================================================

set -euo pipefail

# 路徑設定（若 D 槽空間有限，可將 20GB+ 的 BASE_MODEL 指到 C 槽或其他大容量磁碟）
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-$HOME/llama.cpp/build/bin/llama-server}"
BASE_MODEL="${BASE_MODEL:-$HOME/models/Inkling-2-Mini-Q8_0.gguf}"
MMPROJ_MODEL="${MMPROJ_MODEL:-$HOME/models/mmproj-Inkling-2-Mini-Q8_0.gguf}"
LORA_ADAPTER="${LORA_ADAPTER:-./lora/inkling2-tw-7phase-v3-lora-f16.gguf}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-65536}"
CPU_THREADS="${CPU_THREADS:-6}"
BATCH_THREADS="${BATCH_THREADS:-12}"

echo "=================================================================="
echo "🚀 啟動 Inkling 2 Mini (台灣專項 V3 LoRA)"
echo "   基底模型 : ${BASE_MODEL}"
echo "   FP16 LoRA: ${LORA_ADAPTER}"
echo "   監聽端點 : http://${HOST}:${PORT}/v1"
echo "=================================================================="

EXTRA_ARGS=()
if [[ -f "${MMPROJ_MODEL}" ]]; then
    echo "✅ 偵測到視覺投影層 ${MMPROJ_MODEL}，啟用多模態辨識"
    EXTRA_ARGS+=(--mmproj "${MMPROJ_MODEL}")
fi

if [[ -f "${LORA_ADAPTER}" ]]; then
    echo "✅ 掛載 FP16 無損 LoRA Adapter: ${LORA_ADAPTER}"
    EXTRA_ARGS+=(--lora "${LORA_ADAPTER}")
else
    echo "⚠️ 尚未找到 ${LORA_ADAPTER}，將以原生基底模型啟動"
fi

# 檔位 E（推薦給 UD-Q4_K_M / IQ4_NL 等 16GB 級量化）：全 12 層循環核心 (blk.6~17) 留 GPU，僅外圍層卸載至 CPU
# 若使用 Q8_0 (25.9GB) 基底，請將下方 -ot 改為 ".ffn_.*_exps.=CPU"
OT_PATTERN="${OT_PATTERN:-blk\\.([0-5]|1[89]|2[0-3])\\.ffn_.*_exps\\.=CPU}"

exec "${LLAMA_SERVER_BIN}" \
    -m "${BASE_MODEL}" \
    "${EXTRA_ARGS[@]}" \
    --host "${HOST}" \
    --port "${PORT}" \
    -ngl 99 \
    --fit off \
    -ot "${OT_PATTERN}" \
    -c "${CTX_SIZE}" \
    -b 1024 -ub 512 \
    -np 1 \
    -t "${CPU_THREADS}" -tb "${BATCH_THREADS}" \
    -fa on \
    -ctk q8_0 -ctv q8_0 \
    --jinja \
    --reasoning-format deepseek \
    --alias "Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf"
