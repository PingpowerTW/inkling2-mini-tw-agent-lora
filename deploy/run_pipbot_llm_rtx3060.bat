@echo off
chcp 65001 >nul
REM ==============================================================================
REM Inkling 2 Mini (26.4B Looped MoE) × PipBot × 7-Phase 無損精度啟動腳本 (Windows RTX 3060 12GB)
REM 備註：因 D: 槽目前剩餘 17.3GB，建議將 20GB+ 的基底 GGUF 存放於空間充裕的 C:\AI_Models，
REM       而 200MB 的 FP16 LoRA 則直接放在 D:\AI\Model\lora\ 下跨槽載入！
REM ==============================================================================

set LLAMA_SERVER_BIN=llama-server.exe
set BASE_MODEL=C:\AI_Models\Inkling-2-Mini-UD-Q4_K_M.gguf
if not exist "%BASE_MODEL%" set BASE_MODEL=C:\AI_Models\Inkling-2-Mini-Q8_0.gguf
set MMPROJ_MODEL=C:\AI_Models\mmproj-Inkling-2-Mini-Q8_0.gguf
set LORA_ADAPTER=D:\AI\Model\lora\inkling2-tw-7phase-v3-lora-f16.gguf
set PORT=8080
set CTX_SIZE=65536
set CPU_THREADS=6
set BATCH_THREADS=12

echo ==================================================================
echo [Inkling 2 Mini] 啟動 RTX 3060 12GB + CPU 無損精度伺服器 (Port %PORT%)
echo   基底模型 : %BASE_MODEL%
echo   FP16 LoRA: %LORA_ADAPTER%
echo ==================================================================

set EXTRA_ARGS=
if exist "%MMPROJ_MODEL%" (
    echo [OK] 啟用多模態視覺投影層: %MMPROJ_MODEL%
    set EXTRA_ARGS=%EXTRA_ARGS% --mmproj "%MMPROJ_MODEL%"
)
if exist "%LORA_ADAPTER%" (
    echo [OK] 掛載 FP16 無損 LoRA: %LORA_ADAPTER%
    set EXTRA_ARGS=%EXTRA_ARGS% --lora "%LORA_ADAPTER%"
)

REM 檔位 E 實測最佳化：全 12 層循環核心 (blk.6~17) 留 GPU，僅外圍層 (0~5, 18~23) 卸載至 CPU
REM 若改用較大之 Q8_0 基底，請將 -ot 換成 ".ffn_.*_exps.=CPU"
"%LLAMA_SERVER_BIN%" ^
    -m "%BASE_MODEL%" ^
    %EXTRA_ARGS% ^
    --host 0.0.0.0 ^
    --port %PORT% ^
    -ngl 99 ^
    --fit off ^
    -ot "blk\.([0-5]|1[89]|2[0-3])\.ffn_.*_exps\.=CPU" ^
    -c %CTX_SIZE% ^
    -b 1024 -ub 512 ^
    -np 1 ^
    -t %CPU_THREADS% -tb %BATCH_THREADS% ^
    -fa on ^
    -ctk q8_0 -ctv q8_0 ^
    --jinja ^
    --reasoning-format deepseek ^
    --alias "Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf"
