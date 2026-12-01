@echo off
chcp 65001 >nul
REM ==============================================================================
REM Inkling 2 Mini (26.4B Looped MoE) × ASP.NET Core / C# 台灣專項無損啟動腳本 (Windows RTX 3060 12GB)
REM 採用 R26 實測最佳化檔位 E：全 12 層循環核心 (blk.6~17) 留 GPU + 64K Context + Prompt Cache
REM ==============================================================================

set LLAMA_SERVER_BIN=llama-server.exe
set BASE_MODEL=C:\AI_Models\Inkling-2-Mini-UD-Q4_K_M.gguf
if not exist "%BASE_MODEL%" set BASE_MODEL=C:\AI_Models\Inkling-2-Mini-Q8_0.gguf
set MMPROJ_MODEL=C:\AI_Models\mmproj-Inkling-2-Mini-BF16.gguf
if not exist "%MMPROJ_MODEL%" set MMPROJ_MODEL=C:\AI_Models\mmproj-Inkling-2-Mini-Q8_0.gguf
set LORA_ADAPTER=D:\AI\Model\lora\inkling2-tw-aspnet-lora-f16.gguf
set PORT=8080
set CTX_SIZE=65536
set CPU_THREADS=6
set BATCH_THREADS=12

echo ==================================================================
echo [Inkling 2 Mini] 啟動 ASP.NET Core / C# 台灣專項伺服器 (Port %PORT%)
echo   基底模型 : %BASE_MODEL%
echo   FP16 LoRA: %LORA_ADAPTER%
echo ==================================================================

set EXTRA_ARGS=
if exist "%MMPROJ_MODEL%" (
    echo [OK] 啟用多模態視覺投影層: %MMPROJ_MODEL%
    set EXTRA_ARGS=%EXTRA_ARGS% --mmproj "%MMPROJ_MODEL%"
)
if exist "%LORA_ADAPTER%" (
    echo [OK] 掛載 FP16 無損 ASP.NET C# LoRA: %LORA_ADAPTER%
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
    --alias "Inkling-2-Mini-ASPNET-TW"
