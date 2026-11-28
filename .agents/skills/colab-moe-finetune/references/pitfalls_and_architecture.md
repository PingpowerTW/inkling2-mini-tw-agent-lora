# Pitfalls, Architecture Truths & Verified Benchmarks

## 1. Verified Inkling-2-Mini (`inkling2_loop`) Ground Truths
- **Architecture**: `Inkling2LoopForConditionalGeneration` (26.4B total, 3.4B~5.4B active, 24 physical layers with middle layers 6–17 looping 3 passes = 48 logical visits).
- **Checkpoint Quantization**: Native HF checkpoint stores layers 0–19 experts in NVFP4 and layers 20–23 in MXFP8 (`hf_quant_config.json`), which `transformers` `core_model_loading.py` (`Inkling2LoopDequantizeExperts`) dequantizes to BF16 (~53 GB) on load.
- **Native Chat Template**: Uses `<|message_system|>`, `<|message_user|>`, `<|message_model|>`, `<|message_tool|>`, `<|content_text|>`, `<|content_thinking|>`, `<|content_invoke_tool_json|>`, `<|end_message|>`, `<|content_model_end_sampling|>`, plus Jinja `{% generation %}...{% endgeneration %}` assistant loss-mask blocks.

## 2. Exact Failure Modes Solved
1. **Colab CLI `503 Service Unavailable` on GPU assign**: `0.7.4` failed on all GPUs (`A100`, `G4`, `L4`, `T4`) while `0.8.0` immediately succeeded.
2. **83 GiB CPU RAM OOM at ~30% weight loading**: Caused by `ThreadPoolExecutor` async preloading + dequantizing 24 BF16 expert layers simultaneously. Fixed by `HF_DEACTIVATE_ASYNC_LOAD=1` + streaming per-layer GPU compression inside `cml.set_param_for_module`.
3. **Finalization `AttributeError` / `MISSING` keys after custom expert replacement**: Fixed by `loading_info.missing_keys.discard(target_name)`, keeping a 0-byte `Parameter` placeholder, and setting `mod._is_hf_initialized = True`.
4. **22 GB L4 VRAM OOM (`818~984 MiB` on `logits.float()`)**: Fixed by `ChunkedLossTrainer` (computing `lm_head` + `logit_softcap` only on `labels != -100` tokens in 128-token slices), `MAX_SEQ_LENGTH=1280`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
5. **`convert_lora_to_gguf.py` `ValueError` (`missing hf_quant_config.json scheme None`)**: Fixed by setting `conversion.inkling2.Inkling2Model.dequant_model = lambda self: None` before `runpy.run_path` and remapping `self_attn.{q,k,v,o}_proj.linear` / `o_proj.gate_proj` -> `attn.{wq_du,wk_dv,wv_dv,wo_ud,gate_attn}`.

## 3. L4 (22.03 GiB) Training Benchmark (120 samples, r=32, grad_accum=8)
- **Stage 1 (Steps 1–15, lr=1.5e-4 cosine)**: `2969.5s` (~198 s/step), Peak VRAM `21.64 GB`, Avg Loss `1.1974`.
- **Stage 2 (Steps 16–30, lr=6e-5 cosine from `checkpoint-15`)**: `2838.1s` (~189 s/step), Peak VRAM `21.64 GB`, Avg Loss `0.9294`.
- **Exported F16 GGUF LoRA**: `33.4 MB` (`240` F16 tensors, `general.architecture = inkling2_loop`).
