#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inkling 2 Mini (26.4B Looped MoE) Google Colab A100/H100 專項微調與 FP16 LoRA GGUF 匯出腳本
專為 `thinkingmachines/Inkling-2-Mini` 之真實架構 (`Inkling2LoopForConditionalGeneration`) 設計：
1. 針對 A100 40GB / 80GB 自動最佳化：
   - VRAM >= 72GB (A100 80GB / H100)：全模型原生 BF16 載入 GPU。
   - VRAM < 72GB (如 Colab A100 40GB)：在 83GB 系統 RAM 載入 BF16 後，將凍結之 24.4B 稀疏 MoE Experts
     就地轉為 Per-Row 對稱 INT8 (~24.5GB)，讓全部 26.4B 參數 100% 常駐於 A100 40GB VRAM（零 CPU Offload 瓶頸）！
2. 使用 Inkling-2 原生 `AutoProcessor` + `chat_template.jinja`（含 `{% generation %}` Mask 與原生 `tools` 宣告）
3. 精準鎖定語言骨幹層之 `self_attn` (`q_proj.linear`, `k_proj.linear`, `v_proj.linear`, `o_proj.linear`, `o_proj.gate_proj`) 掛載 LoRA
4. 自動執行「台語 Query Expansion / PipBot [FLEX_CARD] / 7-Phase Ponytail」三合一驗收測試
5. 將 LoRA 權重鍵名對齊 llama.cpp `tensor_mapping.py` (`wq_du`, `wk_dv`, `wv_dv`, `wo_ud`, `gate_attn`) 並轉出 FP16 無損 GGUF
"""

import gc
import json
import os
import re
import runpy
import subprocess
import sys
import types
from pathlib import Path

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import (
    AutoModelForMultimodalLM,
    AutoProcessor,
    Trainer,
    TrainingArguments,
)
import transformers.core_model_loading as cml
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
WORK_DIR = Path(os.environ.get("WORK_DIR", "/content/inkling2_work"))
DRIVE_DIR = Path(os.environ.get("DRIVE_DIR", "/content/drive/MyDrive/Inkling2_PipBot_7Phase_Finetune"))
DATASET_PATH = Path(os.environ.get("DATASET_PATH", "/content/train_inkling2_final.jsonl"))
MAX_SEQ_LENGTH = int(os.environ.get("MAX_SEQ_LENGTH", "2048"))


def inspect_gpu() -> float:
    if not torch.cuda.is_available():
        raise RuntimeError("未偵測到 CUDA GPU！請確認 Colab 已分配 GPU。")
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    print(f"🖥️ GPU: {props.name} | VRAM: {vram_gb:.1f} GB | BF16: {torch.cuda.is_bf16_supported()}", flush=True)
    return vram_gb


def _quantize_3d_int4(param: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """對 (num_experts, rows, cols) 的 BF16 權重進行 Per-Group-64 對稱 INT4 打包壓縮 (uint8 雙半字節)"""
    e, rows, cols = param.shape
    assert cols % group_size == 0 and cols % 2 == 0
    packed = torch.empty((e, rows, cols // 2), dtype=torch.uint8, device=param.device)
    scales = torch.empty((e, rows, cols // group_size, 1), dtype=torch.bfloat16, device=param.device)
    with torch.no_grad():
        for start in range(0, e, 32):
            end = min(start + 32, e)
            blk = param[start:end].view(end - start, rows, cols // group_size, group_size)
            max_abs = blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
            sc = (max_abs / 7.0).to(torch.bfloat16)
            q = (torch.round(blk / sc).clamp(-7, 7).to(torch.int8) + 8).to(torch.uint8)
            q2 = q.view(end - start, rows, cols // 2, 2)
            packed[start:end] = q2[..., 0] | (q2[..., 1] << 4)
            scales[start:end] = sc
    return packed, scales


def _unpack_int4(packed: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype, group_size: int = 64) -> torch.Tensor:
    rows = packed.shape[0]
    lo = (packed & 0x0F).to(torch.int8) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    w = torch.stack((lo, hi), dim=-1).view(rows, -1, group_size).to(dtype)
    return (w * scale).view(rows, -1)


def _experts_int4_forward(
    self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
) -> torch.Tensor:
    final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    dtype = hidden_states.dtype
    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        if expert_idx == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]

        w_gu = _unpack_int4(self.gate_up_proj_q[expert_idx], self.gate_up_proj_s[expert_idx], dtype)
        w_dn = _unpack_int4(self.down_proj_q[expert_idx], self.down_proj_s[expert_idx], dtype)

        current_hidden_states = self._apply_gate(F.linear(current_state, w_gu))
        current_hidden_states = F.linear(current_hidden_states, w_dn)
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

    return final_hidden_states.to(dtype)


def _quantize_3d_int8(param: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """對 (num_experts, rows, cols) 的 BF16 權重進行 Per-Row 對稱 INT8 量化"""
    with torch.no_grad():
        max_abs = param.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = (max_abs / 127.0).to(torch.bfloat16)
        q = torch.round(param / scale).clamp(-127, 127).to(torch.int8)
    return q, scale


def _experts_int8_forward(
    self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
) -> torch.Tensor:
    final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    dtype = hidden_states.dtype
    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        if expert_idx == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]

        w_gu = self.gate_up_proj_q[expert_idx].to(dtype) * self.gate_up_proj_s[expert_idx]
        w_dn = self.down_proj_q[expert_idx].to(dtype) * self.down_proj_s[expert_idx]

        current_hidden_states = self._apply_gate(F.linear(current_state, w_gu))
        current_hidden_states = F.linear(current_hidden_states, w_dn)
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

    return final_hidden_states.to(dtype)


def load_inkling2_with_streaming_experts(model_id: str, bits: int = 8):
    """
    串流式載入 Inkling-2-Mini：
    在 transformers core_model_loading 逐層賦值當下，即時將每層凍結的 MoE Experts
    於 GPU 壓縮為 INT4 (~13GB, 適用 L4 22.5GB) 或 INT8 (~24.5GB, 適用 A100 40GB)，
    徹底消除 CPU RAM OOM，同時讓 26.4B 模型 100% 常駐於 GPU VRAM。
    """
    orig_set_param = cml.set_param_for_module
    orig_workers = getattr(cml, "GLOBAL_WORKERS", 4)
    cml.GLOBAL_WORKERS = 1
    compressed_tensors = 0
    quant_fn = _quantize_3d_int4 if bits == 4 else _quantize_3d_int8
    fwd_fn = _experts_int4_forward if bits == 4 else _experts_int8_forward

    def streaming_set_param(model, target_name, param, loading_info, hf_quantizer=None):
        nonlocal compressed_tensors
        if target_name.endswith(("mlp.experts.gate_up_proj", "mlp.experts.down_proj")):
            mod_path, attr_name = target_name.rsplit(".", 1)
            mod = model.get_submodule(mod_path)
            with torch.no_grad():
                p_gpu = param.to("cuda:0", dtype=torch.bfloat16, non_blocking=True)
                q, s = quant_fn(p_gpu)
                del p_gpu
            if attr_name in mod._parameters:
                del mod._parameters[attr_name]
            mod.register_parameter(attr_name, torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16, device="cuda:0"), requires_grad=False))
            mod.register_buffer(f"{attr_name}_q", q)
            mod.register_buffer(f"{attr_name}_s", s)
            mod._is_hf_initialized = True
            mod.forward = types.MethodType(fwd_fn, mod)
            loading_info.missing_keys.discard(target_name)
            compressed_tensors += 1
            if compressed_tensors % 4 == 0:
                torch.cuda.empty_cache()
                gc.collect()
            return

        if "visual" in target_name or "vision_tower" in target_name:
            # 純視覺模組留於 CPU 省下 ~0.8GB VRAM
            orig_set_param(model, target_name, param.to("cpu"), loading_info, hf_quantizer)
            return

        orig_set_param(model, target_name, param.to("cuda:0"), loading_info, hf_quantizer)

    cml.set_param_for_module = streaming_set_param
    try:
        model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map=None,
            low_cpu_mem_usage=True,
        )
    finally:
        cml.set_param_for_module = orig_set_param
        cml.GLOBAL_WORKERS = orig_workers

    # 確保剩餘小型 buffer (如 rotary inv_freq / e_score_correction_bias) 也在 cuda:0
    for name, mod in model.named_modules():
        if "visual" in name or "vision_tower" in name:
            continue
        for bname, buf in list(mod.named_buffers(recurse=False)):
            if buf.device.type != "cuda":
                mod.register_buffer(bname, buf.to("cuda:0"))
        for pname, p in list(mod.named_parameters(recurse=False)):
            if p.device.type != "cuda":
                mod._parameters[pname] = torch.nn.Parameter(p.to("cuda:0"), requires_grad=p.requires_grad)

    torch.cuda.empty_cache()
    gc.collect()
    print(
        f"🗜️ 串流壓縮完成：{compressed_tensors} 個 Expert 張量轉為 INT{bits}，"
        f"GPU VRAM 佔用：{torch.cuda.memory_allocated() / (1024**3):.2f} GB",
        flush=True,
    )
    return model


def build_tokenized_dataset(processor, path: Path) -> Dataset:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    print(f"📚 讀取原始訓練樣本：{len(rows)} 筆", flush=True)
    tokenized_records = []
    skipped = 0

    for row in rows:
        messages = row["messages"]
        tools = row.get("tools")
        try:
            rendered = processor.apply_chat_template(
                messages,
                tools=tools,
                reasoning_effort="low",
                tokenize=True,
                add_generation_prompt=False,
                return_dict=True,
                return_assistant_tokens_mask=True,
            )
        except Exception as e:
            skipped += 1
            if skipped <= 3:
                print(f"[WARN] Template skip: {e}", flush=True)
            continue

        input_ids = rendered["input_ids"]
        if isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        attn_mask = rendered.get("attention_mask", [1] * len(input_ids))
        if isinstance(attn_mask[0], list):
            attn_mask = attn_mask[0]
        asst_mask = rendered.get("assistant_masks")
        if asst_mask and isinstance(asst_mask[0], list):
            asst_mask = asst_mask[0]

        if len(input_ids) > MAX_SEQ_LENGTH:
            input_ids = input_ids[:MAX_SEQ_LENGTH]
            attn_mask = attn_mask[:MAX_SEQ_LENGTH]
            if asst_mask:
                asst_mask = asst_mask[:MAX_SEQ_LENGTH]

        if asst_mask and any(m == 1 for m in asst_mask):
            labels = [tok if m == 1 else -100 for tok, m in zip(input_ids, asst_mask)]
        else:
            labels = list(input_ids)

        if all(x == -100 for x in labels):
            skipped += 1
            continue

        tokenized_records.append({
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "labels": labels,
        })

    print(f"✅ Tokenize 完成：{len(tokenized_records)} 筆有效樣本（跳過 {skipped} 筆）", flush=True)
    return Dataset.from_list(tokenized_records)


class PadDataCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids, batch_mask, batch_labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


class ChunkedLossTrainer(Trainer):
    """直接對有效 Assistant Tokens 之 hidden_states 分塊投影 lm_head + logit_softcap，徹底省去 1.5GB 完整 logits 記憶體"""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
        outputs = base_model.model(**inputs, use_cache=False)
        hidden_states = outputs[0] if isinstance(outputs, tuple) else outputs.last_hidden_state

        shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
        shift_labels = labels[:, 1:].reshape(-1)
        valid_mask = shift_labels != -100
        valid_hidden = shift_hidden[valid_mask]
        valid_labels = shift_labels[valid_mask]

        total_valid = int(valid_labels.numel())
        if total_valid == 0:
            loss = hidden_states.sum() * 0.0
            return (loss, outputs) if return_outputs else loss

        chunk_size = 128
        total_loss = hidden_states.new_zeros((), dtype=torch.float32)
        for start in range(0, total_valid, chunk_size):
            end = min(start + chunk_size, total_valid)
            h_chunk = valid_hidden[start:end]
            l_chunk = valid_labels[start:end]
            logits_chunk = base_model.lm_head(h_chunk)
            if hasattr(base_model, "logit_softcap"):
                logits_chunk = base_model.logit_softcap(logits_chunk)
            total_loss = total_loss + F.cross_entropy(logits_chunk.float(), l_chunk, reduction="sum")

        loss = total_loss / total_valid
        return (loss, outputs) if return_outputs else loss


def find_language_lora_targets(model) -> list[str]:
    """精準鎖定語言骨幹層之 Attention + Gate Linear 模組（避開 vision / lm_head）"""
    targets = set()
    sample_names = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            if any(skip in name for skip in ("visual", "vision_tower", "lm_head", "embed", "mtp")):
                continue
            if "self_attn." in name and name.endswith(("q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear", "o_proj.gate_proj")):
                parts = name.split(".")
                suffix = ".".join(parts[-2:])
                targets.add(suffix)
                if len(sample_names) < 8:
                    sample_names.append(name)

    print(f"🎯 鎖定 LoRA Target Modules: {sorted(targets)}", flush=True)
    print(f"   範例層路徑: {sample_names[:5]}", flush=True)
    return sorted(targets)


def export_gguf_compatible_lora(peft_dir: Path, gguf_out: Path, llama_cpp_dir: Path) -> None:
    """
    將 transformers Inkling2Loop 的 PEFT LoRA key 映射為 llama.cpp tensor_mapping.py 期待的名稱，
    並透過 convert_lora_to_gguf.py 轉出 FP16 GGUF。
    """
    mapped_dir = peft_dir.parent / f"{peft_dir.name}-gguf-mapped"
    mapped_dir.mkdir(parents=True, exist_ok=True)

    with open(peft_dir / "adapter_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(mapped_dir / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    weights = load_file(str(peft_dir / "adapter_model.safetensors"))
    new_weights = {}
    key_map = [
        (r"model\.language_model\.layers\.", "model.layers."),
        (r"model\.llm\.layers\.", "model.layers."),
        (r"\.self_attn\.q_proj\.linear\.", ".attn.wq_du."),
        (r"\.self_attn\.k_proj\.linear\.", ".attn.wk_dv."),
        (r"\.self_attn\.v_proj\.linear\.", ".attn.wv_dv."),
        (r"\.self_attn\.o_proj\.linear\.", ".attn.wo_ud."),
        (r"\.self_attn\.o_proj\.gate_proj\.", ".attn.gate_attn."),
    ]
    for k, v in weights.items():
        nk = k
        for pat, rep in key_map:
            nk = re.sub(pat, rep, nk)
        new_weights[nk] = v

    save_file(new_weights, str(mapped_dir / "adapter_model.safetensors"))
    print(f"✅ 已將 LoRA keys 映射為 llama.cpp Inkling2 格式 ({len(new_weights)} tensors)", flush=True)

    # 執行 convert_lora_to_gguf.py（跳過 base model 之 experts dequant_model，避免遠端無 hf_quant_config 報錯）
    sys.path.insert(0, str(llama_cpp_dir))
    sys.path.insert(0, str(llama_cpp_dir / "gguf-py"))
    import conversion.inkling2 as ink2
    ink2.Inkling2Model.dequant_model = lambda self: None

    orig_argv = list(sys.argv)
    sys.argv = [
        str(llama_cpp_dir / "convert_lora_to_gguf.py"),
        "--outfile", str(gguf_out),
        "--outtype", "f16",
        "--base-model-id", MODEL_ID,
        str(mapped_dir),
    ]
    print("🚀 執行 GGUF 轉換:", " ".join(sys.argv), flush=True)
    try:
        runpy.run_path(str(llama_cpp_dir / "convert_lora_to_gguf.py"), run_name="__main__")
    finally:
        sys.argv = orig_argv
    print(f"🎉 成功產出 FP16 無損 LoRA GGUF: {gguf_out} ({gguf_out.stat().st_size / (1024**2):.1f} MB)", flush=True)


def run_eval(model, processor) -> None:
    model.eval()
    model.config.use_cache = True
    test_cases = [
        (
            "測試 1：Telegram 日常短訊接球（去 AI 客服套話 & 禁 ** 加粗）",
            [
                {
                    "role": "system",
                    "content": (
                        "你是 Alice（永全 PIP），阿全的台灣資深技術與營運夥伴。\n"
                        "口氣自然穩重、直講重點，禁用「您好！」「我很樂意協助」「😊✨」與 ** 加粗（改用【 】）。"
                    ),
                },
                {"role": "user", "content": "inkling 2 mini"},
            ],
        ),
        (
            "測試 2：7-Phase Planning Ritual（模糊需求先反問與確認邊界）",
            [
                {
                    "role": "system",
                    "content": "你是遵循 7-Phase 與 Hermes 工程鐵律的台灣技術夥伴，複雜或模糊任務必須先確認關鍵假設與驗證條件，禁用 ** 加粗。",
                },
                {"role": "user", "content": "幫我把系統重構一下，以後要接好幾家金流，先寫一套統一抽象層出來。"},
            ],
        ),
        (
            "測試 3：Ponytail × TypeScript 台灣用語極簡測試",
            [
                {
                    "role": "system",
                    "content": "你是遵循 7-Phase Agentic Workflow 與 Ponytail 精簡代碼七階梯的台灣資深架構師。嚴禁大陸用語與 AI 寒暄，說明限 3 行內。",
                },
                {"role": "user", "content": "用 TypeScript 寫一個帶 TTL 過期清理的記憶體內快取泛型類別 MemoryCache<T>，零 any。"},
            ],
        ),
    ]

    eval_path = Path(os.environ.get("EVAL_DATASET_PATH", "").strip())
    if os.environ.get("EVAL_DATASET_PATH", "").strip() and eval_path.exists():
        rows = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"\n🧪 載入獨立 Hold-out 盲測集：{eval_path} ({len(rows)} 題)", flush=True)
        bold_hits, empty_bracket_hits, slop_hits = 0, 0, 0
        slop_words = ("樂意", "協助", "您好", "😊", "✨", "希望對您", "當然可以", "非常好的問題")
        for idx, row in enumerate(rows, 1):
            print("\n" + "=" * 70, flush=True)
            print(f"[Hold-out {idx}/{len(rows)}] {row.get('category', 'eval')}", flush=True)
            inputs = processor.apply_chat_template(
                row["messages"],
                tools=row.get("tools"),
                reasoning_effort="low",
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda:0")
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=320, temperature=0.2, do_sample=True)
            resp = processor.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=False)
            gen_only = resp
            print(gen_only, flush=True)
            stripped = re.sub(r"```[\s\S]*?```", "", gen_only)
            stripped = re.sub(r"`[^`]+`", "", stripped)
            if re.search(r"\*\*[^*\n]+\*\*", stripped):
                bold_hits += 1
            if re.search(r"【\s*】", gen_only):
                empty_bracket_hits += 1
            if any(w in gen_only for w in slop_words):
                slop_hits += 1
        print(
            f"\n📊 Hold-out 盲測稽核 ({len(rows)} 題)：** 違規={bold_hits} | 空 【 】={empty_bracket_hits} | AI 客套詞={slop_hits}",
            flush=True,
        )
        return

    for title, msgs in test_cases:
        print("\n" + "=" * 70, flush=True)
        print(title, flush=True)
        inputs = processor.apply_chat_template(
            msgs,
            reasoning_effort="low",
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda:0")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=450, temperature=0.2, do_sample=True)
        resp = processor.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        print(resp, flush=True)


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    vram_gb = inspect_gpu()

    global MAX_SEQ_LENGTH
    if vram_gb < 36.0 and "MAX_SEQ_LENGTH" not in os.environ:
        MAX_SEQ_LENGTH = 1280
    print(f"📏 使用 MAX_SEQ_LENGTH = {MAX_SEQ_LENGTH}", flush=True)

    print(f"📥 下載並載入 Processor: {MODEL_ID}", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dataset = build_tokenized_dataset(processor, DATASET_PATH)

    print(f"📥 載入模型權重: {MODEL_ID}...", flush=True)
    if vram_gb >= 72.0:
        model = AutoModelForMultimodalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="cuda:0",
        )
    elif vram_gb >= 36.0:
        model = load_inkling2_with_streaming_experts(MODEL_ID, bits=8)
    else:
        model = load_inkling2_with_streaming_experts(MODEL_ID, bits=4)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    init_adapter_dir = os.environ.get("INIT_ADAPTER_DIR", "").strip()
    if init_adapter_dir and Path(init_adapter_dir).exists():
        print(f"🔄 載入既有 LoRA Adapter 進行下一階段微調: {init_adapter_dir}", flush=True)
        model = PeftModel.from_pretrained(model, init_adapter_dir, is_trainable=True)
    else:
        target_modules = find_language_lora_targets(model)
        lora_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            target_modules=target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    max_steps = int(os.environ.get("MAX_STEPS", "0"))
    learning_rate = float(os.environ.get("LEARNING_RATE", "1.8e-4"))
    num_epochs = float(os.environ.get("NUM_EPOCHS", "2"))
    skip_export = os.environ.get("SKIP_EXPORT", "0") == "1"
    output_name = os.environ.get("OUTPUT_NAME", "inkling2-tw-7phase-lora").strip()
    out_ckpt_dir = WORK_DIR / "checkpoints_stage2" if init_adapter_dir else (WORK_DIR / "checkpoints")
    ta_kwargs = dict(
        output_dir=str(out_ckpt_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=num_epochs,
        learning_rate=learning_rate,
        warmup_steps=2 if (0 < max_steps <= 15) else 5,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_steps=1,
        save_strategy="no" if (0 < max_steps <= 5) else "steps",
        save_steps=5,
        save_total_limit=3,
        optim="adamw_torch",
        weight_decay=0.01,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        dataloader_pin_memory=False,
    )
    if max_steps > 0:
        ta_kwargs["max_steps"] = max_steps
    training_args = TrainingArguments(**ta_kwargs)

    trainer = ChunkedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=PadDataCollator(tokenizer.pad_token_id),
    )

    resume_ckpt = None
    if not init_adapter_dir and out_ckpt_dir.exists():
        ckpts = sorted(out_ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if ckpts:
            resume_ckpt = str(ckpts[-1])
            print(f"🔄 偵測到既有斷點，將從 {resume_ckpt} 接續訓練！", flush=True)

    import time
    t0 = time.time()
    print(f"🔥 開始微調 Inkling 2 Mini (max_steps={max_steps or 'ALL'})...", flush=True)
    train_res = trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    steps_done = max(1, train_res.global_step)
    print(
        f"⏱️ 訓練階段完成：Step {steps_done} | 耗時 {elapsed:.1f}s | "
        f"Peak VRAM: {peak_vram:.2f} GB | Loss: {train_res.training_loss:.4f}",
        flush=True,
    )

    if skip_export or (0 < max_steps <= 5):
        print("🧪 依設定略過最終存檔與 GGUF 匯出。", flush=True)
        return

    lora_save_dir = WORK_DIR / f"{output_name}-hf"
    model.save_pretrained(str(lora_save_dir))
    processor.save_pretrained(str(lora_save_dir))
    print(f"💾 已儲存 HF LoRA Adapter 至 {lora_save_dir}", flush=True)

    # 釋放 Trainer / Optimizer 顯存再執行驗收測試，避免推理 OOM 影響後續匯出
    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    try:
        run_eval(model, processor)
    except Exception as e:
        print(f"⚠️ 驗收推理略過 ({e})，繼續執行 GGUF 匯出...", flush=True)

    # 轉換為 FP16 GGUF LoRA
    llama_cpp_dir = Path("/content/llama.cpp")
    if not llama_cpp_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_cpp_dir)], check=True)

    gguf_out = WORK_DIR / f"{output_name}-f16.gguf"
    export_gguf_compatible_lora(lora_save_dir, gguf_out, llama_cpp_dir)

    if Path("/content/drive/MyDrive").exists():
        DRIVE_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "-r", str(lora_save_dir), str(DRIVE_DIR)], check=False)
        subprocess.run(["cp", str(gguf_out), str(DRIVE_DIR)], check=False)
        print(f"☁️ 已備份 LoRA 與 GGUF 至 Google Drive: {DRIVE_DIR}", flush=True)


if __name__ == "__main__":
    main()
