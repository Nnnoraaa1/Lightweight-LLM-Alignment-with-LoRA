from __future__ import annotations

from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from utils.config_loader import resolve_path
from utils.prompt_utils import build_messages, fallback_prompt


def _resolve_dtype(dtype_name: str | None) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping.get((dtype_name or "float16").lower(), torch.float16)


def load_tokenizer(model_name_or_path: str, trust_remote_code: bool = True):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(
    model_name_or_path: str,
    hardware_config: dict[str, Any],
    adapter_name_or_path: str | None = None,
    trust_remote_code: bool = True,
):
    quantization_bit = hardware_config.get("quantization_bit")
    load_in_4bit = hardware_config.get("load_in_4bit", False)
    dtype = _resolve_dtype(hardware_config.get("inference_dtype"))

    model_kwargs: dict[str, Any] = {
        "device_map": hardware_config.get("device_map", "auto"),
        "trust_remote_code": trust_remote_code,
    }
    if quantization_bit == 4 and load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=hardware_config.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=dtype,
        )
    else:
        model_kwargs["torch_dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    if adapter_name_or_path:
        adapter_path = resolve_path(adapter_name_or_path)
        if adapter_path and adapter_path.exists():
            model = PeftModel.from_pretrained(model, str(adapter_path))
        else:
            raise FileNotFoundError(f"Adapter path not found: {adapter_name_or_path}")
    model.eval()
    return model


def generate_response(
    model,
    tokenizer,
    prompt: str,
    generation_config: dict[str, Any],
) -> str:
    system_prompt = generation_config.get("system_prompt")
    messages = build_messages(prompt, system_prompt)

    try:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        prompt_text = fallback_prompt(prompt, system_prompt)

    model_device = getattr(model, "device", None)
    if model_device is None:
        model_device = next(model.parameters()).device

    inputs = tokenizer(prompt_text, return_tensors="pt")
    inputs = {key: value.to(model_device) for key, value in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=generation_config.get("max_new_tokens", 192),
            temperature=generation_config.get("temperature", 0.7),
            top_p=generation_config.get("top_p", 0.9),
            do_sample=generation_config.get("do_sample", True),
            repetition_penalty=generation_config.get("repetition_penalty", 1.05),
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated = output_ids[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def build_variant_specs(
    model_config: dict[str, Any],
    inference_config: dict[str, Any],
    sft_adapter_path: str | None = None,
    dpo_adapter_path: str | None = None,
) -> dict[str, dict[str, Any]]:
    base_model = model_config["model"]["model_name_or_path"]
    return {
        "base": {
            "model_name_or_path": base_model,
            "adapter_name_or_path": None,
        },
        "sft": {
            "model_name_or_path": base_model,
            "adapter_name_or_path": sft_adapter_path or inference_config.get("paths", {}).get("sft_adapter_path"),
        },
        "dpo": {
            "model_name_or_path": base_model,
            "adapter_name_or_path": dpo_adapter_path or inference_config.get("paths", {}).get("dpo_adapter_path"),
        },
    }