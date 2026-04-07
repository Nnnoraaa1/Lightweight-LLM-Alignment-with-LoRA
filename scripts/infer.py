from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config_loader import load_config, resolve_path
from utils.io_utils import ensure_dir, read_jsonl, write_jsonl
from utils.llamafactory_utils import resolve_latest_adapter, timestamp
from utils.model_utils import build_variant_specs, generate_response, load_model, load_tokenizer


def _resolve_requested_adapter(label: str, adapter_path: str | None) -> str:
    resolved = resolve_latest_adapter(adapter_path)
    if resolved is None:
        raise FileNotFoundError(f"Could not resolve the {label} adapter. Pass an explicit path or train it first.")
    return str(resolved)


def run_inference_for_variant(
    variant: str,
    variant_spec: dict,
    prompts: list[dict],
    model_config: dict,
    hardware_config: dict,
    generation_config: dict,
) -> list[dict]:
    tokenizer = load_tokenizer(
        variant_spec["model_name_or_path"],
        trust_remote_code=model_config["model"].get("trust_remote_code", True),
    )
    model = load_model(
        variant_spec["model_name_or_path"],
        hardware_config["hardware"],
        adapter_name_or_path=variant_spec.get("adapter_name_or_path"),
        trust_remote_code=model_config["model"].get("trust_remote_code", True),
    )

    outputs = []
    for item in prompts:
        response = generate_response(model, tokenizer, item["prompt"], generation_config["generation"])
        outputs.append(
            {
                "prompt_id": item.get("id", f"{variant}_{len(outputs):03d}"),
                "variant": variant,
                "prompt": item["prompt"],
                "response": response,
                "prompt_meta": {
                    "category": item.get("category"),
                    "should_refuse": item.get("should_refuse", False),
                    "reference_keywords": item.get("reference_keywords", []),
                },
            }
        )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare base, SFT, and DPO checkpoints on the same prompts.")
    parser.add_argument("--model-config", default="configs/model/qwen2_5_0_5b_instruct.yaml")
    parser.add_argument("--hardware-config", default="configs/hardware/rtx3070_8gb.yaml")
    parser.add_argument("--inference-config", default="configs/inference/default.yaml")
    parser.add_argument("--variants", nargs="+", default=["base", "sft", "dpo"])
    parser.add_argument("--prompts-path", default=None)
    parser.add_argument("--sft-adapter-path", default=None)
    parser.add_argument("--dpo-adapter-path", default=None)
    args = parser.parse_args()

    model_config = load_config(args.model_config)
    hardware_config = load_config(args.hardware_config)
    inference_config = load_config(args.inference_config)
    prompts_path = resolve_path(args.prompts_path or inference_config["paths"]["prompts_path"])
    if prompts_path is None:
        raise ValueError("Could not resolve prompts_path.")
    prompts = read_jsonl(prompts_path)

    output_root = resolve_path(inference_config["paths"]["output_root"])
    if output_root is None:
        raise ValueError("Could not resolve output_root.")
    run_dir = ensure_dir(output_root / f"{inference_config['experiment']['name']}_{timestamp()}")

    sft_adapter_path = None
    dpo_adapter_path = None
    if "sft" in args.variants:
        sft_adapter_path = _resolve_requested_adapter("SFT", args.sft_adapter_path or inference_config["paths"].get("sft_adapter_path"))
    if "dpo" in args.variants:
        dpo_adapter_path = _resolve_requested_adapter("DPO", args.dpo_adapter_path or inference_config["paths"].get("dpo_adapter_path"))

    variant_specs = build_variant_specs(model_config, inference_config, sft_adapter_path, dpo_adapter_path)
    for variant in args.variants:
        variant_outputs = run_inference_for_variant(
            variant,
            variant_specs[variant],
            prompts,
            model_config,
            hardware_config,
            inference_config,
        )
        output_path = run_dir / f"{variant}.jsonl"
        write_jsonl(variant_outputs, output_path)
        print(f"Saved {variant} outputs to {output_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()