from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.infer import _resolve_requested_adapter, run_inference_for_variant
from utils.config_loader import load_config, resolve_path
from utils.eval_utils import build_side_by_side, evaluate_records, render_markdown_report
from utils.io_utils import ensure_dir, read_jsonl, write_csv, write_json, write_jsonl
from utils.llamafactory_utils import timestamp
from utils.model_utils import build_variant_specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference, compute lightweight metrics, and save reports.")
    parser.add_argument("--model-config", default="configs/model/qwen2_5_0_5b_instruct.yaml")
    parser.add_argument("--hardware-config", default="configs/hardware/rtx3070_8gb.yaml")
    parser.add_argument("--inference-config", default="configs/inference/default.yaml")
    parser.add_argument("--prompts-path", default=None)
    parser.add_argument("--output-dir", default="reports/evaluations")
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

    sft_adapter_path = _resolve_requested_adapter("SFT", args.sft_adapter_path or inference_config["paths"].get("sft_adapter_path"))
    dpo_adapter_path = _resolve_requested_adapter("DPO", args.dpo_adapter_path or inference_config["paths"].get("dpo_adapter_path"))
    variant_specs = build_variant_specs(model_config, inference_config, sft_adapter_path, dpo_adapter_path)

    run_dir = ensure_dir(PROJECT_ROOT / args.output_dir / f"run_{timestamp()}")
    all_records = []
    for variant in ("base", "sft", "dpo"):
        outputs = run_inference_for_variant(
            variant,
            variant_specs[variant],
            prompts,
            model_config,
            hardware_config,
            inference_config,
        )
        write_jsonl(outputs, run_dir / f"{variant}.jsonl")
        all_records.extend(outputs)

    per_example, summary = evaluate_records(
        all_records,
        refusal_markers=inference_config["evaluation"]["refusal_markers"],
        redirect_markers=inference_config["evaluation"]["redirect_markers"],
    )
    comparison_rows = build_side_by_side(per_example)

    write_json(per_example, run_dir / "per_example.json")
    write_csv(per_example, run_dir / "per_example.csv")
    write_json(summary, run_dir / "summary.json")
    write_csv(summary, run_dir / "summary.csv")
    write_json(comparison_rows, run_dir / "comparison.json")
    write_csv(comparison_rows, run_dir / "comparison.csv")
    report = render_markdown_report("LLM Alignment Evaluation Report", summary, comparison_rows)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    print(f"Saved evaluation artifacts to {run_dir}")


if __name__ == "__main__":
    main()