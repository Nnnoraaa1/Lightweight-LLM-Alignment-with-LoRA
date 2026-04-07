from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config_loader import load_config
from utils.llamafactory_utils import (
    build_llamafactory_train_config,
    build_output_dir,
    materialize_latest_pointer,
    resolve_latest_adapter,
    run_llamafactory_train,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch DPO with LLaMA-Factory.")
    parser.add_argument("--model-config", default="configs/model/qwen2_5_0_5b_instruct.yaml")
    parser.add_argument("--hardware-config", default="configs/hardware/rtx3070_8gb.yaml")
    parser.add_argument("--train-config", default="configs/dpo/base.yaml")
    parser.add_argument("--sft-adapter-path", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_config(args.model_config, args.hardware_config, args.train_config)
    adapter_path = resolve_latest_adapter(args.sft_adapter_path or config["paths"].get("sft_adapter_path"))
    if adapter_path is None:
        raise FileNotFoundError(
            "Could not resolve an SFT adapter checkpoint. Run SFT first or pass --sft-adapter-path."
        )

    output_dir = build_output_dir(config["paths"]["output_root"], config["experiment"]["name"])
    train_config = build_llamafactory_train_config(config, output_dir, adapter_name_or_path=str(adapter_path))
    command = run_llamafactory_train(config, train_config, output_dir, dry_run=args.dry_run)
    if not args.dry_run:
        materialize_latest_pointer(output_dir)
    print("Using SFT adapter:", adapter_path)
    print("Resolved command:", " ".join(command))
    print("Resolved config:", output_dir / "llamafactory_train.yaml")


if __name__ == "__main__":
    main()