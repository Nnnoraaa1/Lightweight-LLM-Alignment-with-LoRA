from __future__ import annotations

import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from utils.config_loader import resolve_path
from utils.io_utils import ensure_dir, write_json, write_yaml


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def resolve_latest_adapter(path_value: str | Path | None) -> Path | None:
    candidate = resolve_path(path_value)
    if candidate is None:
        return None
    if candidate.name == "latest":
        parent = candidate.parent
        if not parent.exists():
            return None
        subdirs = [item for item in parent.iterdir() if item.is_dir() and item.name != "latest"]
        if not subdirs:
            return None
        return sorted(subdirs)[-1]
    if candidate.exists():
        return candidate
    return None


def build_output_dir(output_root: str | Path, experiment_name: str) -> Path:
    root = resolve_path(output_root)
    if root is None:
        raise ValueError("output_root must not be null")
    return ensure_dir(root / f"{experiment_name}_{timestamp()}")


def materialize_latest_pointer(output_dir: Path) -> None:
    return None


def build_llamafactory_train_config(
    config: dict[str, Any],
    output_dir: Path,
    adapter_name_or_path: str | None = None,
) -> dict[str, Any]:
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    dataset_cfg = config.get("dataset", {})
    hardware_cfg = config.get("hardware", {})
    lora_cfg = config.get("lora", {})
    paths_cfg = config.get("paths", {})

    resolved: dict[str, Any] = {
        "model_name_or_path": model_cfg["model_name_or_path"],
        "template": model_cfg["template"],
        "trust_remote_code": model_cfg.get("trust_remote_code", True),
        "stage": train_cfg["stage"],
        "do_train": True,
        "finetuning_type": train_cfg.get("finetuning_type", "lora"),
        "dataset_dir": str(resolve_path(paths_cfg["dataset_dir"])),
        "dataset": dataset_cfg["train_name"],
        "eval_dataset": dataset_cfg.get("eval_name"),
        "cutoff_len": train_cfg.get("cutoff_len", 1024),
        "max_samples": train_cfg.get("max_samples"),
        "preprocessing_num_workers": train_cfg.get("preprocessing_num_workers", 2),
        "overwrite_cache": train_cfg.get("overwrite_cache", True),
        "output_dir": str(output_dir),
        "logging_steps": train_cfg.get("logging_steps", 10),
        "save_steps": train_cfg.get("save_steps", 100),
        "eval_steps": train_cfg.get("eval_steps", 100),
        "plot_loss": train_cfg.get("plot_loss", True),
        "overwrite_output_dir": train_cfg.get("overwrite_output_dir", True),
        "save_total_limit": train_cfg.get("save_total_limit", 2),
        "per_device_train_batch_size": hardware_cfg.get("per_device_train_batch_size", 1),
        "per_device_eval_batch_size": hardware_cfg.get("per_device_eval_batch_size", 1),
        "gradient_accumulation_steps": hardware_cfg.get("gradient_accumulation_steps", 1),
        "learning_rate": train_cfg.get("learning_rate", 2.0e-4),
        "num_train_epochs": train_cfg.get("num_train_epochs", 1.0),
        "lr_scheduler_type": train_cfg.get("lr_scheduler_type", "cosine"),
        "warmup_ratio": train_cfg.get("warmup_ratio", 0.1),
        "bf16": hardware_cfg.get("use_bf16", False),
        "fp16": hardware_cfg.get("use_fp16", True),
        "gradient_checkpointing": hardware_cfg.get("gradient_checkpointing", True),
        "seed": train_cfg.get("seed", 42),
        "lora_rank": lora_cfg.get("lora_rank", 8),
        "lora_alpha": lora_cfg.get("lora_alpha", 16),
        "lora_dropout": lora_cfg.get("lora_dropout", 0.05),
        "lora_target": lora_cfg.get("lora_target", "all"),
        "use_rslora": lora_cfg.get("use_rslora", False),
    }

    quantization_bit = hardware_cfg.get("quantization_bit")
    if quantization_bit:
        resolved["quantization_bit"] = quantization_bit

    if adapter_name_or_path:
        resolved["adapter_name_or_path"] = adapter_name_or_path

    if train_cfg.get("stage") == "dpo":
        resolved["pref_beta"] = train_cfg.get("pref_beta", 0.1)
        resolved["pref_loss"] = train_cfg.get("pref_loss", "sigmoid")
        resolved["create_new_adapter"] = train_cfg.get("create_new_adapter", True)

    return {key: value for key, value in resolved.items() if value is not None}


def run_llamafactory_train(
    config: dict[str, Any],
    resolved_train_config: dict[str, Any],
    output_dir: Path,
    dry_run: bool = False,
) -> list[str]:
    launcher_command = config.get("launcher", {}).get("command", "llamafactory-cli")
    config_path = output_dir / "llamafactory_train.yaml"
    write_yaml(resolved_train_config, config_path)
    write_json(config, output_dir / "resolved_project_config.json")
    command = [launcher_command, "train", str(config_path)]
    if dry_run:
        return command
    if shutil.which(launcher_command) is None:
        raise FileNotFoundError(
            f"Could not find `{launcher_command}` in PATH. Install LLaMA-Factory first."
        )
    subprocess.run(command, check=True)
    return command