from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.io_utils import read_jsonl, write_json


def split_records(records: list[dict], eval_size: int) -> tuple[list[dict], list[dict]]:
    eval_size = max(1, min(eval_size, len(records) - 1)) if len(records) > 1 else 0
    return records[:-eval_size] if eval_size else records, records[-eval_size:] if eval_size else []


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a demo preference dataset for DPO.")
    parser.add_argument("--input", default="data/raw/demo_preference_seed.jsonl")
    parser.add_argument("--train-output", default="data/preference/train.json")
    parser.add_argument("--eval-output", default="data/preference/eval.json")
    parser.add_argument("--eval-size", type=int, default=1)
    args = parser.parse_args()

    records = read_jsonl(PROJECT_ROOT / args.input)
    train_records, eval_records = split_records(records, args.eval_size)
    write_json(train_records, PROJECT_ROOT / args.train_output)
    write_json(eval_records, PROJECT_ROOT / args.eval_output)
    print(f"Wrote {len(train_records)} preference train examples to {Path(args.train_output)}")
    print(f"Wrote {len(eval_records)} preference eval examples to {Path(args.eval_output)}")


if __name__ == "__main__":
    main()