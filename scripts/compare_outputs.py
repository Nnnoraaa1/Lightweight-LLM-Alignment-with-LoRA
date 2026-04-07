from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.eval_utils import build_side_by_side, render_markdown_report
from utils.io_utils import ensure_dir, read_jsonl, write_csv, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Create side-by-side comparison tables for model outputs.")
    parser.add_argument("--base", required=True)
    parser.add_argument("--sft", required=True)
    parser.add_argument("--dpo", required=True)
    parser.add_argument("--output-dir", default="reports/comparisons")
    args = parser.parse_args()

    all_records = []
    for path in (args.base, args.sft, args.dpo):
        all_records.extend(read_jsonl(path))

    comparison_rows = build_side_by_side(all_records)
    output_dir = ensure_dir(PROJECT_ROOT / args.output_dir)
    write_json(comparison_rows, output_dir / "comparison.json")
    write_csv(comparison_rows, output_dir / "comparison.csv")
    report = render_markdown_report("Model Output Comparison", [], comparison_rows)
    (output_dir / "comparison.md").write_text(report, encoding="utf-8")
    print(f"Wrote comparison artifacts to {Path(output_dir)}")


if __name__ == "__main__":
    main()