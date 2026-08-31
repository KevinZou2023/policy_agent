#!/usr/bin/env python
"""Run BacktestEngine for one prediction CSV and matched base strategies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_llm_admission_walkforward import evaluate_predictions  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--bases", default="B&H,MR,TREND,DEFENSIVE,CASH")
    parser.add_argument("--benchmark", default="510300.SH")
    parser.add_argument("--slippage-bps", type=float, default=0.0)
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    _, summary = evaluate_predictions(
        prediction_csv=Path(args.predictions),
        output_dir=output_dir,
        bases=[item.strip() for item in args.bases.split(",") if item.strip()],
        start=args.start_date,
        end=args.end_date,
        benchmark=args.benchmark,
        slippage_bps=args.slippage_bps,
        arm_name=args.arm_name,
    )
    (output_dir / "run_metadata.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
