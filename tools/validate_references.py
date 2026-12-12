"""Run the frozen independent-reference audit offline; write a JSON report."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adsorption_support.reference_validation import DEFAULT_REFERENCES, audit_references


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, default=DEFAULT_REFERENCES)
    parser.add_argument("--budgets", type=int, nargs="+", default=[256])
    parser.add_argument("--split", choices=("development", "holdout"))
    parser.add_argument("--site-sampling-policy", choices=("all", "depth_v1"), default="all")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_references(args.references, budgets=tuple(args.budgets), split=args.split,
                              site_sampling_policy=args.site_sampling_policy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["summaries"], ensure_ascii=False, indent=2))
