"""Audit an explicit dataset of existing VASP results, without starting calculations."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adsorption_support.reference_validation import audit_dft_results
from adsorption_support.provenance import freeze_selection


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--K", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--energy-window", type=float, default=.25)
    parser.add_argument("--freeze-run", type=Path, help="冻结源任务中的实际选样顺序；此模式不回读 DFT")
    parser.add_argument("--candidate-ids", type=int, nargs="+")
    parser.add_argument("--strategy", default="explicit_user_selection")
    args = parser.parse_args(argv)
    if args.freeze_run:
        if args.manifest or not args.candidate_ids:
            parser.error("冻结模式需要 --candidate-ids，不同时指定 DFT 数据集。")
        result = freeze_selection(args.freeze_run, args.candidate_ids, args.output,
            selection_policy="explicit_user_order", context={"strategy": args.strategy})
        print(f"已冻结 {len(result['entries'])} 个候选的来源及顺序。")
        return 0
    if args.manifest is None:
        parser.error("请指定 DFT 数据集或 --freeze-run。")
    report = audit_dft_results(args.manifest, ks=tuple(args.K), energy_window_eV=args.energy_window)
    # Refuse accidental replacement of an earlier audit.
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"回读 {len(report['cases'])} 个体系；新增 DFT 计算 0；"
          f"已测量盆地召回：{report['DFT_basin_recall_measured']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
