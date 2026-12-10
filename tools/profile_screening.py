"""Reproducible screening profile on generated slabs; no energy/DFT claims."""
import argparse
from collections import Counter
import cProfile
import hashlib
import json
from pathlib import Path
import pstats
import subprocess
import sys
import time
from types import ModuleType

import numpy as np
from ase.build import fcc111
from pymatgen.io.ase import AseAtomsAdaptor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adsorption_support.geometry import SamplingOptions
from adsorption_support.screening import ContactScreen


def measure(size, draws, screen_class=ContactScreen):
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(size, size, 3), vacuum=10))
    screen = screen_class(slab, SamplingOptions())
    rng = np.random.default_rng(71)
    origins = np.c_[rng.random((draws, 2)), np.zeros(draws)] @ slab.lattice.matrix
    origins[:, 2] = slab.cart_coords[:, 2].max() + 2.0
    inputs = [origin + np.array([[-1.16, 0, 0], [0, 0, 0], [1.16, 0, 0]]) for origin in origins]
    start = time.perf_counter()
    outcomes = [screen.evaluate(coords, ["O", "C", "O"], []) for coords in inputs]
    elapsed = time.perf_counter() - start
    work = dict(getattr(screen, "diagnostics", {}))
    # Freeze the old physical decisions separately from new quality annotations.
    decisions = [{"reason": reason, "flags": flags, "nearest": metrics["nearest_pair"],
                  "additional": metrics["additional_close_contacts"],
                  "min_surface_distance": metrics["min_surface_distance"],
                  "min_image_distance": metrics["min_image_distance"]} for reason, flags, metrics in outcomes]
    profile = cProfile.Profile()
    profile.enable()
    for coords in inputs:
        screen.evaluate(coords, ["O", "C", "O"], [])
    profile.disable()
    stats = pstats.Stats(profile)
    functions = sorted([{"function": f"{Path(file).name}:{line}:{name}", "calls": value[1],
                         "own_seconds": value[2], "cumulative_seconds": value[3]}
                        for (file, line, name), value in stats.stats.items()],
                       key=lambda row: row["cumulative_seconds"], reverse=True)[:18]
    return {"surface_size": size, "substrate_atoms": len(slab), "draws": draws,
            "screening_work": work,
            "wall_seconds_unprofiled": elapsed, "profile_functions": functions,
            "decision_sha256": hashlib.sha256(json.dumps(decisions, sort_keys=True).encode()).hexdigest(),
            "reasons": dict(Counter(reason or "geometry_valid" for reason, _, _ in outcomes))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface-size", type=int, nargs="+", default=[3, 8])
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--compare-ref", help="Read the prior screening module from a local Git ref; no checkout")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.draws < 1 or args.repeats < 1 or any(size < 2 for size in args.surface_size):
        parser.error("需要正的评价次数与至少 2×2 的表面。")
    baseline, baseline_sha = None, None
    if args.compare_ref:
        source = subprocess.check_output(["git", "show", f"{args.compare_ref}:adsorption_support/screening.py"],
                                         cwd=Path(__file__).resolve().parents[1])
        baseline_sha = hashlib.sha256(source).hexdigest()
        module = ModuleType("screening_profile_baseline")
        exec(compile(source, "git-reference-screening.py", "exec"), module.__dict__)
        baseline = module.ContactScreen
    rows = []
    for size in args.surface_size:
        for repeat in range(args.repeats):
            phases = [("baseline", baseline), ("current", ContactScreen)] if baseline else [("current", ContactScreen)]
            if repeat % 2:
                phases.reverse()
            for phase, cls in phases:
                rows.append({"phase": phase, "repeat": repeat, **measure(size, args.draws, cls)})
    payload = {"version": "screening-profile-1", "seed": 71,
               "scope": "geometry_screening_only;no_ML_or_DFT_accuracy_or_search_coverage_claim",
               "baseline_ref": args.compare_ref, "baseline_source_sha256": baseline_sha,
               "screening_source_sha256": hashlib.sha256((Path(__file__).resolve().parents[1] /
                   "adsorption_support/screening.py").read_bytes()).hexdigest(), "results": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
