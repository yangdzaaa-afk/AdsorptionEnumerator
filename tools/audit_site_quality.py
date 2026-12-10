"""Audit every new exclusive site with the current binding/contact engine.

Uses frozen independent slab/SMILES inputs. A failed bounded search is not a
proof of physical impossibility; energies and DFT recall are not measured.
"""
import argparse
from collections import Counter, deque
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.compare_search import load_program, peak_rss_bytes
from adsorption_support.binding import _graph, enumerate_binding_modes, pose_streams
from adsorption_support.chemistry import annotate_surface_sites, apply_chemistry_policy
from adsorption_support.geometry import SamplingOptions
from adsorption_support.pipeline import _plan
from adsorption_support.screening import ContactScreen
from adsorption_support.site_backends import site_quality
from adsorption_support.site_catalog import prepare_substrate


def audit_case(case, metadata, molecule, slab, *, budget=12, seed=17):
    sites = deepcopy(metadata["sites"])
    surface = annotate_surface_sites(slab, sites)
    options = SamplingOptions(max_candidates=budget, budget_per_stratum=budget, conformers=1,
        off_symmetry=0, max_denticity=1, binding_kinds=("single",), distance_scales=(1.,),
        free_orientations=0, geometry_mode=case["sampling"]["geometry_mode"])
    modes, molecular = apply_chemistry_policy(molecule, _graph(molecule),
        enumerate_binding_modes(molecule, options.anchors, max_denticity=1, binding_kinds=("single",)), "chon")
    options._molecular_analysis, options._surface_analysis = molecular, surface
    screen = ContactScreen(slab, options)
    screen.molecular_analysis, screen.surface_analysis = molecular, surface
    symbols = [s.specie.symbol for s in molecule]
    selected = [s for s in sites if len(s["sources"]) == 1 and s["sources"] != ["native"]]
    if options.geometry_mode == "particle":
        selected = sites
    rows = []
    for site in selected:
        started = time.perf_counter()
        streams = pose_streams(molecule, [site], modes, options, seed=seed, slab=slab)
        _, allocations = _plan(streams, options, seed=seed)
        remaining = list(allocations)
        pending = deque(i for i, count in enumerate(remaining) if count)
        counts, actual = Counter(), 0
        try:
            while pending:
                index = pending.popleft()
                pose = next(streams[index]["generator"], None)
                if pose is None:
                    continue
                remaining[index] -= 1
                if remaining[index]:
                    pending.append(index)
                actual += 1
                for variant in screen.variants(pose, symbols, molecule=molecule):
                    counts["attempts_including_repairs"] += 1
                    if variant["reason"] is None:
                        counts["geometry_valid"] += 1
                        counts[variant["metrics"]["contact_status"]] += 1
                    else:
                        counts[variant["reason"]] += 1
        finally:
            for stream in streams:
                stream["close"]()
        rows.append({"site_id": site["site_id"], "sources": site["sources"], "type": site["site_type"],
            "probe_quality": site_quality(site), "actual_raw_poses": actual, "counts": dict(counts),
            "strata": len(streams), "unallocated_strata": sum(count == 0 for count in allocations),
            "geometry_outcome": "target_preserved_found" if counts["contact_preserved"] else
                "geometry_only_found" if counts["geometry_valid"] else "not_found_within_budget",
            "wall_seconds": time.perf_counter()-started})
    return {"case_id": case["case_id"], "split": case["split"], "sites": rows, "options": asdict(options),
        "summary": dict(Counter(row["geometry_outcome"] for row in rows)), "screening_work": screen.diagnostics}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-per-site", type=int, default=12)
    args = parser.parse_args(argv)
    if args.budget_per_site < 1:
        parser.error("budget-per-site must be positive")
    root = args.comparison.resolve().parent
    report = json.loads(args.comparison.read_text(encoding="utf-8"))
    manifest = json.loads((root/"frozen_inputs/cases.json").read_text(encoding="utf-8"))
    program, results = load_program(), []
    cache_directory = args.output.parent/"molecule-caches"
    cache_directory.mkdir(parents=True, exist_ok=True)
    started, cpu = time.perf_counter(), time.process_time()
    for case in manifest["cases"]:
        run = next(r for r in report["results"] if r["case_id"] == case["case_id"] and r["strategy"] == "stratified")
        metadata = json.loads((Path(run["output"])/"metadata.json").read_text(encoding="utf-8"))
        slab, _, _ = prepare_substrate(root/"frozen_inputs"/case["poscar"], mode=case["sampling"]["geometry_mode"])
        molecule, _ = program.resolve("smiles:"+case["smiles"], cache_directory/(case["case_id"]+".json"), True, run["seed"], False)
        result = audit_case(case, metadata, molecule, slab, budget=args.budget_per_site, seed=run["seed"])
        results.append(result)
        print(json.dumps({"case_id": case["case_id"], "sites": len(result["sites"]), "summary": result["summary"]}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"version": "bounded-site-adsorbate-audit-1", "results": results,
        "budget_per_site": args.budget_per_site, "scope": "new_exclusive_sites_and_all_particle_sites;single_anchor;shared_geometry_engine",
        "unmatched_meaning": "not_found_within_budget;not_a_proof_of_infeasibility",
        "ML_or_DFT": False, "wall_seconds": time.perf_counter()-started, "cpu_seconds": time.process_time()-cpu,
        "peak_rss_bytes": peak_rss_bytes()}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
