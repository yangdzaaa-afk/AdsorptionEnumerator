"""Bounded site/adsorbate matrix; shared production geometry and export gates.

Finite failures never become global site priorities or physical exclusions.
Inputs, visits and resource limits are recorded. No ML or DFT is performed.
"""
import argparse
import hashlib
from collections import Counter, deque
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.compare_search import load_program, peak_rss_bytes
from adsorption_support.binding import pose_streams
from adsorption_support.conformers import build_conformers
from adsorption_support.coverage_assessment import DirectionVisits, direction_key, search_outcome
from adsorption_support.equivalence import ContactEquivalence
from adsorption_support.geometry import SamplingOptions, SubstrateSymmetry
from adsorption_support.pipeline import _plan, _redistribute_budget, prepare_contact_modes
from adsorption_support.screening import ContactScreen, periodic_export_screen
from adsorption_support.site_backends import site_quality
from adsorption_support.site_catalog import prepare_substrate


ADSORBATES = {"H": "[H]", "O": "[O]", "N": "[N]", "CO": "[C-]#[O+]", "NO": "[N]=O",
    "nitrate": "[O-][N+](=O)[O-]", "hydroxylamine": "NO", "formate": "[O-]C=O",
    "pyridine": "n1ccccc1", "benzene": "c1ccccc1", "glycine": "NCC(=O)O"}


def native_controls(sites):
    """Recover Native's own proposals, without borrowing other directions.

    The full joint exposed-atom pool remains available to both cohorts for
    additional multidentate contacts, as in production reference-site search.
    """
    result = []
    for site in sites:
        if "native" not in site["sources"]:
            continue
        observations = [e for e in site["site_evidence"] if e["sources"] == ["native"]]
        directions = [deepcopy(next(e for e in d["observations"] if "native" in e["sources"]))
                      for d in site["direction_evidence"] if any("native" in e["sources"] for e in d["observations"])]
        if not observations or not directions:
            raise ValueError("Native 对照缺少当前来源或方向证据。")
        result.append({**deepcopy(observations[0]), "site_id": site["site_id"], "site_index": site["site_index"],
            "normals": [e["normal"] for e in directions], "normal_labels": [e["label"] for e in directions],
            "direction_evidence": [{"normal": e["normal"], "observations": [e]} for e in directions],
            "site_evidence": deepcopy(observations), "exposed_surface_indices": site["exposed_surface_indices"]})
    return result


def audit_order(sites):
    """Cycle source sets and coarse environments within the same group cap."""
    sources = {}
    for site in sorted(sites, key=lambda s: s["site_id"]):
        environment = json.dumps(site.get("budget_group", site.get("environment")), sort_keys=True)
        groups = sources.setdefault(tuple(sorted(site["sources"])), {})
        groups.setdefault(environment, deque()).append(site)
    active = deque(deque(groups.values()) for groups in sources.values())
    while active:
        groups = active.popleft()
        members = groups.popleft()
        yield members.popleft()
        if members:
            groups.append(members)
        if groups:
            active.append(groups)


def audit_case(case, metadata, molecule, slab, *, budget=12, seed=17, conformers=None,
               options=None, site_limit=None, adsorbate_id="input", substrate_symmetry=None):
    sites = deepcopy(metadata["sites"])
    for site in sites:
        site["exposed_surface_indices"] = list(metadata["exposed_surface_indices"][site["side"]])
    options = options or SamplingOptions(max_candidates=budget, budget_per_stratum=budget, conformers=2,
        off_symmetry=0, max_denticity=2, distance_scales=(.85, 1., 1.15), free_orientations=4,
        joint_torsions=True, torsion_max_evaluations=20, geometry_mode=case["sampling"]["geometry_mode"])
    options._generation_work = {"fit_evaluations": 0}
    modes, molecular, surface = prepare_contact_modes(molecule, slab, sites, options)
    screen, export = ContactScreen(slab, options), periodic_export_screen(slab, options)
    screen.molecular_analysis, screen.surface_analysis = molecular, surface
    symbols = [s.specie.symbol for s in molecule]
    symmetry = substrate_symmetry or SubstrateSymmetry(slab)
    groups = ({"particle_all": sites} if options.geometry_mode == "particle" else {
        "native_control": native_controls(sites),
        "non_native_exclusive": [s for s in sites if len(s["sources"]) == 1 and s["sources"] != ["native"]]})
    rows = []
    for group, candidates in groups.items():
        for rank, site in enumerate(audit_order(candidates)):
            started = time.perf_counter()
            counts, mode_visits, scale_visits = Counter(), Counter(), Counter()
            visits = DirectionVisits([site], distinguish_patterns=options.site_sampling_policy == "depth_v1")
            options._direction_visits = visits
            actual, streams, allocations = 0, [], []
            before = dict(options._generation_work)
            checked = site_limit is None or rank < site_limit
            if checked:
                unique = ContactEquivalence(slab, molecule, options.dedup_tol, substrate_symmetry=symmetry)
                for ci, conformer in enumerate(conformers or [molecule]):
                    for stream in pose_streams(conformer, [site], modes, options, seed=seed+ci*104729, slab=slab):
                        stream["conformer"] = conformer
                        streams.append(stream)
                _, allocations = _plan(streams, options, seed=seed) if streams else (0, [])
            visits.plan(streams)
            coverage = [{"allocation": n, "sampled": 0, "generator_exhausted": False} for n in allocations]
            pending = deque(i for i, n in enumerate(allocations) if n)
            try:
                while pending:
                    index = pending.popleft()
                    stream = streams[index]
                    pose = next(stream["generator"], None)
                    if pose is None:
                        coverage[index]["generator_exhausted"] = True
                        for recipient in _redistribute_budget(streams, coverage, options.budget_per_stratum):
                            if recipient not in pending:
                                pending.append(recipient)
                        continue
                    coverage[index]["sampled"] += 1
                    if coverage[index]["sampled"] < coverage[index]["allocation"]:
                        pending.append(index)
                    actual += 1
                    visits.observe(pose, stream["conformer"].properties.get("conformer_id", 0))
                    mode_visits[pose["mode"]["kind"]] += 1
                    scale_visits[str(pose.get("distance_scale"))] += 1
                    for variant in screen.final_variants(pose, symbols, molecule=stream["conformer"], export_screen=export):
                        visits.screen(pose["site"], variant)
                        counts["attempts_including_repairs"] += 1
                        if variant["reason"] is None:
                            counts["geometry_valid"] += 1
                            counts[variant["metrics"]["contact_status"]] += 1
                            if not unique.is_duplicate(variant["coords"], variant["contacts"], side=site.get("side", "top")):
                                counts["strict_independent"] += 1
                        else:
                            counts[variant["reason"]] += 1
            finally:
                for stream in streams:
                    stream["close"]()
            outcome = search_outcome(checked=checked, applicable=bool(streams),
                attempted=any(r["generator_exhausted"] for r in coverage), sampled=actual, counts=counts)
            directions = {i: visits.events[(direction_key(site)[0], i)]["sampled"] for i in range(len(site["normals"]))}
            rows.append({"site_id": site["site_id"], "control_group": group, "sources": site["sources"],
                "type": site["site_type"], "probe_quality": site_quality(site), "actual_raw_poses": actual,
                "counts": dict(counts), "strata": len(streams), "unallocated_strata": sum(n == 0 for n in allocations),
                "direction_visits": {i: n for i,n in directions.items() if n},
                "unvisited_direction_indices": [i for i,n in directions.items() if not n],
                "direction_audit": visits.summary(checked=checked,
                    raw_budget_reached=0 < options.max_candidates <= actual), "checked": checked,
                "mode_visits": dict(mode_visits), "distance_scale_visits": dict(scale_visits), "geometry_outcome": outcome,
                "physical_inaccessibility": "not_established_for_this_adsorbate",
                "fit_work": {k: v-before.get(k, 0) for k, v in options._generation_work.items() if isinstance(v, (int, float))},
                "wall_seconds": time.perf_counter()-started})
    return {"case_id": case["case_id"], "split": case["split"], "adsorbate_id": adsorbate_id,
        "sites": rows, "options": asdict(options), "conformer_count": len(conformers or [molecule]),
        "summary": {group: dict(Counter(r["geometry_outcome"] for r in rows if r["control_group"] == group)) for group in groups},
        "screening_work": screen.diagnostics, "export_screening_work": export.diagnostics if export else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--case-manifest", type=Path, help="与 compare_search 使用相同的冻结清单")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-per-site", type=int, default=12)
    parser.add_argument("--adsorbates", nargs="+", choices=tuple(ADSORBATES), default=list(ADSORBATES))
    parser.add_argument("--site-limit-per-group", type=int)
    parser.add_argument("--conformers", type=int, default=2)
    parser.add_argument("--direction-budget-policy", choices=("individual", "regions_v1"), default="individual")
    args = parser.parse_args(argv)
    if args.budget_per_site < 1 or args.conformers < 1 or (args.site_limit_per_group is not None and args.site_limit_per_group < 1):
        parser.error("budgets, conformers and optional site limit must be positive")
    root = args.comparison.resolve().parent
    report = json.loads(args.comparison.read_text(encoding="utf-8"))
    manifest_path = args.case_manifest or root/"frozen_inputs/cases.json"
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != report["case_manifest_sha256"]:
        raise ValueError("位点审核清单与基准运行不一致。")
    manifest = json.loads(raw)
    program, results = load_program(), []
    cache_directory = args.output.parent/"molecule-caches"
    cache_directory.mkdir(parents=True, exist_ok=True)
    started, cpu = time.perf_counter(), time.process_time()
    for case in manifest["cases"]:
        run = next(r for r in report["results"] if r["case_id"] == case["case_id"] and r["strategy"] == "stratified")
        metadata = json.loads((Path(run["output"])/"metadata.json").read_text(encoding="utf-8"))
        substrate = manifest_path.parent/case["poscar"]
        if hashlib.sha256(substrate.read_bytes()).hexdigest() != run["independent_input"]["slab_sha256"]:
            raise ValueError("位点审核基底与基准运行不一致。")
        slab, _, _ = prepare_substrate(substrate, mode=case["sampling"]["geometry_mode"])
        symmetry = SubstrateSymmetry(slab)
        for name in args.adsorbates:
            molecule, source = program.resolve("smiles:"+ADSORBATES[name], cache_directory/(name+".json"), True, run["seed"], False)
            options = SamplingOptions(max_candidates=args.budget_per_site, budget_per_stratum=args.budget_per_site,
                conformers=args.conformers, conformer_policy="reference_ensemble", off_symmetry=0, max_denticity=2,
                distance_scales=(.85, 1., 1.15), free_orientations=4, joint_torsions=True, torsion_max_evaluations=20,
                direction_budget_policy=args.direction_budget_policy, geometry_mode=case["sampling"]["geometry_mode"])
            conformers, info = build_conformers(molecule, source.get("smiles"), count=options.conformers,
                seed=run["seed"], optimize=False, reference_policy=options.conformer_policy,
                rmsd_threshold=options.conformer_rmsd, energy_window=options.energy_window, prune_energy=options.energy_prune)
            result = audit_case(case, metadata, conformers[0], slab, conformers=conformers, options=options,
                budget=args.budget_per_site, seed=run["seed"], site_limit=args.site_limit_per_group, adsorbate_id=name,
                substrate_symmetry=symmetry)
            result.update(smiles=ADSORBATES[name], identity=source, conformer_info=info)
            results.append(result)
            print(json.dumps({"case_id": case["case_id"], "adsorbate": name, "summary": result["summary"]}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"version": "bounded-site-adsorbate-audit-4", "results": results,
        "sampling_order": "source_set_then_environment_round_robin", "case_manifest_sha256": report["case_manifest_sha256"],
        "budget_per_site": args.budget_per_site, "site_limit_per_group": args.site_limit_per_group,
        "scope": "native_controls_and_exclusive_proposals;shared_production_geometry_and_periodic_export_gate;per_site_strict_counts",
        "unmatched_meaning": "bounded_observation;no_global_site_priority_change;no_physical_exclusion_proof",
        "ML_or_DFT": False, "wall_seconds": time.perf_counter()-started, "cpu_seconds": time.process_time()-cpu,
        "peak_rss_bytes": peak_rss_bytes()}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
