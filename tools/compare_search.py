"""Compare both search policies on synthetic slabs and independent SMILES.

This is a small geometry/cost experiment, not a DFT basin-recall benchmark.
All actual inputs and candidates are retained in a new, explicitly named root.
"""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import subprocess
import tracemalloc
from dataclasses import asdict

from ase.build import fcc111
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CASES = (("Cu111-water", "Cu", "O"), ("Cu111-carbon-dioxide", "Cu", "O=C=O"),
         ("Ag111-pyridine", "Ag", "n1ccccc1"))
STRATEGIES = ("stratified", "depth", "adaptive", "structural", "local", "archive", "multiscale-shallow", "multiscale", "internal", "constrained", "sites", "regions", "sites-regions")


def case_configuration(case, strategy, budget):
    """Freeze physical sampling independently of the ablated search policy."""
    from adsorption_support.geometry import SamplingOptions
    if strategy not in STRATEGIES:
        raise ValueError("不支持的基准搜索策略。")
    reserved = {"search_strategy", "novelty_policy", "novelty_archive", "local_refinement",
                "local_search_policy", "local_max_depth", "max_candidates", "conformer_policy", "terminal_hydrogen_rotations", "chemical_exploration_fraction", "constrained_internal_samples", "site_sampling_policy", "direction_budget_policy"}
    supplied = case.get("sampling", {})
    if not isinstance(supplied, dict) or set(supplied) & reserved:
        raise ValueError("逐体系 sampling 不能覆盖搜索策略或总预算。")
    physical = {"conformers": 1, "off_symmetry": 0, "max_denticity": 1,
                "binding_kinds": ["single", "free"], "distance_policy": "auto", "distance_scales": [1.],
                "budget_per_stratum": max(64, budget), "free_orientations": 16, **supplied}
    stable = {"stratified", "depth", "sites", "regions", "sites-regions"}
    policy = {"search_strategy": "stratified" if strategy in stable else "adaptive",
              "novelty_policy": "retention" if strategy in stable | {"adaptive"} else "structural",
              "site_sampling_policy": ("depth_v1" if strategy == "depth" else
                                       "representative_first_v1" if strategy in {"sites", "sites-regions"} else "all"),
              "direction_budget_policy": "regions_v1" if strategy in {"regions", "sites-regions"} else "individual",
              "local_refinement": strategy in {"local", "multiscale-shallow", "multiscale"},
              "novelty_archive": "stratified" if strategy in {"archive", "multiscale-shallow", "multiscale"} else "bounded",
              "local_search_policy": "multiscale" if strategy in {"multiscale-shallow", "multiscale"} else "fixed",
              "local_max_depth": 1 if strategy == "multiscale-shallow" else 3, "max_candidates": budget}
    if strategy in {"internal", "constrained"}:
        policy.update(conformer_policy="reference_ensemble", terminal_hydrogen_rotations=3, chemical_exploration_fraction=.1)
    if strategy == "constrained":
        policy.update(constrained_internal_samples=2)
    options = asdict(SamplingOptions.from_dict({**physical, **policy}))
    site_types = tuple(case.get("site_types", ["ontop"]))
    repeat = tuple(case.get("repeat", [1, 1, 1]))
    if not site_types or set(site_types) - {"ontop", "bridge", "hollow"}:
        raise ValueError("基准 site_types 不支持。")
    if len(repeat) != 3 or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in repeat) or repeat[2] != 1:
        raise ValueError("基准 repeat 需要正整数面内扩胞，第三维为 1。")
    frozen = {"sampling": {key: value for key, value in options.items() if key not in reserved},
              "site_types": site_types, "repeat": repeat, "optimize": bool(case.get("optimize", False))}
    if "site_backends" in case:
        from adsorption_support.backend_config import BackendOptions
        frozen["backend"] = BackendOptions.from_dict({"site_backends": case["site_backends"], "postprocess": False}).as_dict()
    if "research_goal" in case:
        from adsorption_support.backend_config import BackendOptions
        frozen["backend"] = BackendOptions.from_dict({**frozen.get("backend", {}), "postprocess": False,
                                                       "research_goal": case["research_goal"]}).as_dict()
    digest = hashlib.sha256(json.dumps(frozen, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return options, frozen, digest


def peak_rss_bytes():
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    except ImportError:
        return None


def measure_preparation(site_count, budget=20):
    """A fresh worker measures metadata and generator preparation, not screening."""
    import numpy as np
    from pymatgen.core import Molecule
    from adsorption_support.adaptive_sampling import AdaptiveSampler
    from adsorption_support.binding import pose_streams
    from adsorption_support.geometry import SamplingOptions

    tracemalloc.start()
    start, cpu = time.perf_counter(), time.process_time()
    sites = []
    for index in range(site_count):
        point = np.array([3. * (index % 20), 3. * (index // 20), 0.])
        atom = {"index": index, "image": [0, 0, 0], "coordinate": point, "element": "Cu"}
        sites.append({"site_type": "ontop", "site_index": index + 1, "coordinate": point,
                      "surface_atoms": [atom], "normals": [[0., 0., 1.]], "environment": "terrace"})
    options = SamplingOptions(search_strategy="adaptive", max_candidates=budget, budget_per_stratum=budget,
                              max_denticity=1, distance_scales=(1.,), chemistry_policy="geometry")
    streams = pose_streams(Molecule(["O"], [[0., 0., 0.]]), sites,
                          [{"kind": "single", "anchors": (0,), "denticity": 1}], options)
    prepared = sum(s["preparation"]["constructed"] for s in streams)
    preparation_seconds = time.perf_counter() - start
    sampler = AdaptiveSampler(streams, budget, budget)
    try:
        while (index := sampler.next_stream()) is not None:
            try:
                next(streams[index]["generator"])
            except StopIteration:
                sampler.exhausted(index)
            else:
                sampler.feedback(index, accepted=True)
    finally:
        for stream in streams:
            stream["close"]()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"sites": site_count, "raw_pose_budget": budget, "sampled": sampler.summary()["sampled"],
            "streams": len(streams), "generators_before_sampling": prepared,
            "generators_constructed": sum(s["preparation"]["constructed"] for s in streams),
            "peak_active_generators": sum(s["preparation"]["peak_active"] for s in streams),
            "python_tracemalloc_peak_bytes": peak, "process_peak_rss_bytes": peak_rss_bytes(),
            "preparation_seconds": preparation_seconds, "wall_seconds": time.perf_counter() - start,
            "cpu_seconds": time.process_time() - cpu,
            "scope": "fresh_process;one_stratum;metadata_eager;no_screening_no_internal_fit_no_DFT"}


def load_program():
    spec = importlib.util.spec_from_file_location("search_comparison_program", ROOT / "adsorption-C.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_case(program, poscar, root, case_id, smiles, seed, strategy, budget, *, case=None):
    from adsorption_support.selection_groups import pose_summary
    from adsorption_support.reference_validation import independent_input_identity

    independent = independent_input_identity(poscar, smiles)
    options, frozen, config_hash = case_configuration(case or {}, strategy, budget)
    row = {"case_id": case_id, "smiles": smiles, "seed": seed, "strategy": strategy,
           "raw_pose_budget": budget, "models_used": False,
           "input_sha256": independent["input_sha256"], "independent_input": independent,
           "sampling_config_sha256": config_hash, "frozen_configuration": frozen}
    start, cpu = time.perf_counter(), time.process_time()
    row["options"] = options
    try:
        result = program.generate(poscar, "smiles:" + smiles, root / f"{strategy}-{seed}-{budget}",
            offline=True, optimize=frozen["optimize"], make_plot=False, seed=seed,
            site_types=frozen["site_types"], repeat=frozen["repeat"], backend=frozen.get("backend"),
            options=options,
            log=lambda _: None)
        metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
        records = [json.loads(line) for line in Path(metadata["candidate_ledger"]).read_text(encoding="utf-8").splitlines()]
        retained = [record for record in records if record.get("file")]
        slab = Poscar.from_file(poscar, check_for_potcar=False).structure
        from adsorption_support.surface_input import apply_geometry_mode
        slab = apply_geometry_mode(slab, options["geometry_mode"])
        if result["files"]:
            first = Poscar.from_file(result["files"][0], check_for_potcar=False).structure
            symbols = [first[index - 1].specie.symbol for index in metadata["adsorbate_poscar_indices"]]
        else:
            symbols = []
        poses = Counter(pose_summary(record["coords"], slab, symbols, record["surface_side"])["label"]
                        for record in retained)
        contacts = Counter(record["binding_mode"] for record in retained)
        from adsorption_support.search_benchmark import site_candidate_audit
        from adsorption_support.provenance import file_identity, freeze_selection
        selection_path = Path(result["output"]) / "benchmark_selection.json"
        freeze_selection(result["output"], [r["candidate_id"] for r in retained[:20]], selection_path,
            selection_policy="retained_ledger_order_for_lineage_only_not_energy_selection",
            context={"input_sha256": independent["input_sha256"], "seed": seed,
                     "raw_pose_budget": budget, "strategy": strategy, "sampling_config_sha256": config_hash})
        row.update(status=result["stats"]["status"], stats=result["stats"],
                   actual_raw_poses=result["stats"]["sampled"], geometric_pose_labels=dict(poses),
                   retained_binding_modes=dict(contacts),
                   sampled_strata=sum(bool(item["sampled"]) for item in metadata["sampling_coverage"]),
                   total_strata=len(metadata["sampling_coverage"]),
                   adaptive_search=metadata.get("adaptive_search"),
                   structural_novelty=metadata.get("structural_novelty"),
                   local_refinement=metadata.get("local_refinement"),
                   search_preparation=metadata.get("search_preparation"),
                   generation_work=metadata.get("generation_work"), conformers=metadata.get("conformers"),
                   orientation_reduction=metadata.get("orientation_reduction"),
                   multidentate_prefit_reduction=metadata.get("multidentate_prefit_reduction"),
                   site_backends=metadata.get("site_backends"),
                   site_candidate_audit=site_candidate_audit(metadata["sites"], records),
                   coverage_assessment=metadata.get("coverage_assessment"),
                   surface_internal_sampling=metadata.get("surface_internal_sampling"),
                   selection_manifest=file_identity(selection_path),
                   candidate_ledger=file_identity(metadata["candidate_ledger"]),
                   scientific_version=metadata["scientific_defaults_version"], output=result["output"],
                   source_sha256=metadata["software"]["source_sha256"])
    except (OSError, ValueError) as error:
        row.update(status="failed", error=str(error))
    row["wall_seconds"] = time.perf_counter() - start
    row["strict_independent_outputs_per_second"] = row.get("stats", {}).get("accepted", 0) / row["wall_seconds"]
    row["cpu_seconds"] = time.process_time() - cpu
    row["process_peak_rss_bytes"] = peak_rss_bytes()
    row["rss_scope"] = "process_lifetime_high_water_not_incremental_per_case"
    return row


def paired_summaries(rows, expected_strategies=None):
    """Keep failures and incomplete actual draws alongside each paired upper budget."""
    groups = {}
    for row in rows:
        key = (row["case_id"], row["seed"], row["raw_pose_budget"])
        groups.setdefault(key, []).append(row)
    return [{"case_id": key[0], "seed": key[1], "raw_pose_budget": key[2],
             "input_sha256": values[0]["input_sha256"],
             "same_input": len({r["input_sha256"] for r in values}) == 1 and len({r["smiles"] for r in values}) == 1,
             "same_sampling_configuration": len({r.get("sampling_config_sha256") for r in values}) == 1,
             "same_software": len({json.dumps(r.get("source_sha256"), sort_keys=True) for r in values}) == 1,
             "strategies_complete": expected_strategies is None or
                 sorted(r["strategy"] for r in values) == sorted(expected_strategies),
             "split": values[0].get("split", "demonstration"),
             "strategies": [{"strategy": r["strategy"], "status": r["status"],
                 "actual_raw_poses": r.get("actual_raw_poses"), "accepted": r.get("stats", {}).get("accepted"),
                 "wall_seconds": r["wall_seconds"], "cpu_seconds": r["cpu_seconds"]} for r in values],
             "all_completed": all(r["status"] == "completed" for r in values),
             "same_actual_draws": len({r.get("actual_raw_poses") for r in values}) == 1
                 and all(r.get("actual_raw_poses") is not None for r in values)} for key, values in groups.items()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--budgets", type=int, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 41])
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES,
                        default=["stratified", "adaptive"])
    parser.add_argument("--case-manifest", type=Path, help="固定 case_id/poscar/smiles/split 的独立输入清单")
    parser.add_argument("--preparation-sites", type=int, nargs="+", help="独立进程中检查位点准备；例如 25 100 400")
    parser.add_argument("--preparation-worker", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--isolated", action="store_true", help="各次运行使用独立进程，记录独立 RSS 高水位")
    parser.add_argument("--case-worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--suite", choices=("representative12", "internal6", "spatial6"))
    parser.add_argument("--research-goal", choices=("structure_search", "training_data"), default="structure_search")
    args = parser.parse_args(argv)
    if args.case_worker:
        if hasattr(os, "nice"):
            os.nice(10)
        request = json.loads(args.case_worker.read_text(encoding="utf-8"))
        row = run_case(load_program(), Path(request["poscar"]), Path(request["root"]), request["case_id"],
            request["smiles"], request["seed"], request["strategy"], request["budget"], case=request["case"])
        row["rss_scope"] = "fresh_worker_process_high_water_including_imports"
        row["worker_thread_limit"] = 2
        row["worker_nice"] = 10 if hasattr(os, "nice") else None
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
        return 0
    budgets = args.budgets or [args.budget]
    if any(b < 1 for b in budgets) or any(seed < 0 for seed in args.seeds):
        parser.error("budget 必须为正整数；seeds 必须为非负整数。")
    if args.preparation_worker is not None:
        if args.preparation_worker < 1:
            parser.error("位点数量必须为正整数。")
        print(json.dumps(measure_preparation(args.preparation_worker, args.budget), allow_nan=False))
        return 0
    if args.output is None:
        parser.error("请指定 --output。")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.preparation_sites:
        if any(n < 1 for n in args.preparation_sites):
            parser.error("位点数量必须为正整数。")
        rows = []
        for count in args.preparation_sites:
            completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--preparation-worker",
                str(count), "--budget", str(args.budget)], capture_output=True, text=True, encoding="utf-8", check=True)
            rows.append(json.loads(completed.stdout))
        (output / "preparation.json").write_text(json.dumps({"schema_version": "lazy-preparation-comparison-1",
            "results": rows}, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(rows, ensure_ascii=False), flush=True)
        return 0
    program = None if args.isolated else load_program()
    rows = []
    report = {"schema_version": "paired-smiles-search-comparison-3",
              "benchmark_tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "stable_checkpoint": "8e14e24", "raw_pose_budgets": budgets, "research_goal": args.research_goal,
              "strategies": args.strategies,
              "source": ("frozen independent slab recipes/files and SMILES; see case manifest" if args.suite or args.case_manifest else
                         "ASE ideal unrelaxed FCC(111) slabs; independently resolved SMILES"),
              "scope": "geometry, strict duplicate rate, observed pose labels and actual sampling cost",
              "DFT_reference_used": False, "DFT_basin_recall_measured": False,
              "ML_energy_ranking_measured": False,
              "comparability_rule": "same input, seed and raw-pose upper budget; report actual draws and failures separately",
              "results": rows}
    cases = [{"case_id": name, "metal": metal, "smiles": smiles, "split": "demonstration"}
             for name, metal, smiles in CASES]
    if args.suite:
        from adsorption_support.search_benchmark import materialize_suite, materialize_spatial_suite
        args.case_manifest = (materialize_spatial_suite(output / "frozen_inputs") if args.suite == "spatial6" else
                             materialize_suite(output / "frozen_inputs", suite=args.suite))
    if args.case_manifest:
        cases = json.loads(args.case_manifest.read_text(encoding="utf-8"))["cases"]
        report["case_manifest_sha256"] = hashlib.sha256(args.case_manifest.read_bytes()).hexdigest()
        if (len({c["case_id"] for c in cases}) != len(cases)
                or any(c.get("split") not in {"development", "holdout"} for c in cases)):
            parser.error("输入清单需要独立 case_id 及固定 development/holdout 划分。")
        report["source"] = "explicit frozen slab and SMILES manifest; preserve supplied split"
    for case in cases:
        case = {**case, "research_goal": args.research_goal}
        case_id, smiles = case["case_id"], case["smiles"]
        if not case_id or Path(case_id).name != case_id or case_id in {".", ".."}:
            parser.error("case_id 必须为单层目录名称。")
        directory = output / case_id
        directory.mkdir()
        if args.case_manifest:
            poscar = (args.case_manifest.parent / case["poscar"]).resolve()
            if case.get("slab_sha256") and hashlib.sha256(poscar.read_bytes()).hexdigest() != case["slab_sha256"]:
                raise ValueError("冻结基底输入散列不一致。")
        else:
            atoms = fcc111(case["metal"], size=(2, 2, 3), vacuum=8.)
            slab = AseAtomsAdaptor.get_structure(atoms)
            slab.add_site_property("selective_dynamics", [[False] * 3 if atom.tag == 3 else [True] * 3 for atom in atoms])
            poscar = directory / "POSCAR"
            Poscar(slab, sort_structure=False).write_file(poscar)
        for seed in args.seeds:
            for budget in budgets:
                for strategy in args.strategies:
                    if args.isolated:
                        request = directory / f"request-{strategy}-{seed}-{budget}.json"
                        request.write_text(json.dumps({"poscar": str(poscar), "root": str(directory),
                            "case_id": case_id, "smiles": smiles, "seed": seed, "strategy": strategy,
                            "budget": budget, "case": case}, ensure_ascii=False), encoding="utf-8")
                        start = time.perf_counter()
                        worker = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--case-worker", str(request)],
                            capture_output=True, text=True, encoding="utf-8",
                            env={**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
                        (request.with_suffix(".log")).write_text(worker.stderr, encoding="utf-8")
                        if worker.returncode:
                            raise RuntimeError(f"基准工作进程失败，详见 {request.with_suffix('.log')}")
                        row = json.loads(worker.stdout.splitlines()[-1])
                        row["worker_wall_seconds_including_imports"] = time.perf_counter() - start
                    else:
                        row = run_case(program, poscar, directory, case_id, smiles, seed, strategy, budget, case=case)
                    row["split"] = case["split"]
                    rows.append(row)
                    report["pairs"] = paired_summaries(rows, args.strategies)
                    (output / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                                      allow_nan=False), encoding="utf-8")
                    print(json.dumps({key: row.get(key) for key in (
                        "case_id", "seed", "strategy", "status", "actual_raw_poses", "geometric_pose_labels", "error")},
                        ensure_ascii=False), flush=True)
    return int(any(row["status"] == "failed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
