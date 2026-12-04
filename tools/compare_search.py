"""Compare both search policies on synthetic slabs and independent SMILES.

This is a small geometry/cost experiment, not a DFT basin-recall benchmark.
All actual inputs and candidates are retained in a new, explicitly named root.
"""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import subprocess
import tracemalloc

from ase.build import fcc111
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CASES = (("Cu111-water", "Cu", "O"), ("Cu111-carbon-dioxide", "Cu", "O=C=O"),
         ("Ag111-pyridine", "Ag", "n1ccccc1"))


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


def run_case(program, poscar, root, case_id, smiles, seed, strategy, budget):
    from adsorption_support.selection_groups import pose_summary
    from adsorption_support.reference_validation import independent_input_identity

    independent = independent_input_identity(poscar, smiles)
    row = {"case_id": case_id, "smiles": smiles, "seed": seed, "strategy": strategy,
           "raw_pose_budget": budget, "models_used": False,
           "input_sha256": independent["input_sha256"], "independent_input": independent}
    start, cpu = time.perf_counter(), time.process_time()
    options = {"search_strategy": "adaptive" if strategy in {"structural", "local"} else strategy,
               "novelty_policy": "structural" if strategy in {"structural", "local"} else "retention",
               "local_refinement": strategy == "local", "conformers": 1, "off_symmetry": 0,
               "max_denticity": 1, "binding_kinds": ["single", "free"],
               "distance_policy": "auto", "distance_scales": [1.],
               "budget_per_stratum": max(64, budget), "max_candidates": budget, "free_orientations": 16}
    row["options"] = options
    try:
        result = program.generate(poscar, "smiles:" + smiles, root / f"{strategy}-{seed}-{budget}",
            offline=True, optimize=False, make_plot=False, seed=seed, site_types=["ontop"], backend=None,
            options=options,
            log=lambda _: None)
        metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
        records = [json.loads(line) for line in Path(metadata["candidate_ledger"]).read_text(encoding="utf-8").splitlines()]
        retained = [record for record in records if record.get("file")]
        slab = Poscar.from_file(poscar, check_for_potcar=False).structure
        if result["files"]:
            first = Poscar.from_file(result["files"][0], check_for_potcar=False).structure
            symbols = [first[index - 1].specie.symbol for index in metadata["adsorbate_poscar_indices"]]
        else:
            symbols = []
        poses = Counter(pose_summary(record["coords"], slab, symbols, record["surface_side"])["label"]
                        for record in retained)
        contacts = Counter(record["binding_mode"] for record in retained)
        row.update(status=result["stats"]["status"], stats=result["stats"],
                   actual_raw_poses=result["stats"]["sampled"], geometric_pose_labels=dict(poses),
                   retained_binding_modes=dict(contacts),
                   sampled_strata=sum(bool(item["sampled"]) for item in metadata["sampling_coverage"]),
                   total_strata=len(metadata["sampling_coverage"]),
                   adaptive_search=metadata.get("adaptive_search"),
                   structural_novelty=metadata.get("structural_novelty"),
                   local_refinement=metadata.get("local_refinement"),
                   search_preparation=metadata.get("search_preparation"),
                   scientific_version=metadata["scientific_defaults_version"], output=result["output"],
                   source_sha256=metadata["software"]["source_sha256"])
    except (OSError, ValueError) as error:
        row.update(status="failed", error=str(error))
    row["wall_seconds"] = time.perf_counter() - start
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
    parser.add_argument("--strategies", nargs="+", choices=("stratified", "adaptive", "structural", "local"),
                        default=["stratified", "adaptive"])
    parser.add_argument("--case-manifest", type=Path, help="固定 case_id/poscar/smiles/split 的独立输入清单")
    parser.add_argument("--preparation-sites", type=int, nargs="+", help="独立进程中检查位点准备；例如 25 100 400")
    parser.add_argument("--preparation-worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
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
    program = load_program()
    rows = []
    report = {"schema_version": "paired-smiles-search-comparison-2",
              "stable_checkpoint": "73242ea", "raw_pose_budgets": budgets,
              "strategies": args.strategies,
              "source": "ASE ideal unrelaxed FCC(111) slabs; independently resolved SMILES",
              "scope": "geometry, strict duplicate rate, observed pose labels and actual sampling cost",
              "DFT_reference_used": False, "DFT_basin_recall_measured": False,
              "ML_energy_ranking_measured": False,
              "comparability_rule": "same input, seed and raw-pose upper budget; report actual draws and failures separately",
              "results": rows}
    cases = [{"case_id": name, "metal": metal, "smiles": smiles, "split": "demonstration"}
             for name, metal, smiles in CASES]
    if args.case_manifest:
        cases = json.loads(args.case_manifest.read_text(encoding="utf-8"))["cases"]
        report["case_manifest_sha256"] = hashlib.sha256(args.case_manifest.read_bytes()).hexdigest()
        if (len({c["case_id"] for c in cases}) != len(cases)
                or any(c.get("split") not in {"development", "holdout"} for c in cases)):
            parser.error("输入清单需要独立 case_id 及固定 development/holdout 划分。")
        report["source"] = "explicit frozen slab and SMILES manifest; preserve supplied split"
    for case in cases:
        case_id, smiles = case["case_id"], case["smiles"]
        if not case_id or Path(case_id).name != case_id or case_id in {".", ".."}:
            parser.error("case_id 必须为单层目录名称。")
        directory = output / case_id
        directory.mkdir()
        if args.case_manifest:
            poscar = (args.case_manifest.parent / case["poscar"]).resolve()
        else:
            atoms = fcc111(case["metal"], size=(2, 2, 3), vacuum=8.)
            slab = AseAtomsAdaptor.get_structure(atoms)
            slab.add_site_property("selective_dynamics", [[False] * 3 if atom.tag == 3 else [True] * 3 for atom in atoms])
            poscar = directory / "POSCAR"
            Poscar(slab, sort_structure=False).write_file(poscar)
        for seed in args.seeds:
            for budget in budgets:
                for strategy in args.strategies:
                    row = run_case(program, poscar, directory, case_id, smiles, seed, strategy, budget)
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
