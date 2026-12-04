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

from ase.build import fcc111
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CASES = (("Cu111-water", "Cu", "O"), ("Cu111-carbon-dioxide", "Cu", "O=C=O"),
         ("Ag111-pyridine", "Ag", "n1ccccc1"))


def load_program():
    spec = importlib.util.spec_from_file_location("search_comparison_program", ROOT / "adsorption-C.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_case(program, poscar, root, case_id, smiles, seed, strategy, budget):
    from adsorption_support.selection_groups import pose_summary

    row = {"case_id": case_id, "smiles": smiles, "seed": seed, "strategy": strategy,
           "raw_pose_budget": budget, "models_used": False}
    start = time.perf_counter()
    try:
        result = program.generate(poscar, "smiles:" + smiles, root / f"{strategy}-{seed}",
            offline=True, optimize=False, make_plot=False, seed=seed, site_types=["ontop"], backend=None,
            options={"search_strategy": strategy, "conformers": 1, "off_symmetry": 0,
                     "max_denticity": 1, "binding_kinds": ["single", "free"],
                     "distance_policy": "auto", "distance_scales": [1.],
                     "budget_per_stratum": 64, "max_candidates": budget, "free_orientations": 16},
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
                   scientific_version=metadata["scientific_defaults_version"], output=result["output"],
                   source_sha256=metadata["software"]["source_sha256"],
                   input_sha256=hashlib.sha256(poscar.read_bytes()).hexdigest())
    except (OSError, ValueError) as error:
        row.update(status="failed", error=str(error))
    row["wall_seconds"] = time.perf_counter() - start
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 41])
    parser.add_argument("--strategies", nargs="+", choices=("stratified", "adaptive"),
                        default=["stratified", "adaptive"])
    args = parser.parse_args(argv)
    if args.budget < 1 or any(seed < 0 for seed in args.seeds):
        parser.error("budget 必须为正整数；seeds 必须为非负整数。")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    program = load_program()
    rows = []
    report = {"schema_version": "synthetic-smiles-search-comparison-1",
              "stable_checkpoint": "73242ea", "raw_pose_budget_per_run": args.budget,
              "strategies": args.strategies,
              "source": "ASE ideal unrelaxed FCC(111) slabs; independently resolved SMILES",
              "scope": "geometry, strict duplicate rate, observed pose labels and actual sampling cost",
              "DFT_reference_used": False, "DFT_basin_recall_measured": False,
              "ML_energy_ranking_measured": False,
              "comparability_rule": "same input, seed and raw-pose upper budget; report actual draws and failures separately",
              "results": rows}
    for case_id, metal, smiles in CASES:
        directory = output / case_id
        directory.mkdir()
        atoms = fcc111(metal, size=(2, 2, 3), vacuum=8.)
        slab = AseAtomsAdaptor.get_structure(atoms)
        slab.add_site_property("selective_dynamics", [[False] * 3 if atom.tag == 3 else [True] * 3 for atom in atoms])
        poscar = directory / "POSCAR"
        Poscar(slab, sort_structure=False).write_file(poscar)
        for seed in args.seeds:
            for strategy in args.strategies:
                row = run_case(program, poscar, directory, case_id, smiles, seed, strategy, args.budget)
                rows.append(row)
                (output / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                                  allow_nan=False), encoding="utf-8")
                print(json.dumps({key: row.get(key) for key in (
                    "case_id", "seed", "strategy", "status", "actual_raw_poses", "geometric_pose_labels", "error")},
                    ensure_ascii=False), flush=True)
    return int(any(row["status"] == "failed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
