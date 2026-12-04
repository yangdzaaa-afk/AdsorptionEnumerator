"""Bounded backend matrix; temporary structures are removed after readback."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time

from ase.build import fcc100, fcc111, graphene
import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adsorption_support.task_store import atomic_json  # noqa: E402
from adsorption_support.provenance import source_hashes  # noqa: E402


def surfaces():
    for name, atoms in (("Cu111", fcc111("Cu", size=(2, 2, 3), vacuum=8)),
                        ("Cu100", fcc100("Cu", size=(2, 2, 3), vacuum=8)),
                        ("graphene", graphene(size=(2, 2, 1), vacuum=8))):
        slab = AseAtomsAdaptor.get_structure(atoms)
        slab.add_site_property("selective_dynamics", [[False] * 3] * len(slab))
        yield name, slab
    alloy = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=8))
    alloy.replace(len(alloy) - 1, "Ni")
    alloy.replace(len(alloy) - 2, "Ag")
    alloy.add_site_property("selective_dynamics", [[False] * 3] * len(alloy))
    yield "CuNiAg111", alloy
    coords = [[2.6*x, 2.6*y, z] for z in [3, 5, 7] for x in range(3) for y in range(3)
              if not (z == 7 and x == 0)]
    yield "synthetic_step", Structure(Lattice(np.diag([7.8, 7.8, 20])), ["Cu"] * len(coords), coords,
                                     coords_are_cartesian=True,
                                     site_properties={"selective_dynamics": [[False] * 3] * len(coords)})
    yield "synthetic_MgO", Structure(Lattice(np.diag([6, 6, 20])), ["Mg", "O"] * 8,
                                    [[x, y, z] for z in [3, 5] for x in [0, 1.5, 3, 4.5] for y in [0, 3]],
                                    coords_are_cartesian=True,
                                    site_properties={"selective_dynamics": [[False] * 3] * 16})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mace-python")
    parser.add_argument("--mace-model", type=Path)
    parser.add_argument("--mace-head", default="omat_pbe")
    parser.add_argument("--secondary-mace-model", type=Path)
    parser.add_argument("--secondary-mace-head")
    parser.add_argument("--d3", action="store_true")
    parser.add_argument("--surface-limit", type=int, default=6)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output already exists; choose a new audit record")
    spec = importlib.util.spec_from_file_location("backend_validation_program", ROOT / "adsorption-C.py")
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    audit = {"kind": "synthetic_backend_integration_not_DFT_validation", "cases": [],
             "DFT_basin_recall_measured": False, "temporary_structures_removed": False,
             "source_sha256": source_hashes(ROOT)}
    with tempfile.TemporaryDirectory(prefix="adsorption-backend-matrix-") as temporary:
        root = Path(temporary)
        for surface_name, slab in list(surfaces())[:args.surface_limit]:
            for molecule in ("name:CO", "name:CO2", "smiles:CO", "smiles:N", "smiles:c1ccccc1", "smiles:OCCO"):
                start = time.perf_counter()
                row = {"surface": surface_name, "molecule": molecule, "atom_count": len(slab)}
                case = root / f"case_{len(audit['cases']):03d}"
                case.mkdir()
                poscar = case / "表面结构"
                Poscar(slab).write_file(poscar)
                backend = {"selection_budget": 3, "relaxation_budget": 2, "descriptor_budget": 120}
                if args.mace_model and surface_name == "Cu111" and molecule in {"name:CO", "name:CO2", "smiles:CO"}:
                    backend.update(models=[{"kind": "mace", "path": str(args.mace_model.resolve()),
                                            "python": args.mace_python or sys.executable, "head": args.mace_head}],
                                   relaxation={"max_steps": 3, "fmax": .1, "maxstep": .1})
                    if args.d3:
                        backend["models"][0]["dispersion"] = {"functional": "pbe"}
                    if args.secondary_mace_model:
                        secondary = {"kind": "mace", "path": str(args.secondary_mace_model.resolve()),
                                     "python": args.mace_python or sys.executable}
                        if args.secondary_mace_head:
                            secondary["head"] = args.secondary_mace_head
                        if args.d3:
                            secondary["dispersion"] = {"functional": "pbe"}
                        backend["models"].append(secondary)
                try:
                    result = program.generate(poscar, molecule, case / "output", offline=True, make_plot=False,
                                              log=lambda _: None, backend=backend,
                                              options={"conformers": 1, "off_symmetry": 1,
                                                       "budget_per_stratum": 2, "max_candidates": 3000,
                                                       "distance_scales": [1.], "free_orientations": 1})
                    info = result.get("backend", {})
                    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
                    row.update(status=info.get("status", result["stats"]["status"]),
                               stats=result["stats"], site_counts=metadata["site_counts"],
                               site_backends=metadata["site_backends"],
                               recommended=len(info.get("recommended", [])),
                               pre_relaxation_statuses=dict(Counter(r["status"] for r in info.get("candidates", []))),
                               counts=info.get("counts"), adaptive_rounds=info.get("adaptive_rounds"),
                               model_agreement=info.get("model_agreement"),
                               models=info.get("models", []), error=info.get("error"))
                    for name, digest in info.get("input_candidate_sha256", {}).items():
                        assert hashlib.sha256((Path(result["output"]) / name).read_bytes()).hexdigest() == digest
                    if info.get("manifest"):
                        directory = Path(info["manifest"]).parent
                        for item in info["recommended"]:
                            written = Poscar.from_file(directory / item["file"], check_for_potcar=False).structure
                            assert len(written) == len(slab) + metadata["adsorbate_atom_count"]
                            fixed = [i - 1 for i in metadata["substrate_poscar_indices"]]
                            distances = slab.lattice.get_all_distances(written.frac_coords[fixed], slab.frac_coords)
                            assert np.max(np.diag(distances)) < 1e-7
                            assert not any(any(written.site_properties["selective_dynamics"][i]) for i in fixed)
                        row["poscar_readback"] = "passed"
                except Exception as error:
                    row.update(status="failed", error=f"{type(error).__name__}: {error}")
                row["seconds"] = round(time.perf_counter() - start, 3)
                audit["cases"].append(row)
                atomic_json(args.output, audit)
                print(f"{surface_name} {molecule}: {row['status']} ({row['seconds']} s)", flush=True)
    audit["temporary_structures_removed"] = True
    audit["summary"] = dict(Counter(row["status"] for row in audit["cases"]))
    atomic_json(args.output, audit)
    return int(any(row["status"] not in {"completed", "no_valid_candidates"} for row in audit["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
