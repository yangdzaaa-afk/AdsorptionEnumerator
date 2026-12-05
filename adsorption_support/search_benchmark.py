"""Versioned geometry benchmark recipes; no deposited adsorbate geometries or DFT results."""

import json
from pathlib import Path

from ase import build
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar

from .provenance import file_identity


SUITE_VERSION = "independent-search-suite12-1"
CASES = (
    ("Cu111-water", "fcc111", "Cu", "O", "development", {}),
    ("Cu100-carbon-monoxide", "fcc100", "Cu", "[C-]#[O+]", "holdout", {}),
    ("Ag111-pyridine", "fcc111", "Ag", "n1ccccc1", "development", {"binding_kinds": ["single", "ring", "free"]}),
    ("Pt111-carbon-dioxide", "fcc111", "Pt", "O=C=O", "development", {}),
    ("Cu110-formic-acid", "fcc110", "Cu", "O=CO", "holdout", {"max_denticity": 2}),
    ("Ag100-benzene", "fcc100", "Ag", "c1ccccc1", "development", {"binding_kinds": ["pi", "ring", "free"]}),
    ("Ni111-ethylene-glycol", "fcc111", "Ni", "OCCO", "development", {"max_denticity": 2, "conformers": 3, "joint_torsions": True}),
    ("CuAg111-ethylene-glycol", "alloy111", "Cu", "OCCO", "holdout", {"max_denticity": 2, "conformers": 3, "joint_torsions": True}),
    ("Pt111-glycine", "fcc111", "Pt", "NCC(=O)O", "development", {"max_denticity": 2, "conformers": 3, "joint_torsions": True}),
    ("Fe110-hydroxylamine", "bcc110", "Fe", "NO", "development", {"max_denticity": 2, "conformers": 2}),
    ("Ru0001-ammonia", "hcp0001", "Ru", "N", "holdout", {}),
    ("MgO100-water", "rocksalt100", "MgO", "O", "development", {}),
)
INTERNAL_CASES = (
    ("Cu100-CO", "fcc100", "Cu", "[C-]#[O+]", "development", {}),
    ("CuAg111-hydroxylamine", "alloy111", "Cu", "NO", "holdout", {"conformers": 3}),
    ("graphene-pyridine", "graphene", "C", "n1ccccc1", "development", {"binding_kinds": ["ring", "pi", "free"]}),
    ("MgO100-ethylene-glycol", "rocksalt100", "MgO", "OCCO", "development", {"conformers": 3, "max_denticity": 2, "joint_torsions": True}),
    ("hydroxylated-MgO-cyclohexanol", "hydroxylated_rocksalt100", "MgO", "OC1CCCCC1", "holdout", {"conformers": 4}),
    ("vacancy-Cu111-glycine", "vacancy111", "Cu", "NCC(=O)O", "holdout", {"conformers": 3, "max_denticity": 2, "joint_torsions": True}),
)


def materialize_suite(directory, suite="representative12"):
    """Create independent, ideal unrelaxed slabs and a frozen per-case manifest."""
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=False)
    cases = []
    if suite not in {"representative12", "internal6"}:
        raise ValueError("未知的冻结基准集合。")
    recipes = CASES if suite == "representative12" else INTERNAL_CASES
    for name, recipe, symbol, smiles, split, updates in recipes:
        if recipe in {"rocksalt100", "hydroxylated_rocksalt100"}:
            atoms = build.surface(build.bulk("MgO", "rocksalt", a=4.21), (1, 0, 0), 3, vacuum=10.)
            atoms = atoms.repeat((2, 2, 1))
            if recipe == "hydroxylated_rocksalt100":
                from ase import Atom
                oxygen = max((i for i, atom in enumerate(atoms) if atom.symbol == "O"), key=lambda i: atoms.positions[i, 2])
                atoms.append(Atom("H", position=atoms.positions[oxygen]+[0., 0., .98]))
        elif recipe == "graphene":
            atoms = build.graphene(size=(3, 3, 1), vacuum=10.)
        else:
            builder = getattr(build, "fcc111" if recipe in {"alloy111", "vacancy111"} else recipe)
            atoms = builder(symbol, size=(3, 3, 3), vacuum=10.)
            if recipe == "alloy111":
                upper = max(range(len(atoms)), key=lambda i: (atoms.positions[i, 2], i))
                atoms[upper].symbol = "Ag"
            if recipe == "vacancy111":
                del atoms[max(range(len(atoms)), key=lambda i: (atoms.positions[i, 2], i))]
        slab = AseAtomsAdaptor.get_structure(atoms)
        lowest = min(atoms.positions[:, 2])
        slab.add_site_property("selective_dynamics", [[False] * 3 if atom.position[2] <= lowest + .1
                                                     else [True] * 3 for atom in atoms])
        poscar = directory / f"POSCAR_{name}"
        Poscar(slab, sort_structure=False).write_file(poscar)
        sampling = {"conformers": 1, "max_denticity": 1, "off_symmetry": 0,
                    "distance_scales": [1.], "budget_per_stratum": 64, "free_orientations": 16,
                    "binding_kinds": ["single", "chelate_same_center", "cross_center", "free"],
                    "torsion_max_evaluations": 20, **updates}
        cases.append({"case_id": name, "poscar": poscar.name, "slab_sha256": file_identity(poscar)["sha256"],
                      "smiles": smiles, "split": split, "sampling": sampling,
                      "site_types": ["ontop", "bridge"], "repeat": [1, 1, 1], "optimize": False,
                      "recipe": {"builder": recipe, "symbol": symbol, "vacuum_A": 10.},
                      "reference_kind": "ideal_unrelaxed_slab_and_independent_SMILES;no_DFT_reference"})
    manifest = directory / "cases.json"
    manifest.write_text(json.dumps({"schema_version": SUITE_VERSION if suite == "representative12" else "independent-internal-suite6-1", "cases": cases,
        "scope": "frozen_geometry_and_resource_suite;no_DFT_or_ML_accuracy_claim",
        "holdout_use": "preserved_split;do_not_tune_parameters_from_holdout_results"},
        ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return manifest
