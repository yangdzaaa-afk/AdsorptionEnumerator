"""Versioned geometry benchmark recipes; no deposited adsorbate geometries or DFT results."""

import json
from pathlib import Path

from ase import build
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar

from .provenance import file_identity


SUITE_VERSION = "independent-search-suite12-1"


def site_candidate_audit(sites, records):
    """Join actual candidate outcomes to reference sites; source counts overlap."""
    from collections import Counter
    from .site_backends import site_quality
    from .site_identity import topology_key
    by_site = {}
    for row in records:
        by_site.setdefault(row.get("reference_site_id"), []).append(row)
    def coverage(values):
        return {"sites": len(values),
                "topologies": len({topology_key(s) for s in values}),
                "environments": len({json.dumps(s.get("budget_group", s.get("environment")), sort_keys=True)
                                     for s in values if s.get("budget_group", s.get("environment")) is not None})}

    sources = sorted({source for site in sites for source in site["sources"]})
    result = {}
    for source in sources:
        pool = [s for s in sites if source in s["sources"]]
        exclusive = [s for s in pool if s["sources"] == [source]]
        def summary(values):
            poses = [r for s in values for r in by_site.get(s["site_id"], [])]
            visited = [s for s in values if s["site_id"] in by_site]
            matched = [s for s in visited if any(r.get("geometry_valid") and r.get("contact_status") == "contact_preserved"
                                                for r in by_site[s["site_id"]])]
            return {"sites": len(values), "visited_sites": len(visited),
                "coverage": {"proposed": coverage(values), "sampled": coverage(visited),
                             "target_preserved": coverage(matched)},
                "common_probe_contact_sites": sum(site_quality(s)["common_probe_contact_directions"] > 0 for s in values),
                "finite_range_only_sites": sum(site_quality(s)["finite_range_accessible_directions"] > 0
                    and site_quality(s)["verified_accessible_directions"] == 0 for s in values),
                "candidate_attempts_including_repairs": len(poses),
                "geometry_valid_attempts": sum(bool(r.get("geometry_valid")) for r in poses),
                "target_preserved_valid_attempts": sum(bool(r.get("geometry_valid"))
                    and r.get("contact_status") == "contact_preserved" for r in poses),
                "independent_outputs": sum(bool(r.get("file")) for r in poses)}
        result[source] = {"all_contributions": summary(pool), "exclusive_contributions": summary(exclusive)}
    topologies = Counter(repr(topology_key(s)) for s in sites)
    return {"version": "reference-site-candidate-quality-2", "sites": len(sites),
        "strict_equivalence_groups": len({s.get("exact_equivalence_id", s["site_id"]) for s in sites}),
        "same_topology_position_variants": sum(count-1 for count in topologies.values()),
        "by_source": result, "scope": "reference_site_attribution;source_counts_overlap;unvisited_are_unmeasured;no_DFT"}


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


def materialize_spatial_suite(directory):
    """Unrelaxed synthetic 3D/defect inputs with a frozen development/holdout split."""
    import numpy as np
    from ase.cluster import Icosahedron
    from ase.spacegroup import crystal
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=False)
    rutile = crystal(["Ti", "O"], basis=[(0, 0, 0), (.305, .305, 0)], spacegroup=136,
                     cellpar=[4.584, 4.584, 2.953, 90, 90, 90])
    oxide = build.surface(rutile, (1, 1, 0), 3, vacuum=10.).repeat((2, 2, 1))
    vacancy = oxide.copy()
    del vacancy[max((i for i, a in enumerate(vacancy) if a.symbol == "O"), key=lambda i: vacancy.positions[i, 2])]
    alloy = build.fcc111("Cu", size=(3, 3, 3), vacuum=10.)
    alloy[-1].symbol = "Ag"
    support = build.surface(build.bulk("MgO", "rocksalt", a=4.21), (1, 0, 0), 3, vacuum=10.).repeat((3, 3, 1))
    cluster = Icosahedron("Ag", 2)
    cluster.positions += np.array([.5, .5, 0.]) @ support.cell - cluster.positions.mean(axis=0)
    cluster.positions[:, 2] += support.positions[:, 2].max()+2.5-cluster.positions[:, 2].min()
    supported = support+cluster
    supported.center(vacuum=10., axis=2)
    particle = Icosahedron("Ag", 2)
    particle.center(vacuum=10.)
    recipes = [
        ("Pt211-step", build.fcc211("Pt", size=(3, 2, 3), vacuum=10.), "development", "slab"),
        ("CuAg111-alloy", alloy, "holdout", "slab"),
        ("rutile110", oxide, "development", "slab"),
        ("rutile110-O-vacancy", vacancy, "holdout", "slab"),
        ("Ag13-MgO-interface", supported, "holdout", "slab"),
        ("Ag13-isolated", particle, "development", "particle")]
    cases = []
    for name, atoms, split, mode in recipes:
        path = directory/f"POSCAR_{name}"
        Poscar(AseAtomsAdaptor.get_structure(atoms), sort_structure=False).write_file(path)
        cases.append({"case_id": name, "poscar": path.name, "slab_sha256": file_identity(path)["sha256"],
            "smiles": "NO", "split": split, "sampling": {"geometry_mode": mode, "max_denticity": 2,
                "conformers": 1, "distance_scales": [1.], "off_symmetry": 0},
            "site_types": ["ontop", "bridge", "hollow"],
            "site_backends": ["native", "spatial", "pymatgen", "acat", "autoadsorbate"],
            "reference_kind": "synthetic_unrelaxed_geometry;not_a_DFT_reference"})
    path = directory/"cases.json"
    path.write_text(json.dumps({"schema_version": "independent-spatial-suite6-1", "cases": cases,
        "holdout_use": "preserve_split;do_not_tune_on_holdout",
        "scope": "finite_site_coverage_and_complete_generation;not_DFT_stability_or_exhaustiveness"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    return path
