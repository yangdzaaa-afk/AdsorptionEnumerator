"""End-to-end contact motifs survive in-plane wrapping of a top-only alloy."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Poscar
import pytest


@pytest.fixture(scope="module")
def program():
    script = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("periodic_pairing_pipeline_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _alloy(shift):
    points = [[0.1 + 2.6 * ix, 0.1 + 2.6 * iy, 3.0] for iy in range(3) for ix in range(4)]
    species = ["Cu"] * len(points)
    species[0], species[3] = "Ni", "Ag"
    matrix = np.diag([10.4, 7.8, 20.0])
    coords = np.asarray(points) + np.asarray(shift)
    fractions = coords @ np.linalg.inv(matrix)
    fractions[:, :2] %= 1
    return Structure(Lattice(matrix), species, fractions,
                     site_properties={"selective_dynamics": [[False] * 3] * len(species)})


def _retained_contact_motifs(result):
    motifs = set()
    matching = []
    with Path(result["csv"]).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row.get("contact_pattern") != "cross_center":
            continue
        contacts = json.loads(row["expected_contacts"])
        if len(contacts) != 2:
            continue
        path = Path(result["output"]) / row["file"]
        structure = Poscar.from_file(path, check_for_potcar=False).structure
        center_symbols = []
        molecular_symbols = []
        actual_distances = []
        for edge in contacts:
            mi, si = int(edge["molecule_poscar_index"]) - 1, int(edge["surface_poscar_index"]) - 1
            molecular_symbols.append(structure[mi].specie.symbol)
            center_symbols.append(structure[si].specie.symbol)
            center = structure[si].coords + np.asarray(edge["image"]) @ structure.lattice.matrix
            actual_distances.append(float(np.linalg.norm(structure[mi].coords - center)))
        if set(center_symbols) != {"Ni", "Ag"} or molecular_symbols != ["O", "O"]:
            continue
        # Compare physical contact topology and actual output distances, not
        # merely candidate counts or global atom/image labels.
        motif = tuple(sorted((symbol, round(distance, 5)) for symbol, distance
                             in zip(center_symbols, actual_distances, strict=True)))
        motifs.add(motif)
        matching.append((path, contacts))
    return motifs, matching


@pytest.mark.parametrize("joint_backend", [False, True])
def test_top_only_ni_ag_cross_boundary_motif_survives_half_cell_translation(program, tmp_path, joint_backend):
    if joint_backend:
        pytest.importorskip("dscribe")
    options = {
        "conformers": 1, "anchors": "1,3", "azimuths": [0], "tilts": [0], "rolls": [0],
        "distance_scales": [1.0], "free_orientations": 0, "off_symmetry": 0,
        "max_denticity": 2, "budget_per_stratum": 24, "max_candidates": 5000,
        "surface_side": "top", "similarity_tol": 0,
    }
    results = []
    for label, shift in (("boundary", [0, 0, 0]), ("inside", [5.2, 0, 0])):
        poscar = tmp_path / f"POSCAR_{label}"
        Poscar(_alloy(shift)).write_file(poscar)
        results.append(program.generate(
            poscar, "CO2", tmp_path / label, site_types=["ontop"], offline=True,
            make_plot=False, options=options, log=lambda message: None,
            backend={"site_backends": ["native", "voronoi"], "selection_budget": 1} if joint_backend else None,
        ))
    for result in results:
        metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
        assert metadata["site_counts"] == {"ontop": 12}
    before, before_files = _retained_contact_motifs(results[0])
    after, after_files = _retained_contact_motifs(results[1])
    assert before_files, "Ni-Ag O/O motif across the periodic boundary must reach an actual POSCAR"
    assert after_files, "the same physical motif must survive moving it inside the cell"
    assert before == after
    # A boundary motif must retain a nonzero relative image. This verifies
    # actual lineage rather than a coincidental Ni/Ag pair elsewhere.
    assert any(contacts[0]["image"] != contacts[1]["image"] for _, contacts in before_files)
    assert all(edge["image"][2] == 0 for _, contacts in before_files + after_files for edge in contacts)
