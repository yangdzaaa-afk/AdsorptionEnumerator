"""Offline, real POSCAR roundtrips on idealized multi-material slab fixtures.

This matrix checks program behaviour and intact geometry, not low-energy basins.
All outputs live under pytest's disposable base directory.
"""

import importlib.util
import json
from pathlib import Path
import socket

from ase import Atom
from ase.build import bulk, fcc111, fcc211, graphene, surface
import numpy as np
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar
import pytest
from rdkit import Chem
from scipy.spatial.distance import pdist


SURFACES = ("Cu111", "Pt111", "CuNiAg111", "Cu211", "MgO100", "hydroxylated_MgO100", "graphene")
MOLECULES = ("CO", "N", "[C-]#[O+]", "CC=O", "C[N+](=O)[O-]", "c1ccncc1",
             "C=C", "CC(=O)O", "[O-]C=O", "[CH3]", "O", "CC(=O)N")


def slab_fixture(name):
    if name == "Cu211":
        atoms = fcc211("Cu", size=(3, 2, 3), vacuum=8.)
    elif name == "graphene":
        atoms = graphene(size=(2, 2, 1), vacuum=8.)
    elif "MgO" in name:
        atoms = surface(bulk("MgO", "rocksalt", a=4.2, cubic=True), (1, 0, 0), 3, vacuum=8.)
        if name.startswith("hydroxylated"):
            top_oxygen = max((atom for atom in atoms if atom.symbol == "O"), key=lambda atom: atom.z)
            atoms.append(Atom("H", top_oxygen.position + [0., 0., .98]))
    else:
        atoms = fcc111("Pt" if name == "Pt111" else "Cu", size=(2, 2, 3), vacuum=8.)
        if name == "CuNiAg111":
            atoms[-1].symbol, atoms[-2].symbol = "Ni", "Ag"
    slab = AseAtomsAdaptor.get_structure(atoms)
    slab.add_site_property("selective_dynamics", [[index >= len(slab) // 2] * 3 for index in range(len(slab))])
    return slab


@pytest.fixture(scope="module")
def program():
    spec = importlib.util.spec_from_file_location("chon_matrix_program", Path(__file__).resolve().parents[2] / "adsorption-C.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", SURFACES)
@pytest.mark.parametrize("smiles", MOLECULES)
def test_offline_multi_surface_molecule_matrix_roundtrips_intact_poscars(program, tmp_path, monkeypatch, name, smiles):
    def forbidden(*args, **kwargs):
        raise AssertionError("offline generation attempted network access")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    slab = slab_fixture(name)
    poscar = tmp_path / "表面 输入"
    Poscar(slab).write_file(poscar)
    result = program.generate(poscar, "smiles:" + smiles, tmp_path / "results", offline=True,
                              optimize=False, make_plot=False, site_types=["ontop"], log=lambda _: None,
                              options={"chemistry_policy": "chon", "conformers": 1, "max_denticity": 1,
                                       "binding_kinds": ["single", "free"], "distance_scales": [1.],
                                       "azimuths": [0.], "tilts": [0.], "rolls": [0.],
                                       "off_symmetry": 0, "free_orientations": 1,
                                       "budget_per_stratum": 1, "max_candidates": 5000})
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    analysis = metadata["molecular_chemistry"]
    assert analysis["hard_filter_active"]
    assert metadata["surface_chemistry"]["energy_based_site_exclusions"] == 0
    assert result["files"], f"no useful candidate for {name} / {smiles}: {result['stats']}"
    reference = Chem.MolFromMolBlock(metadata["molecular_graph_molblock"], removeHs=False)
    reference_distances = pdist(reference.GetConformer().GetPositions())
    ledger = [json.loads(line) for line in Path(metadata["candidate_ledger"]).read_text(encoding="utf-8").splitlines()]
    retained = {row["file"]: row for row in ledger if row["file"]}
    ads_indices = np.array(metadata["adsorbate_poscar_indices"]) - 1
    base_indices = np.array(metadata["substrate_poscar_indices"]) - 1
    for filename in result["files"]:
        written = Poscar.from_file(filename, check_for_potcar=False).structure
        row = retained[Path(filename).name]
        for anchor in row["anchor_indices"] if row["binding_mode"] == "single" else []:
            assert (analysis["atoms"][anchor - 1]["sigma_eligible"] or
                    all(edge["contact_class"] == "hydrogen_bond" for edge in row["expected_contacts"]))
        np.testing.assert_allclose(pdist(written.cart_coords[ads_indices]), reference_distances, atol=2e-3)
        np.testing.assert_allclose(written.cart_coords[ads_indices], row["coords"], atol=1e-8)
        deltas = slab.lattice.get_all_distances(written.frac_coords[base_indices], slab.frac_coords)
        np.testing.assert_allclose(np.diag(deltas), 0., atol=1e-8)
        np.testing.assert_array_equal(np.array(written.site_properties["selective_dynamics"])[base_indices],
                                      slab.site_properties["selective_dynamics"])


def test_cli_is_offline_by_default_and_network_requires_explicit_opt_in(program):
    assert program.parser().parse_args(["--cli"]).offline is True
    assert program.parser().parse_args(["--cli", "--online"]).offline is False
    assert program.parser().parse_args(["--cli", "--chemistry-policy", "geometry"]).chemistry_policy == "geometry"


def test_terminal_input_runs_without_display_or_network(program, tmp_path, monkeypatch):
    poscar = tmp_path / "POSCAR"
    Poscar(slab_fixture("Cu111")).write_file(poscar)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("parameter CLI requested interactive input"))

    def forbidden(*args, **kwargs):
        raise AssertionError("interactive offline generation attempted network access")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    output = tmp_path / "terminal-results"
    code = program.cli(["--cli", "--adsorbate", "smiles:CO", "--poscar", str(poscar), "--output-dir", str(output),
                        "--no-opt", "--no-plot", "--conformers", "1", "--max-denticity", "1",
                        "--distance-scales", "1", "--off-symmetry", "0", "--budget-per-stratum", "1"])
    assert code == 0
    metadata = json.loads(next(output.glob("*/metadata.json")).read_text(encoding="utf-8"))
    assert metadata["effective_config"]["offline"] is True
    assert metadata["molecular_chemistry"]["policy"] == "chon"


@pytest.mark.parametrize("name", ["CuNiAg111", "MgO100", "graphene"])
@pytest.mark.parametrize("smiles", ["C=C", "c1ccncc1", "[O-]C=O", "NCCO"])
def test_cooperative_and_bidentate_modes_survive_chemical_selection(program, tmp_path, name, smiles):
    poscar = tmp_path / "POSCAR"
    Poscar(slab_fixture(name)).write_file(poscar)
    result = program.generate(poscar, "smiles:" + smiles, tmp_path / "result", offline=True,
                              optimize=False, make_plot=False, site_types=["ontop"], log=lambda _: None,
                              options={"conformers": 1, "distance_scales": [1.], "off_symmetry": 0,
                                       "azimuths": [0], "tilts": [0], "rolls": [0],
                                       "budget_per_stratum": 1, "max_candidates": 5000})
    meta = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    kinds = {mode["kind"] for mode in meta["binding_modes"]}
    assert "pair" in kinds
    if smiles == "c1ccncc1":
        assert "ring" in kinds
    if smiles == "C=C":
        assert "pi" in kinds
    assert result["files"]


@pytest.mark.parametrize("smiles", ["Cn1cccc1", "CC(=O)[O-]", "O=C1CCCCC1"])
def test_substitution_resonance_and_ring_counterexamples_in_public_pipeline(program, tmp_path, smiles):
    poscar = tmp_path / "POSCAR"
    Poscar(slab_fixture("Cu111")).write_file(poscar)
    result = program.generate(poscar, "smiles:" + smiles, tmp_path / "counterexample", offline=True,
                              optimize=False, make_plot=False, site_types=["ontop"], log=lambda _: None,
                              options={"conformers": 1, "max_denticity": 1, "distance_scales": [1.],
                                       "off_symmetry": 0, "azimuths": [0], "tilts": [0], "rolls": [0],
                                       "budget_per_stratum": 1, "max_candidates": 5000})
    meta = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert meta["molecular_chemistry"]["version"] == "chon-intact-1.1"
    assert meta["extreme_overlap_radius_fraction"] == .35
    atoms, modes = meta["molecular_chemistry"]["atoms"], meta["binding_modes"]
    if smiles == "Cn1cccc1":
        assert not atoms[1]["sigma_eligible"]
        assert not any(row["kind"] == "single" and row["anchors"] == [1] for row in modes)
    elif smiles == "CC(=O)[O-]":
        assert atoms[2]["priority"] == atoms[3]["priority"]
    else:
        ring = next(row for row in modes if row["kind"] == "ring")
        assert ring["interaction_type"] == "weak_face"
    assert result["files"]
    ledger = [json.loads(line) for line in Path(meta["candidate_ledger"]).read_text(encoding="utf-8").splitlines()]
    retained = {row["file"]: row for row in ledger if row["file"]}
    for filename in result["files"]:
        structure = Poscar.from_file(filename, check_for_potcar=False).structure
        indices = np.array(meta["adsorbate_poscar_indices"]) - 1
        np.testing.assert_allclose(structure.cart_coords[indices], retained[Path(filename).name]["coords"], atol=1e-8)
