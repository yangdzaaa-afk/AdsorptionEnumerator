import importlib.util
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Molecule, Structure
from pymatgen.io.vasp.inputs import Poscar
import pytest

from adsorption_support.conformers import build_conformers
from adsorption_support.geometry import SamplingOptions
from adsorption_support.identity import with_identity
from adsorption_support.screening import ContactScreen


@pytest.fixture(scope="module")
def program():
    path = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("adsorption_identity_batch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_named_oxygen_has_reference_triplet_even_after_cache(program, tmp_path):
    for _ in range(2):
        molecule, data = program.resolve("name:oxygen", tmp_path / "cache.json", offline=True, optimize=False)
        assert molecule.spin_multiplicity == 3
        assert data["identity"]["spin_multiplicity"] == 3
        assert "nist.gov" in data["identity"]["multiplicity_reference"]


def test_unknown_coordinate_state_does_not_inherit_pymatgen_default():
    molecule, data = with_identity(Molecule(["O", "O"], [[0, 0, 0], [0, 0, 1.21]]),
                                   {"source": "input.xyz"})
    assert molecule.spin_multiplicity == 1  # Geometry carrier, not an identity claim.
    assert data["identity"]["spin_multiplicity"] is None
    assert data["identity"]["molecular_charge"] is None


def test_explicit_electronic_state_keeps_graph_and_geometry_provenance(program, tmp_path):
    molecule, source = program.resolve("smiles:O=C=O", tmp_path / "cache.json", offline=True, optimize=False)
    molecule, source = with_identity(molecule, source, charge=-1, multiplicity=2)
    conformers, _ = build_conformers(molecule, source["smiles"], count=1, optimize=False)
    assert conformers[0].charge == -1
    assert conformers[0].spin_multiplicity == 2
    assert source["identity"]["graph_formal_charge"] == 0
    assert source["identity"]["graph_charge_differs_from_requested_state"]


def test_ambiguous_co_requires_explicit_species(program, tmp_path):
    with pytest.raises(program.InputError, match="name:CO"):
        program.resolve("CO", tmp_path / "cache.json", offline=True, optimize=False)
    molecule, source = program.resolve("smiles:CO", tmp_path / "cache.json", offline=True, optimize=False)
    assert program.formula(molecule) == "CH4O"
    assert source["identity"]["canonical_smiles"] == "CO"
    assert source["identity"]["hydrogen_count"] == 4
    carbon_monoxide, _ = program.resolve("name:CO", tmp_path / "cache.json", offline=True, optimize=False)
    assert program.formula(carbon_monoxide) == "CO"


@pytest.mark.parametrize("value,charge", [("OH⁻", -1), ("OH-", -1), ("name:OH−", -1), ("OH·", 0), ("·OH", 0)])
def test_exact_hydroxide_and_radical_labels(program, tmp_path, value, charge):
    from adsorption_support import drawing_chemistry as drawing
    assert drawing.inspect_drawing(drawing.drawing_from_source(value))["charge"] == charge
    assert drawing.inspect_drawing(drawing.drawing_from_clipboard(value))["charge"] == charge
    _, source = program.resolve(value, tmp_path / "cache.json", offline=True, optimize=False)
    assert source["identity"]["hydrogen_count"] == 1
    assert source["identity"]["molecular_charge"] == charge
    assert source["identity"]["spin_multiplicity"] is None


def test_charged_oxygen_does_not_inherit_neutral_triplet(program, tmp_path):
    mol, source = program.resolve("O₂", tmp_path / "cache.json", offline=True, optimize=False)
    _, edited = with_identity(mol, source, charge=-1)
    assert edited["identity"]["spin_multiplicity"] is None
    assert "multiplicity_reference" not in edited["identity"]


@pytest.mark.parametrize("value, formula, graph", [
    ("CO₂", "CO2", "O=C=O"), ("name:CO₂", "CO2", "O=C=O"),
    ("O₂", "O2", "O=O"), ("N₂", "N2", "N#N"), ("H₂O", "H2O", "O"),
    ("NH₃", "H3N", "N"), ("CH₄", "CH4", "C"), ("CH₃", "CH3", "[CH3]"), ("H₂", "H2", "[H][H]"),
])
def test_subscript_formula_keeps_the_complete_species(program, tmp_path, value, formula, graph):
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"v2:auto:CO₂": {"smiles": "CO"}}), encoding="utf-8")
    for _ in range(2):
        molecule, source = program.resolve(value, cache, offline=True, optimize=False)
        assert program.formula(molecule) == formula
        assert source["input"] == value and source["identity"]["canonical_smiles"] == graph
        if value == "O₂":
            assert source["identity"]["spin_multiplicity"] == 3


@pytest.mark.parametrize("value", [
    "O₂⁻", "O⁻", "CO₂⁺", "CO₉", "smiles:CO₂", "smiles:O −", "CO\nC", "CO 2", "smiles:CO |$C;O$| extra",
])
def test_partial_smiles_cannot_silently_change_identity(program, tmp_path, value):
    with pytest.raises(program.InputError):
        program.resolve(value, tmp_path / "cache.json", offline=True, optimize=False)


def test_explicit_smiles_keeps_charges_and_cxsmiles_annotations(program, tmp_path):
    for smiles, canonical in [("[OH-]", "[OH-]"), ("CO |$C;O$|", "CO"), ("C1CC1", "C1CC1")]:
        _, source = program.resolve("smiles:" + smiles, tmp_path / "cache.json", offline=True, optimize=False)
        assert source["smiles"] == smiles
        assert source["identity"]["canonical_smiles"] == canonical


def test_all_failed_repairs_are_evaluated_and_recorded():
    # Ni copies clear the nuclear overlap limit, C copies still collide.
    slab = Structure(Lattice(np.diag([.95, 6., 20.])), ["Ni"], [[0, 0, 5]], coords_are_cartesian=True)
    screen = ContactScreen(slab, SamplingOptions())
    pose = {"coords": np.array([[0., 0., 7.]]), "normal": [0, 0, 1], "contacts": [], "flags": []}
    variants = list(screen.variants(pose, ["C"]))
    assert len(variants) == 10
    assert variants[0]["repair"] is None
    assert all(variant["reason"] == "periodic_collision" for variant in variants)
    assert sum(bool(variant["repair"]) for variant in variants) == 9


def test_zero_valid_cli_returns_nonzero_and_records_all_work(program, tmp_path):
    path = tmp_path / "POSCAR"
    Poscar(Structure(Lattice(np.diag([.95, 6., 20.])), ["Ni"], [[0, 0, 5]], coords_are_cartesian=True)).write_file(path)
    code = program.cli(["--cli", "--poscar", str(path), "--adsorbate", "C", "--offline",
                        "--no-plot", "--no-opt", "--output-dir", str(tmp_path / "out"),
                        "--conformers", "1", "--site-types", "ontop", "--max-denticity", "1",
                        "--distance-scales", "1", "--off-symmetry", "0", "--free-orientations", "0",
                        "--budget-per-stratum", "1"])
    assert code == 3
    data = json.loads(next((tmp_path / "out").glob("*/metadata.json")).read_text(encoding="utf-8"))
    assert data["stats"]["status"] == "no_valid_candidates"
    assert data["stats"]["attempted"] == 10 * data["stats"]["sampled"]
    assert data["stats"]["repair_attempted"] == data["stats"]["repair_failed"] == 9 * data["stats"]["sampled"]
