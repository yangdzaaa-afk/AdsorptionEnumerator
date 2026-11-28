"""Finite CIF components must be unwrapped by atom-image bond connectivity."""

from ase import Atoms
from ase.build import molecule as ase_molecule
from ase.io import write
import numpy as np
import pytest

from adsorption_support.molecule_io import inspect_molecular_cif, read_molecular_cif


def _cif(tmp_path, atoms, name="molecule.cif"):
    path = tmp_path / name
    write(path, atoms, format="cif")
    return path


def test_h2_across_boundary_is_point_seventy_four_not_nine_point_two_six(tmp_path):
    atoms = Atoms("H2", scaled_positions=[[.037, .5, .5], [.963, .5, .5]], cell=[10, 10, 10], pbc=True)
    assert atoms.get_distance(0, 1) == pytest.approx(9.26)
    molecule = read_molecular_cif(_cif(tmp_path, atoms))
    assert molecule.get_distance(0, 1) == pytest.approx(.74)
    assert molecule.properties["molecular_cif"]["image_offsets"] == [[0, 0, 0], [-1, 0, 0]]


def test_triclinic_molecule_unwraps_all_three_boundaries(tmp_path):
    atoms = Atoms("H2", scaled_positions=[[.98, .98, .98], [.02, .02, .01]], cell=[[8, 0, 0], [2, 9, 0], [1, 2, 10]], pbc=True)
    molecule = read_molecular_cif(_cif(tmp_path, atoms))
    assert molecule.get_distance(0, 1) == pytest.approx(atoms.get_distance(0, 1, mic=True), abs=1e-8)
    assert all(value != 0 for value in molecule.properties["molecular_cif"]["image_offsets"][1])


def test_bond_cycle_in_a_boundary_crossing_ring_is_finite(tmp_path):
    atoms = ase_molecule("C6H6")
    atoms.set_cell([10, 10, 10])
    atoms.pbc = True
    atoms.positions += [9.8, 5, 5]
    reference_distances = atoms.get_all_distances()
    reference_symbols = atoms.get_chemical_symbols()
    atoms.wrap()
    molecule = read_molecular_cif(_cif(tmp_path, atoms))
    # The CIF parser may regroup species; compare all distances by element pair.
    parsed_symbols = [site.specie.symbol for site in molecule]
    for pair in (("C", "C"), ("H", "H"), ("C", "H")):
        original = [reference_distances[i, j] for i in range(len(atoms)) for j in range(i + 1, len(atoms)) if tuple(sorted((reference_symbols[i], reference_symbols[j]))) == pair]
        parsed = [molecule.get_distance(i, j) for i in range(len(molecule)) for j in range(i + 1, len(molecule)) if tuple(sorted((parsed_symbols[i], parsed_symbols[j]))) == pair]
        np.testing.assert_allclose(sorted(parsed), sorted(original), atol=1e-7)
    assert molecule.properties["molecular_cif"]["components"][0]["finite"] is True


def test_multiple_identical_molecules_require_explicit_component(tmp_path):
    atoms = Atoms("H4", positions=[[1, 1, 1], [1.74, 1, 1], [6, 6, 6], [6.74, 6, 6]], cell=[12, 12, 12], pbc=True)
    path = _cif(tmp_path, atoms)
    with pytest.raises(ValueError, match="component=1.*component=2"):
        read_molecular_cif(path)
    choices = inspect_molecular_cif(path)
    assert [(item["component"], item["formula"], item["atom_count"], item["finite"]) for item in choices] == [(1, "H2", 2, True), (2, "H2", 2, True)]
    selected = read_molecular_cif(path, component=2)
    assert selected.get_distance(0, 1) == pytest.approx(.74)
    assert selected.properties["molecular_cif"]["component"] == 2


def test_periodic_bond_network_is_not_returned_as_an_isolated_molecule(tmp_path):
    atoms = Atoms("C", positions=[[0, 5, 5]], cell=[1.4, 10, 10], pbc=True)
    path = _cif(tmp_path, atoms)
    choices = inspect_molecular_cif(path)
    assert choices[0]["finite"] is False
    assert choices[0]["periodic_cycle_translations"]
    with pytest.raises(ValueError, match="无限周期成键网络"):
        read_molecular_cif(path)


@pytest.mark.parametrize("component", [0, -1, 3, 1.5, True, "bad"])
def test_invalid_component_does_not_select_arbitrarily(tmp_path, component):
    atoms = Atoms("H4", positions=[[1, 1, 1], [1.74, 1, 1], [6, 6, 6], [6.74, 6, 6]], cell=[12, 12, 12], pbc=True)
    with pytest.raises(ValueError, match="可用组分"):
        read_molecular_cif(_cif(tmp_path, atoms), component=component)
