"""Fixed-slab POSCAR templates preserve immutable rows and atom roles."""

import hashlib

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Poscar
import pytest

from adsorption_support.poscar_writer import CandidatePoscarWriter


def substrate(selective=True):
    properties = {}
    if selective:
        properties["selective_dynamics"] = [
            [False, False, False], [True, False, True],
            [True, True, True], [False, True, False],
        ]
    return Structure(
        Lattice([[5.1, 0, 0], [1.7, 4.8, 0], [.4, -.2, 20]]),
        ["Cu", "O", "Cu", "O"],
        [[.1, .2, .15], [.5, .4, .22], [.75, .7, .3], [.2, .8, .33]],
        site_properties=properties,
    )


def grouped_order(slab, symbols):
    elements = list(dict.fromkeys([site.specie.symbol for site in slab] + symbols))
    all_symbols = [site.specie.symbol for site in slab] + symbols
    return sorted(range(len(all_symbols)), key=lambda index: elements.index(all_symbols[index]))


def reference_write(slab, symbols, order, coords, comment, path):
    combined = slab.copy()
    for symbol, coordinate in zip(symbols, coords, strict=True):
        properties = ({"selective_dynamics": [True] * 3}
                      if "selective_dynamics" in slab.site_properties else None)
        combined.append(symbol, coordinate, coords_are_cartesian=True, properties=properties)
    grouped = Structure.from_sites([combined[index] for index in order], to_unit_cell=False)
    Poscar(grouped, comment=comment).write_file(path)


def coordinate_start(lines):
    return next(index + 1 for index, line in enumerate(lines)
                if index >= 7 and line.strip().casefold() == "direct")


@pytest.mark.parametrize("selective", [True, False])
def test_cached_writer_matches_pymatgen_and_preserves_raw_substrate_rows(tmp_path, selective):
    slab = substrate(selective)
    symbols = ["O", "C", "O"]
    order = grouped_order(slab, symbols)
    comment = "CO2 fixed-slab candidate; standard pymatgen header"
    writer = CandidatePoscarWriter(slab, symbols, order, comment)
    base = np.array([[-.6, 1, 7], [.56, 1, 7], [1.72, 1, 7]])
    first_lines = None
    for index, coords in enumerate([base, base + [8, -2, 3], base + [-4, 6, -1]]):
        actual, expected = tmp_path / f"actual_{index}.vasp", tmp_path / f"reference_{index}.vasp"
        digest = writer.write(actual, coords)
        reference_write(slab, symbols, order, coords, comment, expected)
        actual_bytes = actual.read_bytes()
        # pymatgen's text writer uses the platform newline. Our portable
        # provenance contract fixes UTF-8/LF while preserving every other byte.
        assert actual_bytes == expected.read_bytes().replace(b"\r\n", b"\n")
        assert b"\r" not in actual_bytes
        assert digest == hashlib.sha256(actual_bytes).hexdigest()
        lines = actual.read_text(encoding="utf-8").splitlines()
        start = coordinate_start(lines)
        if first_lines is None:
            first_lines = lines
        assert lines[:start] == first_lines[:start]
        for output_index, source_index in enumerate(order):
            if source_index < len(slab):
                assert lines[start + output_index] == first_lines[start + output_index]
        parsed = Poscar.from_file(actual, check_for_potcar=False)
        adsorbate_rows = [order.index(len(slab) + index) for index in range(len(symbols))]
        substrate_rows = [order.index(index) for index in range(len(slab))]
        np.testing.assert_allclose(parsed.structure.cart_coords[adsorbate_rows], coords, atol=1e-12)
        np.testing.assert_allclose(parsed.structure.cart_coords[substrate_rows], slab.cart_coords, atol=1e-12)
        assert parsed.site_symbols == ["Cu", "O", "C"]
        assert parsed.natoms == [2, 4, 1]
        if selective:
            np.testing.assert_array_equal(
                np.array(parsed.selective_dynamics)[substrate_rows],
                slab.site_properties["selective_dynamics"],
            )
            assert np.all(np.array(parsed.selective_dynamics)[adsorbate_rows])
        else:
            assert parsed.selective_dynamics is None


def test_later_candidates_only_replace_adsorbate_rows_without_structure_rebuild(tmp_path, monkeypatch):
    slab, symbols = substrate(), ["C"]
    writer = CandidatePoscarWriter(slab, symbols, grouped_order(slab, symbols), "fixed")
    writer.write(tmp_path / "first.vasp", [[1, 2, 8]])

    def forbidden(*args, **kwargs):
        raise AssertionError("Structure/POSCAR template was rebuilt for a later candidate")

    monkeypatch.setattr(Structure, "from_sites", forbidden)
    monkeypatch.setattr(Structure, "copy", forbidden)
    monkeypatch.setattr(Poscar, "get_str", forbidden)
    writer.write(tmp_path / "second.vasp", [[2, 3, 9]])
    assert (tmp_path / "second.vasp").stat().st_size > 0


def test_writer_snapshots_substrate_and_retains_unwrapped_molecular_coordinates(tmp_path):
    slab = substrate()
    original = slab.copy()
    symbols = ["O", "C", "O"]
    order = grouped_order(slab, symbols)
    writer = CandidatePoscarWriter(slab, symbols, order, "no wrapping")
    slab.translate_sites([0], [2, 0, 0], frac_coords=False)
    fractions = np.array([[-.3, .5, 1.1], [-.1, .5, 1.1], [.1, .5, 1.1]])
    coords = fractions @ original.lattice.matrix
    path = tmp_path / "outside_cell.vasp"
    writer.write(path, coords)
    parsed = Poscar.from_file(path, check_for_potcar=False).structure
    adsorbate_rows = [order.index(len(original) + index) for index in range(3)]
    np.testing.assert_allclose(parsed.frac_coords[adsorbate_rows], fractions, atol=1e-12)
    np.testing.assert_allclose(parsed.cart_coords[order.index(0)], original[0].coords, atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.norm(parsed.cart_coords[adsorbate_rows[1]] - parsed.cart_coords[adsorbate_rows[0]]),
        np.linalg.norm(coords[1] - coords[0]), atol=1e-12,
    )


def test_left_handed_lattice_keeps_physical_positions_when_header_is_normalized(tmp_path):
    slab = Structure(
        Lattice([[5, 0, 0], [1, 5, 0], [0, 0, -20]]),
        ["Cu"], [[1, 2, 3]], coords_are_cartesian=True,
        site_properties={"selective_dynamics": [[False, True, False]]},
    )
    writer = CandidatePoscarWriter(slab, ["O"], [0, 1], "left handed input")
    path = tmp_path / "POSCAR"
    writer.write(path, [[2, 3, 7]])
    parsed = Poscar.from_file(path, check_for_potcar=False)
    assert np.linalg.det(parsed.structure.lattice.matrix) > 0
    np.testing.assert_allclose(parsed.structure.cart_coords, [[1, 2, 3], [2, 3, 7]], atol=1e-12)
    np.testing.assert_array_equal(parsed.selective_dynamics, [[False, True, False], [True] * 3])


@pytest.mark.parametrize("handedness", [1, -1])
@pytest.mark.parametrize("selective", [True, False])
def test_ase_reads_preserved_positions_constraints_and_periodic_contacts(
    tmp_path, handedness, selective,
):
    from ase import Atoms
    from ase.constraints import FixAtoms, FixScaled
    from ase.io import read

    matrix = np.array([[5, 0, 0], [1.4, 4.8, 0], [.3, -.2, 20.]])
    matrix[2] *= handedness
    substrate_coords = np.array([[.25, 2.4, 4], [2, 2, 3]])
    properties = ({"selective_dynamics": [[False, True, False], [False] * 3]}
                  if selective else {})
    slab = Structure(
        Lattice(matrix), ["Cu", "O"], substrate_coords,
        coords_are_cartesian=True, site_properties=properties,
    )
    symbols = ["O", "C", "O"]
    order = grouped_order(slab, symbols)
    # The contacting O is one complete a vector outside the substrate image.
    # Its actual minimum-image substrate contact is 2 Å, not sqrt(29) Å.
    coords = np.array([[5.25, 2.4, 6], [5.25, 2.4, 7.16], [5.25, 2.4, 8.32]])
    path = tmp_path / "POSCAR"
    CandidatePoscarWriter(slab, symbols, order, "periodic contact").write(path, coords)
    atoms = read(path, format="vasp")
    expected_coords = np.vstack((substrate_coords, coords))[order]
    expected_symbols = np.array(["Cu", "O", *symbols])[order].tolist()
    reference = Atoms(expected_symbols, positions=expected_coords, cell=matrix, pbc=True)

    assert atoms.get_chemical_symbols() == expected_symbols
    np.testing.assert_allclose(atoms.positions, expected_coords, atol=1e-12)
    np.testing.assert_allclose(
        atoms.get_all_distances(mic=True), reference.get_all_distances(mic=True),
        atol=1e-12,
    )
    contact = atoms.get_distance(order.index(0), order.index(len(slab)), mic=True)
    assert contact == pytest.approx(2., abs=1e-12)
    bond = atoms.get_distance(order.index(len(slab)), order.index(len(slab) + 1), mic=False)
    assert bond == pytest.approx(1.16, abs=1e-12)

    frozen = np.zeros((len(atoms), 3), dtype=bool)
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            frozen[constraint.get_indices()] = True
        elif isinstance(constraint, FixScaled):
            frozen[constraint.get_indices()] = constraint.mask
        else:
            pytest.fail(f"Unexpected VASP constraint: {constraint}")
    expected_frozen = np.zeros_like(frozen)
    if selective:
        expected_frozen[order.index(0)] = [True, False, True]
        expected_frozen[order.index(1)] = True
    np.testing.assert_array_equal(frozen, expected_frozen)


def test_compressed_poscar_uses_same_template_writer(tmp_path):
    slab = substrate()
    writer = CandidatePoscarWriter(slab, ["C"], [0, 1, 2, 3, 4], "compressed")
    path = tmp_path / "POSCAR.gz"
    writer.write(path, [[1, 2, 9]])
    assert path.read_bytes()[:2] == b"\x1f\x8b"
    parsed = Poscar.from_file(path, check_for_potcar=False)
    np.testing.assert_allclose(parsed.structure[-1].coords, [1, 2, 9], atol=1e-12)


@pytest.mark.parametrize("coords", [[], [1, 2, 3], [[1, 2]], [[1, 2, float("nan")]], [[1, 2, float("inf")]]])
def test_invalid_candidate_coordinates_do_not_create_file(tmp_path, coords):
    slab = substrate()
    writer = CandidatePoscarWriter(slab, ["C"], [0, 1, 2, 3, 4], "invalid")
    path = tmp_path / "bad.vasp"
    with pytest.raises(ValueError, match="Cartesian"):
        writer.write(path, coords)
    assert not path.exists()


@pytest.mark.parametrize("order", [[0], [0, 1, 2, 3, 3], [0, 1, 2, 3, 5], [0, 1, 2, 3, 4.0]])
def test_invalid_output_atom_order_is_rejected(order):
    with pytest.raises(ValueError, match="完整整数排列"):
        CandidatePoscarWriter(substrate(), ["C"], order, "invalid order")


def test_comment_is_not_allowed_to_add_hidden_header_lines():
    with pytest.raises(ValueError, match="单行"):
        CandidatePoscarWriter(substrate(), ["C"], [0, 1, 2, 3, 4], "bad\ncomment")
