import numpy as np
from pymatgen.core import Lattice, Molecule, Structure
from rdkit import Chem

from adsorption_support.equivalence import ContactEquivalence


def slab():
    return Structure(Lattice(np.diag([10., 10., 20.])), ["Cu", "Zn"],
                     [[0, 0, 5], [2, 3, 5.1]], coords_are_cartesian=True)


def molecule(smiles):
    graph = Chem.AddHs(Chem.MolFromSmiles(smiles))
    return Molecule([a.GetSymbol() for a in graph.GetAtoms()],
                    np.arange(graph.GetNumAtoms() * 3).reshape(-1, 3) * .1,
                    properties={"source_molblock": Chem.MolToMolBlock(graph)})


def test_chemically_inequivalent_carbon_permutation_survives():
    mol = molecule("CCO")
    matcher = ContactEquivalence(slab(), mol)
    coords = mol.cart_coords + [1.3, 1.1, 9]
    assert matcher.match_or_add(coords) is None
    swapped = coords.copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    assert matcher.match_or_add(swapped) is None


def test_equivalent_terminal_oxygen_permutation_merges_with_mapping():
    mol = molecule("O=C=O")
    matcher = ContactEquivalence(slab(), mol)
    coords = np.array([[.14, .33, 9], [1.3, .33, 9], [2.46, .33, 9]])
    assert matcher.match_or_add(coords, file="first.vasp") is None
    match = matcher.match_or_add(coords[[2, 1, 0]])
    assert match["file"] == "first.vasp"
    assert match["permutation"] == [2, 1, 0]


def test_hydrogen_displacement_is_not_diluted_by_slab_size():
    mol = molecule("CO")
    matcher = ContactEquivalence(slab(), mol, tolerance=.05)
    coords = mol.cart_coords + [1, 1, 9]
    assert matcher.match_or_add(coords) is None
    moved = coords.copy()
    moved[-1, 2] += .2
    assert matcher.match_or_add(moved) is None


def test_approximate_groups_require_key_contact_consistency():
    mol = Molecule(["O"], [[1, 1, 9]])
    matcher = ContactEquivalence(slab(), mol, tolerance=.2, approximate=True)
    first = {"molecule_index": 0, "surface_index": 0, "image": [0, 0, 0], "contact_type": "chemical"}
    second = dict(first, surface_index=1)
    assert matcher.match_or_add(mol.cart_coords, [first]) is None
    assert matcher.match_or_add(mol.cart_coords + [.01, 0, 0], [second]) is None


def test_coordinate_duplicate_retains_different_partner_evidence():
    mol = Molecule(["O"], [[1, 1, 9]])
    matcher = ContactEquivalence(slab(), mol)
    edge = {"molecule_index":0, "surface_index":0, "image":[0, 0, 0]}
    assert matcher.match_or_add(mol.cart_coords, [edge], file="a") is None
    assert matcher.match_or_add(mol.cart_coords, [edge])["target_partners_match"]
    match = matcher.match_or_add(mol.cart_coords, [dict(edge, image=[1, 0, 0])])
    assert match["file"] == "a" and not match["target_partners_match"]
    assert len(matcher.entries) == 1


def test_contact_graph_preserves_relative_images_in_rectangular_cell():
    surface = Structure(Lattice(np.diag([4., 7., 20.])), ["Ni", "Ag"],
                        [[0, 0, 5], [1.2, 2.1, 4.8]], coords_are_cartesian=True)
    mol = Molecule(["O"], [[.4, .5, 7.]])
    matcher = ContactEquivalence(surface, mol, tolerance=.1, approximate=True)
    edge = {"molecule_index": 0, "surface_index": 0,
            "contact_type": "bridge", "contact_class": "chemical"}
    along_a = [dict(edge, image=[0, 0, 0]), dict(edge, image=[1, 0, 0])]
    along_b = [dict(edge, image=[0, 0, 0]), dict(edge, image=[0, 1, 0])]
    assert matcher.match_or_add(mol.cart_coords, along_a) is None
    assert matcher.match_or_add(mol.cart_coords + [.001, 0, 0], along_b) is None


def test_contact_graph_allows_one_coherent_lattice_shift():
    surface = slab()
    mol = Molecule(["O"], [[.4, .5, 7.]])
    matcher = ContactEquivalence(surface, mol, tolerance=.1, approximate=True)
    edge = {"molecule_index": 0, "surface_index": 0, "contact_type": "bridge"}
    old = [dict(edge, image=[0, 0, 0]), dict(edge, image=[1, 0, 0])]
    shifted = [dict(edge, image=[1, 0, 0]), dict(edge, image=[2, 0, 0])]
    assert matcher.match_or_add(mol.cart_coords, old, file="first.vasp") is None
    match = matcher.match_or_add(mol.cart_coords + surface.lattice.matrix[0], shifted)
    assert match is not None
    assert match["file"] == "first.vasp"


def test_incremental_index_matches_exhaustive_representative_lookup():
    mol = Molecule(["O"], [[.4, .5, 7.]])
    indexed = ContactEquivalence(slab(), mol, tolerance=.05)
    exhaustive = ContactEquivalence(slab(), mol, tolerance=.05)
    exhaustive._nearby = lambda fingerprint: iter(range(len(exhaustive.entries)))
    rng = np.random.default_rng(73)
    originals = rng.uniform([0, 0, 7], [10, 10, 12], (80, 3))
    for xyz in [*originals, *(originals[:30] + rng.normal(0, .005, (30, 3)))]:
        first, second = indexed.match_or_add([xyz]), exhaustive.match_or_add([xyz])
        assert (first is None) == (second is None)
        if first:
            assert first["index"] == second["index"]


def test_index_does_not_scan_all_representatives_for_new_height():
    matcher = ContactEquivalence(slab(), Molecule(["O"], [[0, 0, 7]]))
    for i in range(1000):
        assert matcher.match_or_add([[.4, .5, 7 + .01 * i]]) is None
    assert matcher.index_stats["fingerprints_checked"] < 100
    assert matcher.match_or_add([[.4, .5, 12.]]) is not None
