"""Internal-coordinate preservation and explicit multidentate assignments."""

from itertools import islice

import numpy as np
from pymatgen.core import Lattice, Molecule, Structure
import pytest
from rdkit import Chem
from scipy.spatial.transform import Rotation

from adsorption_support.binding import _triple_poses, enumerate_binding_modes
from adsorption_support.flexible import fit_contact_torsions, rotatable_groups
from adsorption_support.geometry import SamplingOptions


def test_torsion_fit_improves_incompatible_rigid_span_and_preserves_bond_geometry():
    graph = Chem.MolFromSmiles("OCCO")
    coords = np.array([[0., 0, 2], [1., 0, 2], [1., 1., 2], [0., 1., 2]])
    slab = Structure(Lattice.cubic(20), ["Cu", "Cu"], [[-1., 0, 0], [3., 0, 0]], coords_are_cartesian=True)
    contacts = [{"molecule_index": i, "surface_index": j, "image": [0, 0, 0], "target_distance": 1.3}
                for i, j in [(0, 0), (3, 1)]]
    placed, fit = fit_contact_torsions(coords, graph, contacts, slab, [0, 0, 1], max_evaluations=200)
    assert fit["status"] == "improved"
    assert fit["max_contact_residual_after_A"] < fit["max_contact_residual_before_A"]
    assert rotatable_groups(graph)
    for bond in graph.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        assert np.linalg.norm(placed[a] - placed[b]) == pytest.approx(np.linalg.norm(coords[a] - coords[b]), abs=1e-9)
    # Replay the recorded internal operations and rigid transform exactly.
    replay = np.array(fit["input_coords"])
    for torsion in fit["torsions"]:
        a, b = torsion["bond"]
        axis = replay[b] - replay[a]
        axis /= np.linalg.norm(axis)
        matrix = Rotation.from_rotvec(np.deg2rad(torsion["change_degrees"]) * axis).as_matrix()
        selected = torsion["moving_atoms"]
        replay[selected] = (replay[selected] - replay[a]) @ matrix.T + replay[a]
    pivot = np.array(fit["pivot"])
    replay = (replay - pivot) @ Rotation.from_rotvec(fit["rigid_rotation_vector_radians"]).as_matrix().T + pivot + fit["translation_angstrom"]
    np.testing.assert_allclose(replay, placed, atol=1e-10)


def test_amide_and_ring_bonds_are_not_unrestricted_torsions():
    assert not rotatable_groups(Chem.MolFromSmiles("C1CCCCC1"))
    graph = Chem.MolFromSmiles("CC(=O)NC")
    assert not rotatable_groups(graph)


def test_three_anchor_two_plus_one_and_ordered_distinct_mappings():
    molecule = Molecule(["O", "N", "O"], [[-1, 0, 0], [0, 1, 0], [1, 0, 0]])
    atoms = [{"index": i, "image": [0, 0, 0], "element": symbol, "coordinate": np.array(point, dtype=float)}
             for i, (symbol, point) in enumerate([("Ni", [0, 0, 0]), ("Ag", [2, 0, 0]), ("Cu", [0, 2, 0])])]
    site = {"surface_atoms": atoms, "coordinate": np.array([0., 0., 0.]), "side": "top"}
    base = {"kind": "triple", "anchors": (0, 1, 2), "denticity": 3, "priority": 1}
    options = {"distance_scales": [1.]}
    poses = list(islice(_triple_poses(molecule, site, {**base, "requested_contact_pattern": "three_two_plus_one"}, options, np.array([0., 0., 1.])), 6))
    assert poses
    assert all(len({c["surface_index"] for c in p["contacts"]}) == 2 for p in poses)
    assert len({tuple(c["surface_index"] for c in p["contacts"]) for p in poses}) >= 3
    distinct = list(islice(_triple_poses(molecule, site, {**base, "requested_contact_pattern": "three_distinct_centers"}, options, np.array([0., 0., 1.])), 4))
    assert distinct and all(len({c["surface_index"] for c in p["contacts"]}) == 3 for p in distinct)
    for p in poses + distinct:
        assert len(p["contacts"]) == 3


def test_three_required_anchors_need_explicit_experimental_scope():
    options = SamplingOptions.from_dict({"experimental_multidentate": True, "max_denticity": 3,
                                        "binding_kinds": ["triple"], "required_anchor_indices": [1, 2, 3]})
    molecule = Molecule(["O", "N", "O"], [[-1, 0, 0], [0, 1, 0], [1, 0, 0]])
    modes = enumerate_binding_modes(molecule, max_denticity=options.max_denticity,
                                    binding_kinds=options.binding_kinds, required_anchor_indices=options.required_anchor_indices)
    assert len(modes) == 1 and modes[0]["kind"] == "triple"
