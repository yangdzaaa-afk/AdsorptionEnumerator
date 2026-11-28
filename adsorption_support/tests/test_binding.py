"""External contact geometry stays explicit and preserves rigid molecules."""

from itertools import islice
from types import SimpleNamespace

import numpy as np
from pymatgen.core import Lattice, Molecule, Structure
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.distance import pdist

from adsorption_support.binding import (
    _angles,
    enumerate_binding_modes,
    iter_binding_poses,
    pose_streams,
    solve_contact_position,
)


def options(**updates):
    values = dict(distance_scales=(1.0,), azimuths=(0.0,), tilts=(0.0,), rolls=(0.0,),
                  free_orientations=4, max_denticity=2)
    values.update(updates)
    return SimpleNamespace(**values)


def atom(index, xyz, element="Cu", image=(0, 0, 0), target_distance=2.0):
    return {"index": index, "image": list(image), "coordinate": np.array(xyz, dtype=float),
            "element": element, "target_distance": target_distance}


def site(atoms, index=1, environment="terrace", normals=None):
    return {"site_type": "ontop" if len(atoms) == 1 else "bridge", "site_index": index,
            "coordinate": np.mean([a["coordinate"] for a in atoms], axis=0),
            "surface_atoms": atoms, "normals": normals or [np.array([0., 0., 1.])],
            "environment": environment}


def from_smiles(smiles):
    graph = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(graph, randomSeed=61453) == 0
    return Molecule([atom.GetSymbol() for atom in graph.GetAtoms()],
                    graph.GetConformer().GetPositions(), charge=Chem.GetFormalCharge(graph),
                    properties={"source_molblock": Chem.MolToMolBlock(graph)})


def test_bridge_pair_distance_is_not_the_normal_height():
    position, residual = solve_contact_position([[-1.3, 0, 0], [1.3, 0, 0]], [2, 2], [0, 0, 1])
    assert position[2] == pytest.approx(np.sqrt(4 - 1.3**2), abs=1e-7)
    assert position[2] == pytest.approx(1.519868415, abs=1e-7)
    assert residual < 1e-7
    np.testing.assert_allclose(np.linalg.norm(np.array([[-1.3, 0, 0], [1.3, 0, 0]]) - position, axis=1), 2, atol=1e-7)


def test_one_anchor_bridge_records_two_contacts_even_for_one_periodic_atom():
    molecule = Molecule(["O"], [[0, 0, 0]])
    bridge = site([atom(0, [-1.3, 0, 0]), atom(0, [1.3, 0, 0], image=(1, 0, 0))])
    mode = {"kind": "single", "anchors": (0,), "priority": 1, "denticity": 1}
    poses = list(iter_binding_poses(molecule, [bridge], [mode], options(), seed=1))
    assert len(poses) == 1
    pose = poses[0]
    assert pose["coords"][0, 2] == pytest.approx(1.519868415, abs=1e-7)
    assert len(pose["contacts"]) == 2
    assert {tuple(c["image"]) for c in pose["contacts"]} == {(0, 0, 0), (1, 0, 0)}
    assert {c["surface_index"] for c in pose["contacts"]} == {0}
    assert {c["contact_type"] for c in pose["contacts"]} == {"one_anchor_many_centers"}


def test_two_anchors_chelate_one_center_with_external_target_geometry():
    molecule = Molecule(["O", "C", "O"], [[-1.3, 0, 0], [0, 0.4, 0], [1.3, 0, 0]])
    mode = {"kind": "pair", "anchors": (0, 2), "priority": 1, "denticity": 2}
    poses = list(iter_binding_poses(molecule, [site([atom(4, [0, 0, 0])])], [mode],
                                    options(rolls=(0, 90, 180)), seed=2))
    assert len(poses) == 3
    for pose in poses:
        assert {c["surface_index"] for c in pose["contacts"]} == {4}
        assert {c["molecule_index"] for c in pose["contacts"]} == {0, 2}
        assert pose["mode"]["contact_pattern"] == "chelate_same_center"
        np.testing.assert_allclose(np.linalg.norm(pose["coords"][[0, 2]], axis=1), 2, atol=1e-7)
        np.testing.assert_allclose(pdist(pose["coords"]), pdist(molecule.cart_coords), atol=1e-9)
        assert pose["placement_score"] < 1e-7
    assert not np.allclose(poses[0]["coords"], poses[1]["coords"])


def test_cross_center_includes_non_nearest_surface_centers_within_external_reach():
    molecule = Molecule(["O", "C", "O"], [[-2, 0, 0], [0, 0.2, 0], [2, 0, 0]])
    sites = [site([atom(i, [x, 0, 0])], index=i + 1) for i, x in enumerate((0, 2.6, 5.2))]
    mode = {"kind": "pair", "anchors": (0, 2), "priority": 1, "denticity": 2}
    poses = list(iter_binding_poses(molecule, sites, [mode], options(), seed=3))
    candidates = [p for p in poses if [c["surface_index"] for c in p["contacts"]] == [0, 2]]
    assert candidates
    for pose in candidates:
        np.testing.assert_allclose(pdist(pose["coords"]), pdist(molecule.cart_coords), atol=1e-9)
        assert pose["mode"]["contact_pattern"] == "cross_center"
        assert pose["placement_score"] < 1e-6
        assert np.all(pose["coords"][[0, 2], 2] > 0)


def test_single_pair_pi_ring_and_free_modes_chemistry_ranks_without_deleting_atoms():
    carbon_dioxide = from_smiles("O=C=O")
    modes = enumerate_binding_modes(carbon_dioxide)
    assert {m["kind"] for m in modes} == {"single", "pair", "pi", "free"}
    assert {m["anchors"][0] for m in modes if m["kind"] == "single"} == {0, 1, 2}
    singles = {m["anchors"][0]: m["priority"] for m in modes if m["kind"] == "single"}
    assert singles[0] > singles[1]
    benzene = from_smiles("c1ccccc1")
    modes = enumerate_binding_modes(benzene)
    ring = [m for m in modes if m["kind"] == "ring"]
    assert len(ring) == 1 and len(ring[0]["anchors"]) == 6
    assert any(m["kind"] == "free" and not m["anchors"] for m in modes)
    with_h = enumerate_binding_modes(benzene, "all", max_denticity=1)
    assert len([m for m in with_h if m["kind"] == "single"]) == 12
    assert not any(m["kind"] in {"pair", "pi", "triple"} for m in with_h)


def test_atom_and_ideal_linear_molecule_do_not_repeat_axis_roll():
    slab_site = site([atom(0, [0, 0, 0])])
    dense = options(azimuths=(0, 90), tilts=(0, 90), rolls=(0, 90, 180, 270))
    atom_molecule = Molecule(["C"], [[0, 0, 0]])
    single = {"kind": "single", "anchors": (0,), "priority": 1, "denticity": 1}
    assert len(list(iter_binding_poses(atom_molecule, [slab_site], [single], dense))) == 1
    free = {"kind": "free", "anchors": (), "priority": 0.5, "denticity": 0}
    assert len(list(iter_binding_poses(atom_molecule, [slab_site], [free], dense))) == 1
    linear = Molecule(["O", "C", "O"], [[-1.16, 0, 0], [0, 0, 0], [1.16, 0, 0]])
    single = {**single, "anchors": (1,)}
    poses = list(iter_binding_poses(linear, [slab_site], [single], dense))
    assert len(poses) == 3
    assert all(p["roll"] == 0 for p in poses)


def test_free_orientations_are_reproducible_rigid_and_not_anchored():
    molecule = from_smiles("CCO")
    mode = {"kind": "free", "anchors": (), "priority": 0.5, "denticity": 0}
    surface_site = site([atom(0, [0, 0, 0])])
    first = list(iter_binding_poses(molecule, [surface_site], [mode], options(), seed=4))
    second = list(iter_binding_poses(molecule, [surface_site], [mode], options(), seed=4))
    assert len(first) == 4
    for a, b in zip(first, second, strict=True):
        assert a["contacts"] == []
        np.testing.assert_allclose(a["coords"], b["coords"])
        np.testing.assert_allclose(pdist(a["coords"]), pdist(molecule.cart_coords), atol=1e-9)
        assert np.min(a["coords"][:, 2]) > 0


def test_free_pose_uses_each_atoms_own_weak_clearance_instead_of_largest_radius():
    from ase.data import atomic_numbers, covalent_radii
    molecule = Molecule(["C", "H"], [[0, 0, 1.1], [0, 0, 0]])
    mode = {"kind": "free", "anchors": (), "priority": 1, "denticity": 0}
    surface_site = site([atom(0, [0, 0, 0])])
    surface_site["surface_atoms"][0].pop("target_distance")
    poses = list(iter_binding_poses(molecule, [surface_site], [mode], options(free_orientations=16), seed=9))
    targets = np.array([(covalent_radii[atomic_numbers[symbol]] + covalent_radii[29]) * 1.45
                        for symbol in ("C", "H")])
    for pose in poses:
        residuals = np.linalg.norm(pose["coords"], axis=1) - targets
        assert min(residuals) == pytest.approx(0., abs=1e-6)
        assert np.all(residuals >= -1e-6)


def test_pi_and_ring_face_modes_generate_rigid_geometry():
    for molecule in (from_smiles("O=C=O"), from_smiles("c1ccccc1")):
        modes = [m for m in enumerate_binding_modes(molecule) if m["kind"] in {"pi", "ring"}]
        poses = list(iter_binding_poses(molecule, [site([atom(0, [0, 0, 0])])], modes, options()))
        assert poses
        for pose in poses:
            np.testing.assert_allclose(pdist(pose["coords"]), pdist(molecule.cart_coords), atol=1e-9)
            assert pose["contacts"]
            assert "cooperative_face_prior" in pose["flags"]


def test_stream_strata_round_robin_sites_and_preserve_multiple_normals():
    molecule = Molecule(["C"], [[0, 0, 0]], properties={"conformer_id": 7})
    sites = [site([atom(i, [i * 3, 0, 0])], index=i + 1,
                  normals=[np.array([0, 0, 1]), np.array([0, 1, 0])]) for i in range(2)]
    mode = {"kind": "single", "anchors": (0,), "priority": 1, "denticity": 1}
    streams = pose_streams(molecule, sites, [mode], options(), seed=4)
    assert len(streams) == 2
    assert all(stream["key"][:4] == ("terrace", "single", (0,), 7) for stream in streams)
    assert all(stream["site_count"] == 2 for stream in streams)
    poses = [pose for stream in streams for pose in stream["generator"]]
    assert [p["site"]["site_index"] for p in poses] == [1, 2, 1, 2]
    assert len({tuple(p["normal"]) for p in poses}) == 2


def test_max_denticity_honored_at_generation_and_optional_triple_is_rigid():
    molecule = Molecule(["O", "N", "O"], [[-1, 0, 0], [0, 1, 0], [1, 0, 0]])
    modes = enumerate_binding_modes(molecule, max_denticity=3)
    triple = [m for m in modes if m["kind"] == "triple"]
    assert triple
    sites = [site([atom(0, [0, 0, 0])])]
    assert not list(iter_binding_poses(molecule, sites, triple, options(max_denticity=2)))
    poses = list(islice(iter_binding_poses(molecule, sites, triple, options(max_denticity=3)), 2))
    assert poses
    for pose in poses:
        assert len(pose["contacts"]) == 3
        np.testing.assert_allclose(pdist(pose["coords"]), pdist(molecule.cart_coords), atol=1e-9)


def test_infeasible_contact_prior_is_flagged_not_silently_claimed_exact():
    molecule = Molecule(["O", "O"], [[-3, 0, 0], [3, 0, 0]])
    mode = {"kind": "pair", "anchors": (0, 1), "priority": 1, "denticity": 2}
    poses = list(iter_binding_poses(molecule, [site([atom(0, [0, 0, 0])])], [mode], options()))
    assert poses
    assert poses[0]["placement_score"] >= 1
    assert "contact_prior_residual" in poses[0]["flags"]
    np.testing.assert_allclose(pdist(poses[0]["coords"]), [6])


def test_one_pose_per_stratum_covers_each_distance_approach_and_contact_pattern():
    molecule = Molecule(["O", "C", "O"], [[-1, 0, 0], [0, 0.3, 0], [1, 0, 0]])
    sites = [site([atom(i, [i * 3, 0, 0])], index=i + 1,
                  normals=[np.array([0, 0, 1]), np.array([0, 1, 0])]) for i in range(3)]
    for surface_site in sites:
        surface_site["normal_labels"] = ["top", "side"]
    mode = {"kind": "pair", "anchors": (0, 2), "priority": 1, "denticity": 2}
    configuration = options(distance_scales=(0.85, 1.0, 1.15))
    streams = pose_streams(molecule, sites, [mode], configuration, seed=5)
    assert len(streams) == 12
    first = [next(stream["generator"]) for stream in streams]
    observed = {(pose["approach_label"], pose["distance_scale"], pose["mode"]["contact_pattern"])
                for pose in first}
    assert observed == {(approach, scale, pattern) for approach in ("top", "side")
                        for scale in (0.85, 1.0, 1.15)
                        for pattern in ("chelate_same_center", "cross_center")}
    assert configuration.distance_scales == (0.85, 1.0, 1.15)
    assert "requested_contact_pattern" not in mode


def test_zero_free_orientations_has_no_empty_free_stratum_or_pose():
    molecule = Molecule(["O"], [[0, 0, 0]])
    mode = {"kind": "free", "anchors": (), "priority": 0.5, "denticity": 0}
    sites = [site([atom(0, [0, 0, 0])])]
    assert pose_streams(molecule, sites, [mode], options(free_orientations=0)) == []
    assert list(iter_binding_poses(molecule, sites, [mode], options(free_orientations=0))) == []


def test_hydrogen_bond_is_an_additional_explicit_hypothesis_not_a_chemical_filter():
    molecule = from_smiles("O")
    modes = enumerate_binding_modes(molecule, "all")
    hbonds = [mode for mode in modes if mode.get("interaction_type") == "hydrogen_bond"]
    chemical = [mode for mode in modes if mode["kind"] == "single" and "interaction_type" not in mode]
    assert len(hbonds) == 2
    assert {mode["anchors"][0] for mode in chemical} == {0, 1, 2}
    acceptor = atom(0, [0, 0, 0], element="O")
    acceptor.pop("target_distance")
    sites = [site([acceptor])]
    streams = pose_streams(molecule, sites, modes, options(max_denticity=1))
    assert len({stream["key"] for stream in streams}) == len(streams)
    poses = list(iter_binding_poses(molecule, sites, hbonds, options()))
    assert len(poses) == 2
    for pose in poses:
        contact = pose["contacts"][0]
        assert contact["contact_class"] == "hydrogen_bond"
        assert contact["target_distance"] == 1.9
        assert contact["interval"] == [1.6, 2.2]
        assert contact["donor_index"] == 0
        assert np.linalg.norm(pose["coords"][contact["molecule_index"]]) == pytest.approx(1.9)
    metal_sites = [site([atom(1, [0, 0, 0])])]
    assert pose_streams(molecule, metal_sites, hbonds, options()) == []
    assert not any(mode.get("interaction_type") == "hydrogen_bond"
                   for mode in enumerate_binding_modes(molecule, "heavy"))


def test_off_symmetry_single_anchor_stays_on_its_sampled_normal_ray():
    molecule = Molecule(["O"], [[0, 0, 0]])
    surface_site = site([atom(i, xyz) for i, xyz in enumerate(
        [[0, 0, 0], [2.6, 0, 0], [2.6, 2.6, 0], [0, 2.6, 0]])])
    surface_site.update(site_type="off_symmetry", coordinate=np.array([0.65, 0.9, 0.0]), flags=["area_sample"])
    mode = {"kind": "single", "anchors": (0,), "priority": 1, "denticity": 1}
    pose = next(iter_binding_poses(molecule, [surface_site], [mode], options()))
    np.testing.assert_allclose(pose["coords"][0, :2], [0.65, 0.9], atol=1e-10)
    assert pose["placement_score"] > 0
    assert "contact_prior_residual" in pose["flags"]


def test_first_twenty_four_angles_cover_nonpolar_azimuths_before_exhausting_rolls():
    configured = options(azimuths=(0, 90, 180, 270), tilts=(0, 45, 90, 135, 180),
                         rolls=(0, 90, 180, 270))
    first = list(islice(_angles(configured), 24))
    assert {azimuth for azimuth, tilt, _ in first if 0 < tilt < 180} == {0, 90, 180, 270}
    assert {tilt for _, tilt, _ in first} >= {0, 45, 90, 135, 180}
    poles = [(azimuth, tilt, roll) for azimuth, tilt, roll in _angles(configured) if tilt in (0, 180)]
    assert {azimuth for azimuth, _, _ in poles} == {0}


def test_ring_faces_both_sampled_by_proper_rotations_keep_internal_chirality():
    angles = np.arange(6) * np.pi / 3
    ring = np.column_stack([1.4 * np.cos(angles), 1.4 * np.sin(angles), np.zeros(6)])
    molecule = Molecule(["C"] * 6 + ["F", "H"], np.vstack((ring, [[1.4, 0, 1.2], [1.4, 0, -0.8]])))
    mode = {"kind": "ring", "anchors": tuple(range(6)), "priority": 1, "denticity": 1}
    sites = [site([atom(0, [0, 0, 0])])]
    streams = pose_streams(molecule, sites, [mode], options())
    assert {stream["key"][-1] for stream in streams} == {-1, 1}
    assert {next(stream["generator"])["mode"]["ring_face"] for stream in streams} == {-1, 1}
    poses = list(iter_binding_poses(molecule, sites, [mode], options()))
    face_sides = {int(np.sign(p["coords"][6, 2] - p["coords"][:6, 2].mean())) for p in poses}
    assert face_sides == {-1, 1}
    original = molecule.cart_coords
    reference_volume = np.linalg.det(np.array([original[1] - original[0], original[2] - original[0], original[6] - original[0]]))
    for pose in poses:
        xyz = pose["coords"]
        volume = np.linalg.det(np.array([xyz[1] - xyz[0], xyz[2] - xyz[0], xyz[6] - xyz[0]]))
        assert volume == pytest.approx(reference_volume)
        np.testing.assert_allclose(pdist(xyz), pdist(original), atol=1e-9)


def test_top_only_pairing_finds_exposed_periodic_second_center():
    slab = Structure(Lattice.orthorhombic(10.4, 8, 20), ["Ni", "Ni", "Ag", "Pt"],
                     [[0.1, 0, 3], [2.7, 0, 3], [7.9, 0, 3], [0.1, 0, 1]], coords_are_cartesian=True)
    sites = [site([atom(i, slab[i].coords, element=slab[i].specie.symbol)], index=i + 1) for i in range(3)]
    for surface_site in sites:
        surface_site["exposed_surface_indices"] = [0, 1, 2]
    molecule = Molecule(["O", "C", "O"], [[-1.2, 0, 0], [0, 0.3, 0], [1.2, 0, 0]])
    mode = {"kind": "pair", "anchors": (0, 2), "priority": 1, "denticity": 2,
            "requested_contact_pattern": "cross_center"}
    poses = list(iter_binding_poses(molecule, sites, [mode], options(), slab=slab))
    matching = [p for p in poses if [(c["surface_index"], tuple(c["image"])) for c in p["contacts"]]
                == [(0, (0, 0, 0)), (2, (-1, 0, 0))]]
    assert matching
    assert all(c["surface_index"] != 3 for p in poses for c in p["contacts"])
    for pose in matching:
        for edge in pose["contacts"]:
            center = slab[edge["surface_index"]].coords + np.asarray(edge["image"]) @ slab.lattice.matrix
            actual = np.linalg.norm(pose["coords"][edge["molecule_index"]] - center)
            assert actual == pytest.approx(edge["target_distance"], abs=1e-5)


@pytest.mark.parametrize("atom_stride", [1, 14])
def test_twenty_four_budget_over_twelve_sites_spreads_nonpolar_directions(atom_stride):
    molecule = Molecule(["O", "C", "O"], [[-1, 0, 0], [0, 0.3, 0], [1, 0, 0]])
    sites = [site([atom(atom_stride * i, [2.6 * (i % 4), 2.6 * (i // 4), 0])], index=i + 1)
             for i in range(12)]
    mode = {"kind": "single", "anchors": (1,), "priority": 1, "denticity": 1}
    configured = options(azimuths=(0, 90, 180, 270), tilts=(0, 45, 90, 135, 180), rolls=(0, 90, 180, 270))
    streams = pose_streams(molecule, sites, [mode], configured)
    assert len(streams) == 1
    first = list(islice(streams[0]["generator"], 24))
    assert len(first) == 24
    assert {p["azimuth"] for p in first if 0 < p["tilt"] < 180} == {0, 90, 180, 270}
    assert {p["tilt"] for p in first} == {0, 45, 90, 135, 180}
    assert len({p["site"]["site_index"] for p in first}) == 12
    shifted = [{**s, "coordinate": s["coordinate"] + [5.2, 0, 0],
                "surface_atoms": [{**a, "coordinate": a["coordinate"] + [5.2, 0, 0]}
                                  for a in s["surface_atoms"]]} for s in sites]
    other = list(islice(pose_streams(molecule, shifted, [mode], configured)[0]["generator"], 24))
    assert [(p["azimuth"], p["tilt"], p["roll"]) for p in first] == [
        (p["azimuth"], p["tilt"], p["roll"]) for p in other]


def test_area_sample_phases_survive_wrapping_and_input_site_reordering():
    molecule = Molecule(["O", "C", "O"], [[-1, 0, 0], [0, 0.3, 0], [1, 0, 0]])
    endpoints = [atom(i, point) for i, point in enumerate(
        [[0, 0, 0], [10.4, 0, 0], [10.4, 7.8, 0], [0, 7.8, 0]])]
    sites = []
    for i in range(12):
        sample = site(endpoints, index=i + 1)
        sample.update(site_type="off_symmetry", coordinate=np.array(
            [1.3 + 2.6 * (i % 4), 1.3 + 2.6 * (i // 4), 0]), flags=["area_sample"])
        sites.append(sample)
    delta, cell = np.array([5.2, 1.3, 0]), np.array([10.4, 7.8, 20])
    shifted = []
    for sample in reversed(sites):
        image_shift = np.floor((sample["coordinate"] + delta) / cell) * cell
        shifted.append({**sample, "coordinate": sample["coordinate"] + delta - image_shift,
                        "surface_atoms": [{**endpoint, "coordinate": endpoint["coordinate"] + delta - image_shift}
                                          for endpoint in sample["surface_atoms"]]})
    configured = options(azimuths=(0, 90, 180, 270), tilts=(0, 45, 90, 135, 180),
                         rolls=(0, 90, 180, 270))
    mode = {"kind": "single", "anchors": (1,), "priority": 1, "denticity": 1}
    before = list(islice(pose_streams(molecule, sites, [mode], configured)[0]["generator"], 24))
    after = list(islice(pose_streams(molecule, shifted, [mode], configured)[0]["generator"], 24))
    def fields(pose):
        return pose["site"]["site_index"], pose["azimuth"], pose["tilt"], pose["roll"]

    assert [fields(pose) for pose in before] == [fields(pose) for pose in after]
    assert {pose["tilt"] for pose in before} == {0, 45, 90, 135, 180}
    for original, moved in zip(before, after, strict=True):
        displacements = moved["coords"] - original["coords"] - delta
        np.testing.assert_allclose(displacements - np.rint(displacements / cell) * cell, 0, atol=1e-8)
