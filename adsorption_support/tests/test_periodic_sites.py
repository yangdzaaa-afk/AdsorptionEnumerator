"""Teacher regressions for periodic endpoints, stacking and local directions."""

from collections import Counter
import threading

from ase.build import fcc111
import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor
import pytest
from scipy.spatial.transform import Rotation

from adsorption_support.sites import _planar_mesh, enumerate_periodic_sites


def square_primitive(shear=0):
    return Structure(
        Lattice([[2.6, 0, 0], [shear * 2.6, 2.6, 0], [0, 0, 16]]),
        ["Cu"] * 3, [[0, 0, 3], [0, 0, 5], [0, 0, 7]],
        coords_are_cartesian=True,
    )


def test_small_square_cell_keeps_cross_periodic_bridges_and_fourfold_hollow():
    slab = square_primitive()
    sites = enumerate_periodic_sites(slab, off_symmetry=0)
    assert Counter(record["site_type"] for record in sites) == {
        "ontop": 1, "bridge": 2, "hollow": 1,
    }
    for bridge in [record for record in sites if record["site_type"] == "bridge"]:
        first, second = bridge["surface_atoms"]
        assert first["index"] == second["index"] == 2
        assert first["image"] != second["image"]
        assert np.linalg.norm(first["coordinate"] - second["coordinate"]) == pytest.approx(2.6)
        np.testing.assert_allclose(
            bridge["coordinate"], (first["coordinate"] + second["coordinate"]) / 2
        )
    hollow = next(record for record in sites if record["site_type"] == "hollow")
    assert hollow["hollow_kind"] == "fourfold"
    assert len(hollow["surface_atoms"]) == 4
    assert len({tuple(atom["image"]) for atom in hollow["surface_atoms"]}) == 4
    np.testing.assert_allclose(hollow["coordinate"], [1.3, 1.3, 7])


def test_strongly_sheared_square_cell_uses_true_large_image_offsets():
    slab = square_primitive(shear=100)
    sites = enumerate_periodic_sites(slab, off_symmetry=0)
    assert Counter(record["site_type"] for record in sites) == {
        "ontop": 1, "bridge": 2, "hollow": 1,
    }
    all_images = [atom["image"] for record in sites for atom in record["surface_atoms"]]
    assert max(abs(value) for image in all_images for value in image) > 2
    for record in sites:
        for atom in record["surface_atoms"]:
            np.testing.assert_allclose(
                atom["coordinate"], slab[atom["index"]].coords + np.array(atom["image"]) @ slab.lattice.matrix
            )


def test_fcc111_both_threefold_stackings_remain_distinct():
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(1, 1, 3), vacuum=8))
    sites = enumerate_periodic_sites(slab, off_symmetry=0)
    hollows = [record for record in sites if record["site_type"] == "hollow"]
    assert len(hollows) == 2
    assert {record["hollow_kind"] for record in hollows} == {"threefold"}
    assert len({record["environment"] for record in hollows}) == 2
    second_layer = [record["environment"].split(";subsurface=")[1].split("|")[0] for record in hollows]
    assert any("Cu@r0.000" in environment for environment in second_layer)
    assert any("Cu@r1.474" in environment for environment in second_layer)
    assert all(len(record["surface_atoms"]) == 3 for record in hollows)


def stepped_square():
    coords = []
    for z in (3, 5, 7):
        for x in range(4):
            for y in range(3):
                if z == 7 and x < 2:
                    continue
                coords.append([x * 2.6, y * 2.6, z])
    return Structure(
        Lattice(np.diag([10.4, 7.8, 20])), ["Cu"] * len(coords), coords,
        coords_are_cartesian=True,
    )


def test_step_retains_lower_terrace_and_separate_top_side_normals():
    slab = stepped_square()
    sites = enumerate_periodic_sites(slab, off_symmetry=0)
    ontop = [record for record in sites if record["site_type"] == "ontop"]
    heights = {round(record["coordinate"][2], 3) for record in ontop}
    assert {5.0, 7.0}.issubset(heights)
    edge = [record for record in ontop
            if "top" in record["normal_labels"] and "side" in record["normal_labels"]]
    assert edge
    for record in edge:
        assert any(np.dot(normal, [0, 0, 1]) > .999 for normal in record["normals"])
        assert any(abs(np.dot(normal, [0, 0, 1])) < .01 for normal in record["normals"])
    assert any(record["site_type"] == "bridge" and "side_patch" in record["flags"]
               and np.ptp([atom["coordinate"][2] for atom in record["surface_atoms"]]) > 1
               for record in sites)


def test_fcc111_vacancy_edges_have_side_access_without_flat_surface_false_sides():
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(3, 3, 3), vacuum=8))
    flat = enumerate_periodic_sites(slab, off_symmetry=0)
    assert not any("side" in record["normal_labels"] for record in flat)
    top = float(slab.cart_coords[:, 2].max())
    vacancy = next(index for index, site in enumerate(slab) if site.z > top - .01)
    slab.remove_sites([vacancy])
    sites = enumerate_periodic_sites(slab, off_symmetry=0)
    assert any("side" in record["normal_labels"] for record in sites)


def test_both_faces_are_recorded_separately_and_point_outward():
    sites = enumerate_periodic_sites(square_primitive(), off_symmetry=0, side="both")
    assert Counter(record["side"] for record in sites) == {"top": 4, "bottom": 4}
    for record in sites:
        sign = 1 if record["side"] == "top" else -1
        assert record["environment"].startswith(f"side={record['side']};")
        assert any(sign * normal[2] > .999 for normal in record["normals"])


def test_local_normals_and_site_counts_follow_rotated_surface():
    slab = stepped_square()
    rotation = Rotation.from_euler("xyz", [24, 33, 17], degrees=True).as_matrix()
    rotated = Structure(
        Lattice(slab.lattice.matrix @ rotation.T), slab.species,
        slab.cart_coords @ rotation.T, coords_are_cartesian=True,
    )
    first = enumerate_periodic_sites(slab, off_symmetry=0)
    second = enumerate_periodic_sites(rotated, off_symmetry=0)
    assert Counter(record["site_type"] for record in first) == Counter(record["site_type"] for record in second)
    original_side = [record for record in first if record["site_type"] == "ontop"
                     and "side" in record["normal_labels"]]
    rotated_side = [record for record in second if record["site_type"] == "ontop"
                    and "side" in record["normal_labels"]]
    assert len(original_side) == len(rotated_side)
    for record in original_side:
        equivalent = min(rotated_side, key=lambda candidate: np.linalg.norm(
            candidate["coordinate"] - record["coordinate"] @ rotation.T
        ))
        np.testing.assert_allclose(equivalent["coordinate"], record["coordinate"] @ rotation.T, atol=1e-6)
        for normal in record["normals"]:
            assert any(np.dot(rotation @ normal, other) > .999 for other in equivalent["normals"])


def test_off_symmetry_sampling_is_deterministic_and_has_real_patch_atoms():
    first = enumerate_periodic_sites(square_primitive(), off_symmetry=2, seed=123)
    second = enumerate_periodic_sites(square_primitive(), off_symmetry=2, seed=123)
    extras = [record for record in first if record["site_type"] == "off_symmetry"]
    assert len(extras) == 2
    assert all(record["area"] > 0 and len(record["surface_atoms"]) == 4 for record in extras)
    for left, right in zip(first, second, strict=True):
        np.testing.assert_allclose(left["coordinate"], right["coordinate"])


def test_obtuse_delaunay_triangles_are_not_discarded():
    points = np.array([[0.0, 0.0], [3.0, 0.0], [.4, .3]])
    triangles, quads, _ = _planar_mesh(points, scale=1.0)
    assert len(triangles) == 1
    assert quads == []


@pytest.mark.parametrize("side", ["left", "", None])
def test_invalid_side_fails_explicitly(side):
    with pytest.raises(ValueError, match="side"):
        enumerate_periodic_sites(square_primitive(), side=side)


def test_cancellation_is_checked_before_allocating_the_periodic_cloud():
    stop = threading.Event()
    stop.set()
    with pytest.raises(InterruptedError, match="取消"):
        enumerate_periodic_sites(square_primitive(), cancel_event=stop)
