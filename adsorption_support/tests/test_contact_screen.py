import numpy as np
from pymatgen.core import Lattice, Structure
import pytest

from adsorption_support.geometry import SamplingOptions
from adsorption_support.screening import ContactScreen


def make_screen():
    slab = Structure(Lattice(np.diag([8., 8., 20.])), ["Cu", "Cu"],
                     [[0, 0, 5], [4, 4, 7]], coords_are_cartesian=True)
    return ContactScreen(slab, SamplingOptions())


def edge(image=(0, 0, 0)):
    return {"molecule_index": 0, "surface_index": 0, "image": list(image),
            "interval": [1.8, 2.3], "target_distance": 2., "contact_type": "chemical"}


def test_expected_short_contact_retains_original_and_outward_variant():
    screen = make_screen()
    pose = {"coords": np.array([[0., 0., 6.2]]), "contacts": [edge()],
            "normal": np.array([0., 0., 1.]), "flags": []}
    variants = list(screen.variants(pose, ["O"]))
    assert len(variants) == 2
    assert variants[0]["reason"] is None
    assert "expected_contact_short" in variants[0]["flags"]
    assert variants[1]["repair"]["outward_shift"] > 0


@pytest.mark.parametrize("image", [(0, 0, 0), (1, 0, 0)])
def test_expected_contact_cannot_exempt_extreme_interface_overlap(image):
    screen = make_screen()
    pose = {"coords": np.array([[8. * image[0], 0., 5.2]]), "contacts": [edge(image)],
            "normal": np.array([0., 0., 1.]), "flags": []}
    variants = list(screen.variants(pose, ["O"]))
    assert variants[0]["reason"] == "extreme_interface_overlap"
    assert "extreme_interface_overlap" in variants[0]["flags"]
    assert variants[0]["metrics"]["min_surface_distance"] == pytest.approx(.2)
    assert any(row["reason"] is None and row["repair"] for row in variants[1:])


def test_unintended_overlap_rejects_original_then_repairs_pose_only():
    screen = make_screen()
    pose = {"coords": np.array([[0., 0., 6.2]]), "contacts": [],
            "normal": np.array([0., 0., 1.]), "flags": []}
    variants = list(screen.variants(pose, ["O"]))
    assert variants[0]["reason"] == "collision"
    assert len(variants) == 2
    assert variants[1]["reason"] is None
    np.testing.assert_allclose(screen.slab[0].coords, [0, 0, 5])


def test_no_highest_atom_plane_deletion():
    reason, _, _ = make_screen().evaluate([[2.5, 0, 6]], ["O"], [])
    assert reason is None  # Below the other atom at z=7 is accessible.


def test_expected_periodic_image_is_distinguished_from_wrong_image():
    screen = make_screen()
    coords = [[8., 0, 6.2]]
    assert screen.evaluate(coords, ["O"], [edge((1, 0, 0))])[0] is None
    assert screen.evaluate(coords, ["O"], [edge()])[0] == "collision"


def test_nuclear_coincidence_and_nonfinite_are_hard_failures():
    screen = make_screen()
    assert screen.evaluate([[0., 0, 5]], ["O"], [edge()])[0] == "nuclear_coincidence"
    assert screen.evaluate([[np.nan, 0, 5]], ["O"], [edge()])[0] == "invalid"


def test_second_short_substrate_image_not_hidden_by_intended_nearest():
    slab = Structure(Lattice(np.diag([2., 8., 20.])), ["Cu"], [[0, 0, 5]],
                     coords_are_cartesian=True)
    screen = ContactScreen(slab, SamplingOptions())
    coords = [[.9, 0, 5.3]]
    assert screen.evaluate(coords, ["O"], [edge()])[0] == "collision"
    assert screen.evaluate(coords, ["O"], [edge(), edge((1, 0, 0))])[0] is None


def test_self_periodic_copy_contact_separate_from_internal_bond():
    slab = Structure(Lattice(np.diag([2., 8., 20.])), ["Cu"], [[0, 0, 5]],
                     coords_are_cartesian=True)
    screen = ContactScreen(slab, SamplingOptions())
    reason, _, _ = screen.evaluate([[0, 0, 9], [1.9, 0, 9]], ["C", "C"], [])
    assert reason == "periodic_collision"


def test_duplicate_substrate_nuclei_are_invalid_input():
    slab = Structure(Lattice(np.diag([8., 8., 20.])), ["Cu", "Cu"], [[0, 0, .3], [1, 0, .3]])
    with pytest.raises(ValueError, match="重合"):
        ContactScreen(slab, SamplingOptions())


def test_hydrogen_bond_direction_is_flagged_without_deleting_pose():
    slab = Structure(Lattice(np.diag([8., 8., 20.])), ["O"], [[0, 0, 5]], coords_are_cartesian=True)
    screen = ContactScreen(slab, SamplingOptions())
    contact = dict(edge(), contact_class="hydrogen_bond", donor_index=1)
    reason, flags, metrics = screen.evaluate([[0, 0, 7], [1, 0, 7]], ["H", "O"], [contact])
    assert reason is None
    assert "hydrogen_bond_direction_deviation" in flags
    assert metrics["hydrogen_bond_angles"] == [90.]


def test_additional_short_carbon_metal_pair_is_reported_without_new_hard_rejection():
    slab = Structure(Lattice(np.diag([10., 10., 20.])), ["Ni"], [[0, 0, 5]], coords_are_cartesian=True)
    screen = ContactScreen(slab, SamplingOptions())
    # Both O contacts satisfy their intervals while C has the closest contact.
    contacts = [dict(edge(), molecule_index=index, interval=[1.8, 2.3]) for index in (0, 1)]
    reason, flags, metrics = screen.evaluate(
        [[-1.2, 0, 6.5164], [1.2, 0, 6.5164], [0, 0, 6.5164]], ["O", "O", "C"], contacts,
    )
    assert reason is None
    assert "additional_close_contact" in flags
    assert "expected_contact_short" not in flags
    assert metrics["nearest_pair"]["molecule_index"] == 2
    assert metrics["nearest_pair"]["surface_index"] == 0
    assert metrics["nearest_pair"]["image"] == [0, 0, 0]
    assert metrics["nearest_pair"]["distance"] == pytest.approx(1.5164)
    assert not metrics["nearest_pair"]["is_expected"]


def test_global_nearest_pair_reports_the_real_periodic_image():
    reason, _, metrics = make_screen().evaluate([[8., 0, 7.]], ["O"], [edge((1, 0, 0))])
    assert reason is None
    assert metrics["nearest_pair"]["image"] == [1, 0, 0]
    assert metrics["nearest_pair"]["distance"] == pytest.approx(2.)
    assert metrics["nearest_pair"]["is_expected"]
