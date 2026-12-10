"""Generation and endpoint audits must use the same scientific evidence."""
import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from adsorption_support.contact_quality import target_metrics
from adsorption_support.geometry import SamplingOptions
from adsorption_support.refinement import _endpoint
from adsorption_support.screening import ContactScreen


def surface(elements=("O",), coords=((0, 0, 5),)):
    return Structure(Lattice(np.diag([10., 10., 20.])), elements, coords,
                     coords_are_cartesian=True)


@pytest.mark.parametrize("image", [(0, 0, 0), (1, 0, 0)])
def test_hbond_rotation_at_fixed_distance_is_distorted_in_every_audit(image):
    slab = surface()
    contact = {"molecule_index": 0, "surface_index": 0, "image": image,
               "interval": [1.8, 2.3], "contact_class": "hydrogen_bond", "donor_index": 1}
    coords = np.array([[0, 0, 7], [1, 0, 7.]]) + np.array(image) @ slab.lattice.matrix
    generated = ContactScreen(slab, SamplingOptions()).evaluate(coords, ["H", "O"], [contact])[2]
    audited = target_metrics(slab, coords, [contact])
    assert audited["contact_status"] == generated["contact_status"] == "contact_distorted"
    assert audited["hydrogen_bond_angles"] == generated["hydrogen_bond_angles"] == [90.]


def test_new_short_neighbor_is_not_a_collision_exemption():
    slab = surface(("Cu", "Cu"), ((0, 0, 5), (4, 0, 5)))
    original = {"molecule_index": 0, "surface_index": 0, "image": [0, 0, 0], "interval": [1.8, 2.3]}
    positions = np.vstack((slab.cart_coords, [[4, 0, 6.]]))
    endpoint = _endpoint({"expected_contacts": [original]}, slab, ["O"], positions, SamplingOptions())
    assert endpoint["endpoint_geometry_reason"] == "collision"
    assert endpoint["endpoint_metrics"]["contact_status"] == "contact_lost"
    assert any(edge["surface_index"] == 1 for edge in endpoint["expected_contacts"])
    assert not endpoint["endpoint_metrics"]["nearest_pair"]["is_expected"]


def test_endpoint_inherits_actual_task_collision_scale():
    slab = surface(("Cu",))
    positions = np.vstack((slab.cart_coords, [[0, 0, 6.5]]))
    relaxed = _endpoint({}, slab, ["O"], positions, SamplingOptions(collision_scale=.8))
    assert relaxed["endpoint_geometry_reason"] == "collision"
    permissive = _endpoint({}, slab, ["O"], positions, SamplingOptions(collision_scale=.5))
    assert permissive["endpoint_geometry_reason"] is None


def test_migration_preserves_original_target_and_reports_new_neighbors_separately():
    slab = surface(("Cu", "Cu"), ((0, 0, 5), (4, 0, 5)))
    original = {"molecule_index": 0, "surface_index": 0, "interval": [1.8, 2.3]}
    positions = np.vstack((slab.cart_coords, [[4, 0, 7.]]))
    endpoint = _endpoint({"expected_contacts": [original]}, slab, ["O"], positions, SamplingOptions())
    assert endpoint["endpoint_geometry_reason"] is None
    assert endpoint["endpoint_metrics"]["contact_status"] == "contact_lost"
    assert endpoint["initial_expected_contacts"] == [original]
    assert endpoint["expected_contacts"][0]["surface_index"] == 1


def test_surface_donor_hbond_uses_explicit_donor_image_and_anchor_retention():
    slab = surface(("H", "O"), ((0, 0, 5), (0, 0, 4)))
    contact = {"molecule_index": 0, "surface_index": 0, "image": [1, 0, 0],
               "interval": [1.8, 2.3], "contact_class": "hydrogen_bond",
               "surface_donor_index": 1, "surface_donor_image": [1, 0, 0]}
    maintained = target_metrics(slab, [[10, 0, 7]], [contact])
    changed = target_metrics(slab, [[12, 0, 5]], [contact])
    assert maintained["contact_status"] == "contact_preserved"
    assert changed["contact_status"] == "contact_distorted"
    assert maintained["anchor_retention_fraction"] == 1.
    assert changed["anchor_retention_fraction"] == 0.


def test_unknown_hbond_direction_is_not_claimed_preserved():
    contact = {"molecule_index": 0, "surface_index": 0, "interval": [1.8, 2.3],
               "contact_class": "hydrogen_bond"}
    metrics = target_metrics(surface(), [[0, 0, 7]], [contact])
    assert metrics["contact_status"] == "unknown"
    assert metrics["contact_flags"] == ["hydrogen_bond_direction_unknown", "target_unknown"]


@pytest.mark.parametrize("mode", ["direct_relax", "screen_relax"])
def test_both_preoptimization_workflows_pass_actual_task_geometry_parameters(tmp_path, monkeypatch, mode):
    import json
    from pathlib import Path
    pytest.importorskip("dscribe")
    from adsorption_support import refinement
    from adsorption_support.tests.test_single_point import geometric_run, options, model_factory
    run = geometric_run(tmp_path/"source")
    metadata_path = Path(run["metadata"])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["sampling"]["collision_scale"] = .79
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    observed = []
    original = refinement.ContactScreen
    class CheckedScreen(original):
        def __init__(self, slab, sampling):
            observed.append(sampling.collision_scale)
            super().__init__(slab, sampling)
    monkeypatch.setattr(refinement, "ContactScreen", CheckedScreen)
    result = refinement.refine_result(run["output"], {**options(), "model_mode": mode,
        "relaxation": {"max_steps": 0}}, calculator_factory=model_factory)
    assert result["status"] != "failed", result.get("error")
    assert observed and all(value == .79 for value in observed)
