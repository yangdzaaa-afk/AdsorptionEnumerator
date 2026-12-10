"""Periodic image records follow centring and return to their source frame."""

from copy import deepcopy
import json

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Poscar
import pytest

from adsorption_support.cell_representation import centered_structure, source_frame
from adsorption_support.result_selection import export_selected, load_run


def case():
    lattice = Lattice([[10., 0., 0.], [2., 9., 0.], [1., -.5, 20.]])
    # Internal surface order deliberately differs from POSCAR order.
    structure = Structure(lattice, ["O", "N", "H"],
                          [[.02, .02, .25], [.92, .92, .4], [.92, .92, .25]])
    metadata = {"substrate_poscar_indices": [3, 1], "adsorbate_poscar_indices": [2]}
    edge = {"molecule_index": 0, "surface_index": 1, "image": [1, 1, 0], "distance": 3.5,
            "coordinate": (structure[0].coords + lattice.matrix[0] + lattice.matrix[1]).tolist()}
    record = {"distance_plan": {"policy": "auto", "limiting_clearance": deepcopy(edge)},
              "nearest_pair": deepcopy(edge), "nearest_unexpected_pair": deepcopy(edge),
              "additional_close_contacts": [deepcopy(edge)],
              "reference_site_atoms": [{"index": 1, "image": [1, 1, 0], "coordinate": edge["coordinate"]}],
              "reference_position": structure[0].coords.tolist(), "coords": [structure[1].coords.tolist()],
              "slab_coords": [structure[2].coords.tolist(), structure[0].coords.tolist()]}
    return structure, metadata, record


def endpoint(structure, edge):
    return structure[edge["surface_poscar_index"] - 1].coords + np.array(edge["image"]) @ structure.lattice.matrix


@pytest.mark.parametrize("as_json", [False, True])
def test_all_geometric_diagnostics_follow_real_cross_ab_images_and_roundtrip(as_json):
    structure, metadata, record = case()
    before = deepcopy(record)
    if as_json:
        record = {key: json.dumps(value) for key, value in record.items()}
    original_coords = structure.cart_coords.copy()
    moved, updated, info = centered_structure(structure, metadata, record)
    shift = np.array(info["fractional_translation"]) @ structure.lattice.matrix
    expected_endpoint = structure[0].coords + structure.lattice.matrix[0] + structure.lattice.matrix[1]
    entries = [updated["nearest_pair"], updated["nearest_unexpected_pair"],
               updated["additional_close_contacts"][0], updated["distance_plan"]["limiting_clearance"]]
    for edge in entries:
        assert edge["surface_poscar_index"] == 1 and edge["molecule_poscar_index"] == 2
        assert edge["image"] == [0, 0, 0]
        np.testing.assert_allclose(endpoint(moved, edge), expected_endpoint + shift, atol=1e-12)
        np.testing.assert_allclose(edge["coordinate"], expected_endpoint + shift, atol=1e-12)
    assert updated["distance_plan"]["provenance_scope"] == "initial_placement_prior_not_recomputed_after_repair"
    again, repeated, _ = centered_structure(moved, metadata, updated)
    assert repeated["distance_plan"] == updated["distance_plan"]
    restored, source_record = source_frame(again, repeated)
    np.testing.assert_allclose(restored.cart_coords, original_coords, atol=1e-12)
    for field in ("nearest_pair", "nearest_unexpected_pair"):
        edge = source_record[field]
        assert edge["image"] == [1, 1, 0]
        np.testing.assert_allclose(endpoint(restored, edge), expected_endpoint, atol=1e-12)
    for field in ("coords", "slab_coords", "reference_position"):
        np.testing.assert_allclose(source_record[field], before[field], atol=1e-12)
    np.testing.assert_array_equal(structure.cart_coords, original_coords)
    assert before == (record if not as_json else {key: json.loads(value) for key, value in record.items()})


def test_surface_hydrogen_bond_donor_and_acceptor_with_different_wraps_restore():
    structure, metadata, record = case()
    record = {"expected_contacts": [{"molecule_index": 0, "surface_index": 0,
              "molecule_poscar_index": 2, "surface_poscar_index": 3, "image": [0, 0, 0],
              "surface_donor_index": 1, "surface_donor_image": [1, 1, 0], "contact_class": "hydrogen_bond"}]}
    moved, updated, _ = centered_structure(structure, metadata, record)
    edge = updated["expected_contacts"][0]
    assert edge["image"] == [0, 0, 0] and edge["surface_donor_image"] == [0, 0, 0]
    assert edge["surface_donor_poscar_index"] == 1
    restored, source_record = source_frame(moved, updated)
    edge = source_record["expected_contacts"][0]
    assert edge["image"] == [0, 0, 0] and edge["surface_donor_image"] == [1, 1, 0]
    np.testing.assert_allclose(restored.cart_coords, structure.cart_coords, atol=1e-12)


def test_explicit_poscar_identity_wins_over_internal_role_index():
    structure, metadata, _ = case()
    record = {"nearest_pair": {"surface_index": 0, "surface_poscar_index": 1,
                               "molecule_index": 0, "image": [1, 1, 0]}}
    moved, updated, _ = centered_structure(structure, metadata, record)
    assert updated["nearest_pair"]["surface_poscar_index"] == 1
    assert updated["nearest_pair"]["image"] == [0, 0, 0]
    restored, original = source_frame(moved, updated)
    assert original["nearest_pair"]["image"] == record["nearest_pair"]["image"]
    np.testing.assert_allclose(restored.cart_coords, structure.cart_coords, atol=1e-12)


def test_missing_optional_diagnostics_and_empty_free_plan_stay_compatible():
    structure, metadata, _ = case()
    record = {"expected_contacts": [], "nearest_pair": None, "nearest_unexpected_pair": "",
              "distance_plan": {"policy": "legacy", "limiting_clearance": None}}
    moved, updated, _ = centered_structure(structure, metadata, record)
    restored, original = source_frame(moved, updated)
    assert original["expected_contacts"] == []
    assert original["nearest_pair"] is None and original["nearest_unexpected_pair"] == ""
    assert original["distance_plan"] == record["distance_plan"]
    np.testing.assert_allclose(restored.cart_coords, structure.cart_coords, atol=1e-12)


def test_actual_export_and_reopen_keep_limiting_pair_and_nearest_diagnostics(tmp_path):
    structure, metadata, record = case()
    source = tmp_path / "source"
    source.mkdir()
    record.update(file="pose.vasp", candidate_id=1)
    Poscar(structure).write_file(source / record["file"])
    (source / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    original_bytes = (source / record["file"]).read_bytes()
    result = export_selected(source, [record], tmp_path / "exports", layout="directories")
    _, rows, _ = load_run(result["output"])
    reopened = rows[0]
    written = Poscar.from_file(result["files"][0], check_for_potcar=False).structure
    plan = json.loads(reopened["distance_plan"]) if isinstance(reopened["distance_plan"], str) else reopened["distance_plan"]
    limiting = plan["limiting_clearance"]
    assert limiting["image"] == [0, 0, 0] and limiting["surface_poscar_index"] == 1
    expected = np.linalg.norm(structure[1].coords - (structure[0].coords + structure.lattice.matrix[0] + structure.lattice.matrix[1]))
    actual = np.linalg.norm(written[1].coords - endpoint(written, limiting))
    assert actual == pytest.approx(expected, abs=1e-12)
    restored, row = source_frame(written, reopened)
    nearest = row["nearest_pair"]
    assert nearest["image"] == [1, 1, 0]
    np.testing.assert_allclose(endpoint(restored, nearest), structure[0].coords + structure.lattice.matrix[0] + structure.lattice.matrix[1], atol=1e-12)
    assert (source / record["file"]).read_bytes() == original_bytes
