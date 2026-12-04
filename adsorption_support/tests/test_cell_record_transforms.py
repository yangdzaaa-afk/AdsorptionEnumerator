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


def legacy_export():
    """Frozen actual 313ee14 output; CI must not need git or the old module."""
    structure, metadata, original = case()
    original["expected_contacts"] = [{"molecule_index": 0, "surface_index": 0,
        "molecule_poscar_index": 2, "surface_poscar_index": 3, "image": [0, 0, 0],
        "surface_donor_index": 1, "surface_donor_image": [1, 1, 0], "contact_class": "hydrogen_bond"}]
    moved = Structure(structure.lattice, structure.species,
                      [[.6, .6, .25], [.5, .5, .4], [.5, .5, .25]])
    exported = deepcopy(original)
    # These were the only diagnostics transformed by the old exporter.
    exported.update(reference_site_atoms=[{"index": 1, "image": [0, 0, 0],
                                           "coordinate": [7.45, 5.275, 5.]}],
                    reference_position=[-4.55, -3.725, 5.], coords=[[6.4, 4.3, 8.]],
                    slab_coords=[[6.25, 4.375, 5.], [7.45, 5.275, 5.]])
    exported["expected_contacts"][0]["surface_donor_image"] = [0, 0, 0]
    exported["cell_representation"] = {
        "version": "adsorbate-centered-ab-1", "fractional_translation": [-.42, -.42, 0.],
        "substrate_image_shifts": [[-1, -1, 0], [0, 0, 0], [0, 0, 0]], "adsorbate_fits_ab": True,
        "note": "吸附物横向居中，整体周期平移，吸附几何不变。"}
    return structure, metadata, original, moved, exported


@pytest.mark.parametrize("as_json", [False, True])
def test_real_unversioned_export_preserves_diagnostics_already_in_source_frame(as_json):
    structure, _, original, moved, exported = legacy_export()
    if as_json:
        exported = {key: json.dumps(value) for key, value in exported.items()}
    restored, record = source_frame(moved, exported)
    np.testing.assert_allclose(restored.cart_coords, structure.cart_coords, atol=1e-12)
    for field in ("nearest_pair", "nearest_unexpected_pair", "additional_close_contacts", "distance_plan"):
        assert (json.loads(record[field]) if as_json else record[field]) == original[field]
    for field in ("reference_position", "coords", "slab_coords"):
        np.testing.assert_allclose(record[field], original[field], atol=1e-12)
    reference = record["reference_site_atoms"][0]
    assert reference["image"] == [1, 1, 0] and reference["surface_poscar_index"] == 1
    np.testing.assert_allclose(reference["coordinate"], original["reference_site_atoms"][0]["coordinate"], atol=1e-12)
    assert record["source_frame_restoration"]["status"] == "complete"
    assert "record_transform_version" not in exported["cell_representation"]


def test_real_unversioned_donor_uses_unique_exported_slab_coordinates():
    _, _, original, moved, exported = legacy_export()
    _, record = source_frame(moved, exported)
    edge = record["expected_contacts"][0]
    assert edge["surface_donor_poscar_index"] == 1
    assert edge["surface_donor_image"] == original["expected_contacts"][0]["surface_donor_image"]
    assert record["source_frame_restoration"]["unresolved_fields"] == []


def test_unversioned_donor_without_identity_is_preserved_and_explicitly_unresolved():
    _, _, _, moved, exported = legacy_export()
    exported.pop("slab_coords")
    _, record = source_frame(moved, exported)
    edge = record["expected_contacts"][0]
    assert edge["surface_donor_image"] == [0, 0, 0]
    assert "surface_donor_poscar_index" not in edge
    state = record["source_frame_restoration"]
    assert state["status"] == "partial"
    assert {"field": "expected_contacts[0].surface_donor_image", "frame": "centered_export_unresolved",
            "reason": "missing_surface_donor_poscar_mapping"} in state["unresolved_fields"]


def test_unversioned_donor_can_use_explicit_caller_metadata_without_slab_ledger():
    _, metadata, original, moved, exported = legacy_export()
    exported.pop("slab_coords")
    _, record = source_frame(moved, exported, metadata)
    assert record["expected_contacts"][0]["surface_donor_image"] == original["expected_contacts"][0]["surface_donor_image"]
    assert record["source_frame_restoration"]["status"] == "complete"


def test_ambiguous_legacy_slab_positions_do_not_guess_donor_identity():
    _, _, _, moved, exported = legacy_export()
    moved.append("O", [.6, .6, .25])
    exported["cell_representation"]["substrate_image_shifts"].append([-1, -1, 0])
    _, record = source_frame(moved, exported)
    edge = record["expected_contacts"][0]
    assert "surface_donor_poscar_index" not in edge and edge["surface_donor_image"] == [0, 0, 0]
    assert record["slab_coords"] == exported["slab_coords"]
    assert record["source_frame_restoration"]["status"] == "partial"


def test_legacy_surface_index_alone_was_not_forward_transformed():
    _, _, _, moved, exported = legacy_export()
    exported["expected_contacts"].append({"surface_index": 1, "image": [1, 1, 0],
                                         "coordinate": [7.45, 5.275, 5.]})
    _, record = source_frame(moved, exported)
    edge = record["expected_contacts"][1]
    assert edge["image"] == [1, 1, 0]
    assert "surface_poscar_index" not in edge
    np.testing.assert_allclose(edge["coordinate"], [12.49, 9.055, 5.], atol=1e-12)


def test_old_export_upgrades_from_source_before_new_complete_roundtrip():
    structure, metadata, original, moved, exported = legacy_export()
    upgraded, record, info = centered_structure(moved, metadata, exported)
    assert info["record_transform_version"] == "periodic-record-images-2"
    np.testing.assert_allclose(upgraded.cart_coords, moved.cart_coords, atol=1e-12)
    restored, record = source_frame(upgraded, record)
    np.testing.assert_allclose(restored.cart_coords, structure.cart_coords, atol=1e-12)
    for field in ("nearest_pair", "nearest_unexpected_pair"):
        assert record[field]["image"] == original[field]["image"]
        np.testing.assert_allclose(record[field]["coordinate"], original[field]["coordinate"], atol=1e-12)
    edge = record["expected_contacts"][0]
    assert edge["surface_donor_image"] == [1, 1, 0] and edge["surface_donor_poscar_index"] == 1


def test_actual_legacy_export_and_reopen_upgrade_all_diagnostic_frames(tmp_path):
    structure, metadata, original, moved, exported = legacy_export()
    source = tmp_path / "old_export"
    source.mkdir()
    exported.update(file="pose.vasp", candidate_id=1)
    Poscar(moved).write_file(source / exported["file"])
    (source / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    original_bytes = (source / exported["file"]).read_bytes()
    result = export_selected(source, [exported], tmp_path / "upgraded", layout="directories")
    _, rows, _ = load_run(result["output"])
    written = Poscar.from_file(result["files"][0], check_for_potcar=False).structure
    restored, record = source_frame(written, rows[0])
    np.testing.assert_allclose(restored.cart_coords, structure.cart_coords, atol=1e-12)
    np.testing.assert_allclose(record["nearest_pair"]["coordinate"], original["nearest_pair"]["coordinate"], atol=1e-12)
    assert record["nearest_pair"]["image"] == [1, 1, 0]
    assert record["expected_contacts"][0]["surface_donor_image"] == [1, 1, 0]
    assert (source / exported["file"]).read_bytes() == original_bytes


def test_unknown_record_transform_version_does_not_guess_diagnostic_frames():
    structure, metadata, _, moved, exported = legacy_export()
    exported["cell_representation"]["record_transform_version"] = "future-version"
    restored, record = source_frame(moved, exported)
    np.testing.assert_allclose(restored.cart_coords, structure.cart_coords, atol=1e-12)
    assert record["nearest_pair"] == exported["nearest_pair"]
    assert record["expected_contacts"] == exported["expected_contacts"]
    assert record["source_frame_restoration"]["status"] == "partial"
    with pytest.raises(ValueError, match="未知的接触记录变换版本"):
        centered_structure(moved, metadata, exported)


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


def test_legacy_contact_record_can_restore_without_new_role_map():
    structure, metadata, _ = case()
    record = {"expected_contacts": [{"molecule_poscar_index": 2, "surface_poscar_index": 1,
                                    "image": [1, 1, 0]}]}
    moved, updated, _ = centered_structure(structure, metadata, record)
    updated["cell_representation"].pop("role_poscar_indices")
    updated["slab_coords"] = [[.1, .2, .3]]
    restored, original = source_frame(moved, updated)
    assert original["expected_contacts"][0]["image"] == [1, 1, 0]
    assert original["slab_coords"] == updated["slab_coords"]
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
