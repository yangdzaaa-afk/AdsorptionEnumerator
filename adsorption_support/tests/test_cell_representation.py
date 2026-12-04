"""Centring preserves periodic geometry, image endpoints and atom identity."""

import csv
from copy import deepcopy
import hashlib
import json

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Poscar
import pytest

from adsorption_support.cell_representation import centered_structure, source_frame, REPRESENTATION_VERSION
from adsorption_support.result_selection import export_selected, load_run
from adsorption_support.viewer_scene import build_scene


@pytest.fixture
def case():
    cell = Lattice([[9, 0, 0], [3, 8, 0], [1, -.5, 22]])
    structure = Structure(cell, ["Ag", "H", "Ag", "N", "C"],
                          [[.95, .05, .4], [.96, .05, .45], [.25, .2, .4],
                           [1.08, -.2, .55], [1.12, -.2, .6]],
                          site_properties={"selective_dynamics": [[False]*3, [True]*3,
                                                                  [False, True, False], [True]*3, [True]*3]})
    metadata = {"adsorbate_poscar_indices": [4, 5], "substrate_poscar_indices": [1, 2, 3],
                "adsorbate_bonds": [{"i": 4, "j": 5, "order": 1}],
                "stats": {"status": "completed", "accepted": 1}}
    record = {"file": "pose.vasp", "candidate_id": 1, "anchor_poscar_indices": [4],
              "expected_contacts": [{"molecule_poscar_index": 4, "surface_poscar_index": 1,
                 "molecule_index": 0, "surface_index": 0, "image": [0, -1, 0],
                 "surface_donor_index": 1, "contact_class": "hydrogen_bond"}],
              "surface_atoms": [{"index": 0, "image": [0, -1, 0],
                                  "coordinate": (structure[0].coords-cell.matrix[1]).tolist()}]}
    return structure, metadata, record


def test_periodic_geometry_constraints_c_and_contact_images_survive(case):
    structure, metadata, record = case
    before = structure.cart_coords.copy()
    saved = json.dumps(record)
    result, moved, info = centered_structure(structure, metadata, record)
    assert info["version"] == REPRESENTATION_VERSION and info["adsorbate_fits_ab"]
    f = result.frac_coords
    np.testing.assert_allclose((f[[3, 4], :2].min(axis=0)+f[[3, 4], :2].max(axis=0))/2, [.5, .5])
    assert np.all(f[:3, :2] >= 0) and np.all(f[:3, :2] < 1)
    np.testing.assert_allclose(result.distance_matrix, structure.distance_matrix, atol=1e-12)
    np.testing.assert_allclose(f[:, 2], structure.frac_coords[:, 2])
    np.testing.assert_allclose(result[4].coords-result[3].coords, before[4]-before[3])
    assert result.site_properties == structure.site_properties
    shift = np.array(info["fractional_translation"]) @ structure.lattice.matrix
    edge = moved["expected_contacts"][0]
    old = record["expected_contacts"][0]
    np.testing.assert_allclose(result[0].coords+np.array(edge["image"]) @ result.lattice.matrix,
                               structure[0].coords+np.array(old["image"]) @ structure.lattice.matrix+shift)
    np.testing.assert_allclose(result[1].coords+np.array(edge["surface_donor_image"]) @ result.lattice.matrix,
                               structure[1].coords+np.array(old["image"]) @ structure.lattice.matrix+shift)
    assert json.dumps(record) == saved
    np.testing.assert_array_equal(structure.cart_coords, before)
    again, repeated, _ = centered_structure(result, metadata, moved)
    np.testing.assert_allclose(again.cart_coords, result.cart_coords, atol=1e-12)
    assert repeated["expected_contacts"] == moved["expected_contacts"]
    restored, original = source_frame(again, repeated)
    np.testing.assert_allclose(restored.cart_coords, structure.cart_coords, atol=1e-12)
    assert original["expected_contacts"][0]["image"] == record["expected_contacts"][0]["image"]


def test_export_and_view_agree_preserve_source_and_reopen_contact_images(tmp_path, case):
    structure, metadata, record = case
    source = tmp_path / "source"
    source.mkdir()
    Poscar(structure).write_file(source / record["file"])
    (source / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    before = (source / record["file"]).read_bytes()
    scene = build_scene(source / record["file"], source / "metadata.json", candidate=record, center_adsorbate=True)
    exported = export_selected(source, [record], tmp_path / "exports", layout="directories")
    bundle = tmp_path / "exports" / exported["output"].split("/")[-1]
    _, rows, _ = load_run(bundle)
    reopened = build_scene(bundle / rows[0]["file"], bundle / "metadata.json", candidate=rows[0], center_adsorbate=True)
    np.testing.assert_allclose(reopened["coords"], scene["coords"], atol=1e-12)
    np.testing.assert_allclose(reopened["contacts"][0]["j_coords"], scene["contacts"][0]["j_coords"], atol=1e-12)
    assert (source / record["file"]).read_bytes() == before
    assert rows[0]["source_sha256"] == hashlib.sha256(before).hexdigest()
    output = Poscar.from_file(exported["files"][0], check_for_potcar=False).structure
    np.testing.assert_allclose(output.distance_matrix, structure.distance_matrix, atol=1e-12)
    np.testing.assert_array_equal(output.site_properties["selective_dynamics"],
                                  structure.site_properties["selective_dynamics"])
    with (bundle / "manifest.csv").open(encoding="utf-8-sig") as handle:
        row = next(csv.DictReader(handle))
    assert json.loads(row["cell_representation"])["version"] == REPRESENTATION_VERSION


def test_oversized_molecule_is_not_split_or_silently_resized(case):
    structure, metadata, record = case
    structure.translate_sites([4], [1.4, 0, 0], frac_coords=True, to_unit_cell=False)
    result, _, info = centered_structure(structure, metadata, record)
    assert not info["adsorbate_fits_ab"] and "超过当前晶胞" in info["note"]
    np.testing.assert_allclose(result[4].coords-result[3].coords, structure[4].coords-structure[3].coords)


def test_no_roles_does_not_guess_adsorbate_from_elements(case):
    structure, _, record = case
    result, _, info = centered_structure(structure, {}, record)
    assert result is structure and info is None


@pytest.mark.parametrize("image", [[.5, 0, 0], [True, 0, 0], [0, 0], [0, 0, float("inf")]])
def test_centered_representation_rejects_invalid_contact_image(case, image):
    structure, metadata, record = case
    record["expected_contacts"][0]["image"] = image
    with pytest.raises(ValueError, match="整数晶格偏移"):
        centered_structure(structure, metadata, record)


def test_curation_of_exported_candidates_recovers_common_substrate(tmp_path, case):
    from adsorption_support.curation import curate_run
    structure, metadata, first = case
    metadata["schema_version"] = "adsorption-enumerator-3.2"
    source = tmp_path/"source"
    source.mkdir()
    Poscar(structure).write_file(source/first["file"])
    second = deepcopy(first)
    second.update(candidate_id=2, file="near.vasp")
    near = structure.copy()
    near.translate_sites([3, 4], [.01, 0, 0], frac_coords=False, to_unit_cell=False)
    Poscar(near).write_file(source/second["file"])
    (source/"metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    exported = export_selected(source, [first, second], tmp_path/"exports")
    selected = curate_run(exported["output"], tolerance=.1, output=tmp_path/"curated", log=lambda _:None)
    assert len(selected["files"]) == 1
