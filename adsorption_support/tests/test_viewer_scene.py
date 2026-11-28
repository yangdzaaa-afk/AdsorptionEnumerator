"""Scientific scene checks independent of any GUI toolkit."""

import csv
import json

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Poscar
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from adsorption_support.geometry import surface_frame
from adsorption_support.viewer_scene import build_scene


def write_case(tmp_path, structure, metadata=None):
    poscar = tmp_path / "POSCAR"
    Poscar(structure, sort_structure=False).write_file(poscar)
    if metadata is None:
        return poscar, None
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(metadata), encoding="utf-8")
    return poscar, path


def test_co2_keeps_explicit_double_bonds_and_no_slab_bonds(tmp_path):
    structure = Structure(
        Lattice.orthorhombic(12, 12, 20),
        ["Cu", "Cu", "O", "C", "O"],
        [[6, 6, 3], [8.5, 6, 3], [4.84, 6, 5], [6, 6, 5], [7.16, 6, 5]],
        coords_are_cartesian=True,
    )
    metadata = {
        "adsorbate_poscar_indices": [3, 4, 5],
        "anchor_poscar_index": 4,
        "adsorbate_bonds": [{"i": 4, "j": 3, "order": 2}, {"i": 4, "j": 5, "order": 2}],
    }
    scene = build_scene(*write_case(tmp_path, structure, metadata))
    assert scene["adsorbate_indices"] == [2, 3, 4]
    assert scene["anchor_indices"] == [3]
    assert scene["bond_source"] == "provided"
    assert scene["bonds"] == [
        {"i": 2, "j": 3, "order": 2.0, "source": "provided"},
        {"i": 3, "j": 4, "order": 2.0, "source": "provided"},
    ]
    assert scene["contacts"]
    assert all(contact["i"] >= 2 and contact["j"] < 2 for contact in scene["contacts"])
    assert scene["colors"][2] == "#FF0D0D"
    assert len(scene["radii"]) == len(structure)
    json.dumps(scene, allow_nan=False)


def ethanol_case():
    graph = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(graph, randomSeed=52) == 0
    assert AllChem.MMFFOptimizeMolecule(graph) == 0
    structure = Structure(
        Lattice.orthorhombic(15, 15, 20),
        ["Cu"] + [a.GetSymbol() for a in graph.GetAtoms()],
        [[7.5, 7.5, 3]] + (graph.GetConformer().GetPositions() + [7.5, 7.5, 7]).tolist(),
        coords_are_cartesian=True,
    )
    metadata = {
        "adsorbate_poscar_indices": list(range(2, len(structure) + 1)),
        "adsorbate_bonds": [
            {"i": b.GetBeginAtomIdx() + 2, "j": b.GetEndAtomIdx() + 2, "order": b.GetBondTypeAsDouble()}
            for b in graph.GetBonds()
        ],
    }
    return structure, metadata


@pytest.mark.parametrize("provided", [True, False])
def test_ethanol_scene_has_carbon_hydrogen_and_oxygen_hydrogen_bonds(tmp_path, provided):
    structure, metadata = ethanol_case()
    if not provided:
        del metadata["adsorbate_bonds"]
    scene = build_scene(*write_case(tmp_path, structure, metadata))
    assert len(scene["bonds"]) == 8
    symbols = scene["symbols"]
    atom_pairs = [tuple(sorted((symbols[b["i"]], symbols[b["j"]]))) for b in scene["bonds"]]
    assert atom_pairs.count(("C", "H")) == 5
    assert atom_pairs.count(("H", "O")) == 1
    assert all(b["i"] > 0 and b["j"] > 0 for b in scene["bonds"])
    assert all(b["source"] == ("provided" if provided else "inferred") for b in scene["bonds"])


def test_geometric_fallback_does_not_claim_co2_double_bond_order(tmp_path):
    structure = Structure(
        Lattice.cubic(12), ["Cu", "C", "O", "O"],
        [[6, 6, 2], [6, 6, 5], [4.84, 6, 5], [7.16, 6, 5]], coords_are_cartesian=True,
    )
    scene = build_scene(*write_case(tmp_path, structure, {"adsorbate_poscar_indices": [2, 3, 4]}))
    assert len(scene["bonds"]) == 2
    assert scene["bond_source"] == "geometric_inferred"
    assert all(bond["order"] == 1.0 for bond in scene["bonds"])


def test_periodic_shortcut_does_not_draw_long_molecular_bond(tmp_path):
    structure = Structure(
        Lattice.cubic(10), ["C", "O"], [[0.2, 5, 5], [9, 5, 5]], coords_are_cartesian=True,
    )
    metadata = {"adsorbate_poscar_indices": [1, 2], "adsorbate_bonds": [{"i": 1, "j": 2, "order": 2}]}
    scene = build_scene(*write_case(tmp_path, structure, metadata))
    assert scene["bonds"] == []
    assert scene["omitted_bonds"][0]["distance"] == pytest.approx(8.8)
    assert np.allclose(scene["coords"], structure.cart_coords)
    scene = build_scene(*write_case(tmp_path, structure, {"adsorbate_poscar_indices": [1, 2]}))
    assert scene["bonds"] == []


def test_surface_contact_uses_nearest_periodic_image_separately(tmp_path):
    structure = Structure(
        Lattice.cubic(10), ["Cu", "C"], [[9.8, 5, 3], [0.2, 5, 5]], coords_are_cartesian=True,
    )
    scene = build_scene(*write_case(tmp_path, structure, {"adsorbate_poscar_indices": [2], "adsorbate_bonds": []}))
    assert scene["bonds"] == []
    assert len(scene["contacts"]) == 1
    contact = scene["contacts"][0]
    assert (contact["i"], contact["j"]) == (1, 0)
    assert contact["image"] == [-1, 0, 0]
    assert np.allclose(contact["j_coords"], [-0.2, 5, 3])
    assert contact["distance"] == pytest.approx(np.sqrt(4.16))


def test_rotated_surface_frame_preserves_lengths_and_height(tmp_path):
    theta = np.deg2rad(35)
    rotation = np.array([[1, 0, 0], [0, np.cos(theta), -np.sin(theta)], [0, np.sin(theta), np.cos(theta)]])
    matrix = np.diag([12, 12, 20]) @ rotation.T
    coords = np.array([[6, 6, 3], [6, 6, 5], [7.16, 6, 5]]) @ rotation.T
    structure = Structure(Lattice(matrix), ["Cu", "C", "O"], coords, coords_are_cartesian=True)
    scene = build_scene(*write_case(tmp_path, structure, {"adsorbate_poscar_indices": [2, 3]}))
    normal, frame = surface_frame(structure)
    assert np.allclose(scene["coords"], structure.cart_coords @ frame)
    assert np.allclose(scene["cell"], structure.lattice.matrix @ frame)
    assert np.allclose(scene["normal"], normal)
    assert scene["coords"][1][2] - scene["coords"][0][2] == pytest.approx(2)


def test_without_metadata_uses_direct_geometry_and_json_serializable_values(tmp_path):
    structure = Structure(Lattice.cubic(20), ["O", "H", "Cu"], [[3, 3, 3], [3.97, 3, 3], [12, 12, 12]], coords_are_cartesian=True)
    scene = build_scene(*write_case(tmp_path, structure))
    assert scene["adsorbate_indices"] == []
    assert scene["bonds"] == [{"i": 0, "j": 1, "order": 1.0, "source": "inferred"}]
    assert scene["bond_source"] == "geometric_inferred"
    json.dumps(scene, allow_nan=False)


def test_metadata_does_not_turn_slab_neighbors_into_molecular_bonds(tmp_path):
    structure = Structure(Lattice.cubic(20), ["Cu", "Cu"], [[3, 3, 3], [5.5, 3, 3]], coords_are_cartesian=True)
    scene = build_scene(*write_case(tmp_path, structure, {}))
    assert scene["bonds"] == []
    assert scene["bond_source"] == "unavailable"


@pytest.mark.parametrize("indices", [[0], [3], [1.5], [True]])
def test_invalid_metadata_indices_are_rejected(tmp_path, indices):
    structure = Structure(Lattice.cubic(20), ["C", "O"], [[3, 3, 3], [4.2, 3, 3]], coords_are_cartesian=True)
    with pytest.raises(ValueError, match="1-based POSCAR atom index"):
        build_scene(*write_case(tmp_path, structure, {"adsorbate_poscar_indices": indices}))


def test_explicit_slab_bond_is_rejected(tmp_path):
    structure = Structure(Lattice.cubic(20), ["Cu", "C"], [[3, 3, 3], [3, 3, 5]], coords_are_cartesian=True)
    metadata = {"adsorbate_poscar_indices": [2], "adsorbate_bonds": [{"i": 1, "j": 2, "order": 1}]}
    with pytest.raises(ValueError, match="only adsorbate"):
        build_scene(*write_case(tmp_path, structure, metadata))


def write_manifest(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "anchor_poscar_index", "expected_contacts", "surface_side"])
        writer.writeheader()
        writer.writerows({
            **row, "expected_contacts": json.dumps(row["expected_contacts"])
        } for row in rows)


def test_v3_bridge_expected_contacts_keep_both_images_of_same_substrate_atom(tmp_path):
    structure = Structure(
        Lattice.orthorhombic(2.6, 6, 16), ["Cu", "O", "C", "O"],
        [[0, 0, 5], [1.3, 0, 6.5], [1.3, 0, 7.66], [1.3, 0, 8.82]],
        coords_are_cartesian=True,
    )
    poscar, metadata = write_case(tmp_path, structure, {
        "schema_version": "adsorption-enumerator-3.0",
        "adsorbate_poscar_indices": [2, 3, 4],
        "adsorbate_bonds": [{"i": 2, "j": 3, "order": 2}, {"i": 3, "j": 4, "order": 2}],
    })
    edges = [{
        "molecule_poscar_index": 2, "surface_poscar_index": 1,
        "image": image, "contact_class": "chemical",
        "contact_type": "one_anchor_many_centers", "target_distance": 2.0,
        "interval": [1.6, 2.4],
    } for image in ([0, 0, 0], [1, 0, 0])]
    write_manifest(tmp_path / "manifest.csv", [
        {"file": "unrelated.vasp", "anchor_poscar_index": 4, "expected_contacts": []},
        {"file": poscar.name, "anchor_poscar_index": 2, "expected_contacts": edges},
    ])
    scene = build_scene(poscar, metadata)
    assert scene["contact_source"] == "expected_contact"
    assert scene["anchor_indices"] == [1]
    assert scene["bond_source"] == "provided"
    assert len(scene["bonds"]) == 2
    assert len(scene["contacts"]) == 2
    assert {(contact["i"], contact["j"]) for contact in scene["contacts"]} == {(1, 0)}
    assert {tuple(contact["image"]) for contact in scene["contacts"]} == {(0, 0, 0), (1, 0, 0)}
    np.testing.assert_allclose(
        sorted(contact["j_coords"] for contact in scene["contacts"]),
        [[0.0, 0.0, 5.0], [2.6, 0.0, 5.0]], atol=1e-8,
    )
    assert all(contact["source"] == "expected_contact" and contact["confirmed"] is False
               for contact in scene["contacts"])
    assert all(contact["distance"] == pytest.approx(np.sqrt(1.3 ** 2 + 1.5 ** 2))
               for contact in scene["contacts"])
    assert "not confirmed" in scene["contact_note"]


def test_v2_geometric_fallback_also_keeps_multiple_periodic_images(tmp_path):
    structure = Structure(
        Lattice.orthorhombic(2.6, 6, 16), ["Cu", "O"],
        [[0, 0, 5], [1.3, 0, 6.5]], coords_are_cartesian=True,
    )
    scene = build_scene(*write_case(tmp_path, structure, {
        "adsorbate_poscar_indices": [2], "adsorbate_bonds": [],
    }))
    assert scene["contact_source"] == "geometric_inferred"
    assert len(scene["contacts"]) == 2
    assert {tuple(contact["image"]) for contact in scene["contacts"]} == {(0, 0, 0), (1, 0, 0)}


def test_v3_empty_expected_contacts_do_not_invent_geometric_bonds(tmp_path):
    structure = Structure(
        Lattice.cubic(12), ["Cu", "C"], [[2, 2, 2], [2, 2, 4]], coords_are_cartesian=True,
    )
    poscar, metadata = write_case(tmp_path, structure, {"adsorbate_poscar_indices": [2]})
    write_manifest(tmp_path / "manifest.csv", [{
        "file": poscar.name, "anchor_poscar_index": "", "expected_contacts": [],
    }])
    scene = build_scene(poscar, metadata)
    assert scene["contacts"] == []
    assert scene["contact_source"] == "expected_contact"


@pytest.mark.parametrize("inline_expected_contacts", [False, True])
def test_manifest_candidate_side_overrides_run_side_for_bottom_visibility(tmp_path, inline_expected_contacts):
    structure = Structure(
        Lattice.cubic(20), ["Cu", "Cu", "Cu", "O"],
        [[2, 2, 5], [2, 2, 7], [2, 2, 9], [2, 2, 3]], coords_are_cartesian=True,
    )
    identity = {"adsorbate_poscar_indices": [4], "surface_side": "both"}
    if inline_expected_contacts:
        identity["expected_contacts"] = []
    poscar, metadata = write_case(tmp_path, structure, identity)
    write_manifest(tmp_path / "manifest.csv", [{"file": poscar.name, "anchor_poscar_index": 4, "expected_contacts": [], "surface_side": "bottom"}])
    scene = build_scene(poscar, metadata)
    assert scene["surface_side"] == "bottom"
    assert scene["surface_side_source"] == "candidate"


def test_legacy_scene_infers_nearest_substrate_side_when_manifest_has_no_side(tmp_path):
    structure = Structure(
        Lattice.cubic(20), ["Cu", "Cu", "Cu", "O"],
        [[2, 2, 5], [2, 2, 7], [2, 2, 9], [2, 2, 3]], coords_are_cartesian=True,
    )
    scene = build_scene(*write_case(tmp_path, structure, {"adsorbate_poscar_indices": [4]}))
    assert scene["surface_side"] == "bottom"
    assert scene["surface_side_source"] == "nearest_substrate_fallback"


@pytest.mark.parametrize("image", [[0, 0], [0, 0, .3], [True, 0, 0], [0, 0, float("inf")]])
def test_expected_contacts_reject_invalid_periodic_image(image, tmp_path):
    structure = Structure(
        Lattice.cubic(12), ["Cu", "C"], [[2, 2, 2], [2, 2, 4]], coords_are_cartesian=True,
    )
    poscar, metadata = write_case(tmp_path, structure, {
        "adsorbate_poscar_indices": [2],
        "expected_contacts": [{
            "molecule_poscar_index": 2, "surface_poscar_index": 1, "image": image,
        }],
    })
    with pytest.raises(ValueError, match="integer lattice offsets"):
        build_scene(poscar, metadata)


def test_expected_contact_coordinates_follow_rotated_frame(tmp_path):
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_euler("xyz", [19, 27, 31], degrees=True).as_matrix()
    matrix = np.diag([2.6, 6, 16]) @ rotation.T
    coords = np.array([[0, 0, 5], [1.3, 0, 6.5]]) @ rotation.T
    structure = Structure(Lattice(matrix), ["Cu", "O"], coords, coords_are_cartesian=True)
    scene = build_scene(*write_case(tmp_path, structure, {
        "adsorbate_poscar_indices": [2],
        "expected_contacts": [{
            "molecule_poscar_index": 2, "surface_poscar_index": 1,
            "image": [1, 0, 0], "contact_class": "chemical",
        }],
    }))
    assert len(scene["contacts"]) == 1
    _, frame = surface_frame(structure)
    actual_endpoint = (structure[0].coords + structure.lattice.matrix[0]) @ frame
    np.testing.assert_allclose(scene["contacts"][0]["j_coords"], actual_endpoint, atol=1e-8)


def test_manifest_read_stops_at_matching_candidate(tmp_path):
    structure = Structure(
        Lattice.cubic(12), ["Cu", "C"], [[2, 2, 2], [2, 2, 4]], coords_are_cartesian=True,
    )
    poscar, metadata = write_case(tmp_path, structure, {"adsorbate_poscar_indices": [2]})
    manifest = tmp_path / "manifest.csv"
    write_manifest(manifest, [{
        "file": poscar.name, "anchor_poscar_index": "", "expected_contacts": [],
    }])
    # CSV's default field-size limit would reject this row if the reader
    # continued past the already-found candidate.
    with manifest.open("a", encoding="utf-8") as handle:
        handle.write("later.vasp,," + "x" * 150000 + "\n")
    assert build_scene(poscar, metadata)["contacts"] == []


def test_candidate_maps_all_molecular_anchors_through_poscar_role_order(tmp_path):
    structure = Structure(
        Lattice.cubic(12), ["Cu", "O", "O", "C"],
        [[2, 2, 2], [2, 2, 4], [4.32, 2, 4], [3.16, 2, 4]], coords_are_cartesian=True,
    )
    poscar, metadata = write_case(tmp_path, structure, {
        "adsorbate_poscar_indices": [2, 4, 3], "adsorbate_bonds": [],
    })
    with (tmp_path / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "anchor_indices", "anchor_poscar_index", "expected_contacts"])
        writer.writeheader()
        writer.writerow({"file": poscar.name, "anchor_indices": "[1, 3]",
                         "anchor_poscar_index": 2, "expected_contacts": "[]"})
    scene = build_scene(poscar, metadata)
    assert scene["anchor_indices"] == [1, 2]


def test_saved_coordinate_inferred_bond_orders_remain_inferred(tmp_path):
    structure = Structure(
        Lattice.cubic(12), ["Cu", "O", "C", "O"],
        [[2, 2, 2], [2, 2, 4], [3.16, 2, 4], [4.32, 2, 4]], coords_are_cartesian=True,
    )
    scene = build_scene(*write_case(tmp_path, structure, {
        "adsorbate_poscar_indices": [2, 3, 4],
        "adsorbate_bonds": [{"i": 2, "j": 3, "order": 2}, {"i": 3, "j": 4, "order": 2}],
        "adsorbate_bond_source": "inferred_from_coordinates",
    }))
    assert scene["bond_source"] == "coordinate_inferred"
    assert all(bond["source"] == "coordinate_inferred" for bond in scene["bonds"])
    assert scene["bond_provenance"]["source"] == "inferred_from_coordinates"
    assert scene["bond_provenance"]["confidence"] == "inferred"
    assert "坐标推断" in scene["bond_source_label"]


def test_scene_keeps_periodic_image_sphere_identity_and_one_record_per_endpoint(tmp_path):
    structure = Structure(
        Lattice.orthorhombic(6, 6, 16), ["Ag", "O", "C", "O"],
        [[5.8, 2, 4], [.2, 2, 6], [1.36, 2, 6], [2.52, 2, 6]], coords_are_cartesian=True,
    )
    edges = [{"molecule_poscar_index": index, "surface_poscar_index": 1,
              "image": [-1, 0, 0]} for index in (2, 4)]
    scene = build_scene(*write_case(tmp_path, structure, {
        "adsorbate_poscar_indices": [2, 3, 4], "anchor_indices": [1, 3],
        "expected_contacts": edges, "adsorbate_bonds": [],
    }))
    assert scene["anchor_indices"] == [1, 3]
    assert len(scene["image_atoms"]) == 1
    image = scene["image_atoms"][0]
    assert (image["index"], image["poscar_index"], image["symbol"], image["image"]) == (0, 1, "Ag", [-1, 0, 0])
    assert image["contact_indices"] == [0, 1]
    np.testing.assert_allclose(image["coordinate"], [-.2, 2, 4], atol=1e-8)
    assert image["color"] == scene["colors"][0]
