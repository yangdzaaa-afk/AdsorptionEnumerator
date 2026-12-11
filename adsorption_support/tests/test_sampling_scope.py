"""User-selected regions and required anchors constrain actual contacts."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pymatgen.core import Lattice, Molecule, Structure
from pymatgen.io.vasp.inputs import Poscar
import pytest

from adsorption_support.binding import enumerate_binding_modes, iter_binding_poses, pose_matches_region, pose_streams
from adsorption_support.geometry import SamplingOptions


@pytest.fixture(scope="module")
def program():
    path = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("scope_program", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_allowable_atoms_differ_from_required_simultaneous_pair():
    molecule = Molecule(["O", "C", "O"], [[-1.3, 0, 0], [0, .4, 0], [1.3, 0, 0]])
    singles = enumerate_binding_modes(molecule, "1,3", binding_kinds=("single",))
    assert {tuple(mode["anchors"]) for mode in singles} == {(0,), (2,)}
    required = enumerate_binding_modes(molecule, "2", required_anchor_indices=(1, 3),
                                       binding_kinds=("cross_center",))
    assert len(required) == 1
    assert required[0]["kind"] == "pair"
    assert set(required[0]["anchors"]) == {0, 2}
    assert required[0]["requested_contact_pattern"] == "cross_center"
    assert not enumerate_binding_modes(molecule, required_anchor_indices=(1, 3), binding_kinds=("single",))


def test_required_hydrogen_is_an_explicit_anchor_override():
    molecule = Molecule(["O", "H", "H"], [[0, 0, 0], [.96, 0, 0], [-.3, .9, 0]])
    modes = enumerate_binding_modes(molecule, "heavy", required_anchor_indices=(2,), binding_kinds=("single",))
    assert len(modes) == 1 and modes[0]["anchors"] == (1,)


def test_region_uses_contact_endpoints_and_selects_all_periodic_images_of_an_atom():
    pose = {"site": {"surface_atoms": [{"index": 9}]}, "contacts": [
        {"surface_index": 0, "image": [0, 0, 0]},
        {"surface_index": 1, "image": [-1, 0, 0]},
    ]}
    assert pose_matches_region(pose, {0}, "any")
    assert not pose_matches_region(pose, {0}, "all")
    assert pose_matches_region(pose, {0, 1}, "all")
    pose["contacts"][1]["surface_index"] = 0
    assert pose_matches_region(pose, {0}, "all")
    assert not pose_matches_region(pose, {9}, "any")


def test_generated_cross_center_streams_obey_any_and_all_region_rules():
    molecule = Molecule(["O", "C", "O"], [[-1.3, 0, 0], [0, .4, 0], [1.3, 0, 0]])
    sites = [{"site_type": "ontop", "site_index": i + 1, "environment": "terrace",
              "coordinate": np.array([x, 0., 0.]), "normals": [np.array([0., 0., 1.])],
              "surface_atoms": [{"index": i, "image": [0, 0, 0], "element": "Cu",
                                 "coordinate": np.array([x, 0., 0.]), "target_distance": 2.}]}
             for i, x in enumerate((0., 2.6))]
    modes = enumerate_binding_modes(molecule, required_anchor_indices=(1, 3), binding_kinds=("cross_center",))
    options = SimpleNamespace(distance_scales=(1.,), azimuths=(0.,), tilts=(0.,), rolls=(0.,),
                              free_orientations=0, max_denticity=2, surface_region_indices=(1,),
                              surface_region_rule="any")
    poses = list(iter_binding_poses(molecule, sites, modes, options))
    assert poses
    assert all({edge["surface_index"] for edge in pose["contacts"]} == {0, 1} for pose in poses)
    options.surface_region_rule = "all"
    assert not list(iter_binding_poses(molecule, sites, modes, options))


def test_region_empty_strata_are_not_opened_to_test_the_stream_limit():
    molecule = Molecule(["O"], [[0, 0, 0]])
    sites = [{"site_type": "ontop", "site_index": index + 1,
              "environment": f"environment_{index}",
              "coordinate": np.array([index * 2.6, 0., 0.]),
              "normals": [np.array([0., 0., 1.])],
              "surface_atoms": [{"index": index, "image": [0, 0, 0], "element": "Cu",
                                 "coordinate": np.array([index * 2.6, 0., 0.]), "target_distance": 2.}]}
             for index in range(2)]
    options = SimpleNamespace(distance_scales=(1.,), azimuths=(0.,), tilts=(0.,), rolls=(0.,),
                              free_orientations=0, max_denticity=1,
                              surface_region_indices=(1,), surface_region_rule="any")
    modes = enumerate_binding_modes(molecule, binding_kinds=("single",))
    streams = pose_streams(molecule, sites, modes, options)
    assert len(streams) == 2
    assert all(pose_matches_region(pose, {0}) for stream in streams for pose in stream["generator"])
    options.surface_region_indices = (1, 2)
    with pytest.raises(ValueError, match="分层数超过总起点预算"):
        pose_streams(molecule, sites, modes, options, max_streams=1)


def test_expansion_maps_original_surface_selection_to_final_poscar(program, tmp_path):
    slab = Structure(Lattice.orthorhombic(8, 8, 20), ["Cu", "Ni"],
                     [[0, 0, 5], [2.6, 0, 5]], coords_are_cartesian=True)
    poscar = tmp_path / "表面 结构"
    Poscar(slab, sort_structure=False).write_file(poscar)
    molecule = tmp_path / "oxygen.xyz"
    molecule.write_text("1\nreference O atom\nO 0 0 0\n", encoding="utf-8")
    result = program.generate(poscar, str(molecule), tmp_path / "output", offline=True,
                              make_plot=False, repeat=(2, 1, 1), site_types=("ontop",),
                              options={"conformers": 1, "binding_kinds": ["single"],
                                       "surface_region_indices": [2], "surface_region_rule": "all",
                                       "off_symmetry": 0, "free_orientations": 0,
                                       "distance_scales": [1.], "azimuths": [0], "tilts": [0],
                                       "rolls": [0], "budget_per_stratum": 8})
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert metadata["input_files"]["poscar"]["sha256"] == hashlib.sha256(poscar.read_bytes()).hexdigest()
    assert metadata["input_files"]["molecule_file"]["sha256"] == hashlib.sha256(molecule.read_bytes()).hexdigest()
    assert metadata["software"]["version"] == "3.9"
    assert "adsorption_support/binding.py" in metadata["software"]["source_sha256"]
    assert metadata["input_slab_atom_count"] == 2
    assert metadata["input_surface_index_by_slab_index"] == [1, 1, 2, 2]
    with Path(result["csv"]).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    for row in rows:
        for contact in json.loads(row["expected_contacts"]):
            assert metadata["input_surface_index_by_poscar_index"][str(contact["surface_poscar_index"])] == 2


@pytest.mark.parametrize("update", [
    {"surface_region_indices": [-1]}, {"surface_region_indices": [1, 1]},
    {"surface_region_indices": [1.5]}, {"surface_region_rule": "first"},
    {"binding_kinds": []}, {"binding_kinds": ["triple"]},
    {"required_anchor_indices": [1, 2, 3]},
    {"pipeline": "legacy_grid_v2", "surface_region_indices": [1]},
])
def test_scope_parameters_fail_explicitly(update):
    with pytest.raises(ValueError):
        SamplingOptions.from_dict(update)


def test_out_of_range_surface_region_rejected_before_output(program, tmp_path):
    slab = Structure(Lattice.orthorhombic(8, 8, 20), ["Cu"], [[0, 0, 5]], coords_are_cartesian=True)
    path = tmp_path / "POSCAR"
    Poscar(slab).write_file(path)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="表面选区编号.*1"):
        program.generate(path, "CO2", output, offline=True, make_plot=False,
                         options={"surface_region_indices": [2]})
    assert not output.exists()


def test_out_of_range_required_anchor_is_not_silently_dropped():
    molecule = Molecule(["O"], [[0, 0, 0]])
    with pytest.raises(ValueError, match="必需同时结合"):
        enumerate_binding_modes(molecule, required_anchor_indices=(2,))


def test_cli_exposes_region_rule_and_required_anchor_group(program):
    args = program.parser().parse_args(["--cli", "CO2", "--surface-region-indices", "2", "7",
                                        "--surface-region-rule", "all", "--required-anchor-indices", "1", "3",
                                        "--binding-kinds", "cross_center"])
    assert args.surface_region_indices == [2, 7] and args.surface_region_rule == "all"
    assert args.required_anchor_indices == [1, 3] and args.binding_kinds == ["cross_center"]
