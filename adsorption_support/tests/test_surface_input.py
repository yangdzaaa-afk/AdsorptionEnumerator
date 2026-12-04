"""Surface applicability and filename-independent POSCAR integration checks."""

import importlib.util
import json
from pathlib import Path

from ase.build import bulk, fcc111
import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar
import pytest
from scipy.spatial.transform import Rotation

from adsorption_support.geometry import SamplingOptions
from adsorption_support.surface_input import inspect_surface, read_surface_structure


@pytest.fixture(scope="module")
def program():
    path = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("surface_input_program", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _small(**updates):
    return {"conformers": 1, "anchors": "1", "max_denticity": 1,
            "distance_scales": [1.], "off_symmetry": 0, "free_orientations": 0,
            "azimuths": [0], "tilts": [0], "rolls": [0], "budget_per_stratum": 1,
            **updates}


def test_conventional_fcc_bulk_has_no_planar_vacuum():
    slab = AseAtomsAdaptor.get_structure(bulk("Cu", cubic=True, a=3.6))
    with pytest.raises(ValueError, match="无真空体相.*geometry_mode=manual"):
        inspect_surface(slab)
    report = inspect_surface(slab, mode="manual")
    assert report["status"] == "no_planar_vacuum"
    assert report["largest_covalent_clearance_angstrom"] == 0
    assert report["projected_cell_height_angstrom"] == pytest.approx(3.6)
    assert report["largest_periodic_center_gap_angstrom"] == pytest.approx(1.8)
    assert report["user_override"] is True


def test_slab_preflight_is_covariant_and_retains_actual_vacuum_measurements():
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=8))
    reference = inspect_surface(slab)
    matrix = Rotation.from_euler("xyz", [31, 24, 79], degrees=True).as_matrix()
    rotated = Structure(Lattice(slab.lattice.matrix @ matrix.T), slab.species,
                        slab.cart_coords @ matrix.T + [1.2, -.3, 4.6], coords_are_cartesian=True)
    actual = inspect_surface(rotated)
    assert actual["status"] == "planar_vacuum_found"
    for key in ("projected_cell_height_angstrom", "largest_periodic_center_gap_angstrom",
                "slab_center_span_angstrom", "largest_covalent_clearance_angstrom"):
        assert actual[key] == pytest.approx(reference[key])
    assert reference["largest_periodic_center_gap_angstrom"] == pytest.approx(16.)
    np.testing.assert_allclose(actual["normal"], matrix @ reference["normal"], atol=1e-9)


def test_narrow_vacuum_is_labeled_with_evidence_and_manual_mode_is_explicit():
    slab = Structure(Lattice(np.diag([4., 4., 7.])), ["Cu", "Cu", "Cu"],
                     [[0, 0, 0], [0, 0, 1.5], [0, 0, 3]], coords_are_cartesian=True)
    report = inspect_surface(slab, mode="manual")
    assert report["status"] == "narrow_planar_vacuum"
    assert report["largest_covalent_clearance_angstrom"] == pytest.approx(1.36)
    assert report["warnings"]
    assert report["user_override"]
    assert inspect_surface(slab, mode="manual")["user_override"]
    with pytest.raises(ValueError, match="基底适用模式"):
        SamplingOptions.from_dict({"geometry_mode": "pore"})


@pytest.mark.parametrize("name", ["POSCAR", "CONTCAR", "表面结构", "表面 输入.dat"])
def test_poscar_content_preserves_structure_for_arbitrary_names(tmp_path, name):
    directory = tmp_path / "中文 目录"
    directory.mkdir()
    slab = Structure(Lattice([[5, 0, 0], [1, 5, 0], [.3, .1, 20]]), ["Cu", "Ni"],
                     [[.2, .3, 5], [2.4, 2.1, 5.4]], coords_are_cartesian=True,
                     site_properties={"selective_dynamics": [[False, True, False], [True, False, True]]})
    path = directory / name
    Poscar(slab).write_file(path)
    actual = read_surface_structure(path)
    np.testing.assert_allclose(actual.lattice.matrix, slab.lattice.matrix)
    np.testing.assert_allclose(actual.cart_coords, slab.cart_coords)
    assert actual.species == slab.species
    np.testing.assert_array_equal(actual.site_properties["selective_dynamics"], slab.site_properties["selective_dynamics"])


def test_public_generation_loads_extensionless_chinese_poscar_and_records_preflight(program, tmp_path):
    poscar = tmp_path / "表面结构"
    slab = Structure(Lattice(np.diag([5., 5., 20.])), ["Ni"], [[.5, .5, 5]],
                     coords_are_cartesian=True, site_properties={"selective_dynamics": [[False, True, False]]})
    Poscar(slab).write_file(poscar)
    result = program.generate(poscar, "O", tmp_path / "output", offline=True,
                              site_types=["ontop"], optimize=False, make_plot=False, options=_small())
    meta = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert meta["surface_preflight"]["status"] == "planar_vacuum_found"
    assert result["files"]
    written = Poscar.from_file(result["files"][0], check_for_potcar=False)
    np.testing.assert_allclose(written.structure[0].coords, slab[0].coords)
    np.testing.assert_array_equal(written.selective_dynamics[0], [False, True, False])


def test_public_generation_rejects_bulk_before_output_and_cli_returns_input_error(program, tmp_path):
    poscar = tmp_path / "POSCAR"
    Poscar(AseAtomsAdaptor.get_structure(bulk("Cu", cubic=True, a=3.6))).write_file(poscar)
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="无真空体相"):
        program.generate(poscar, "O", output, offline=True, make_plot=False, options=_small())
    assert not output.exists()
    code = program.cli(["--cli", "--poscar", str(poscar), "--adsorbate", "O", "--offline",
                        "--no-plot", "--output-dir", str(output)])
    assert code == 2
    assert not output.exists()
    assert program.parser().parse_args(["--geometry-mode", "manual"]).geometry_mode == "manual"


def test_six_free_rotations_are_replayable_from_final_poscars_and_coverage(program, tmp_path, monkeypatch):
    from adsorption_support import pipeline

    reference = np.array([[0., 0., 0.], [.96, 0., 0.], [-.24, .93, 0.]])
    molecule = tmp_path / "water.xyz"
    molecule.write_text("3\nreference water\nO 0 0 0\nH .96 0 0\nH -.24 .93 0\n", encoding="utf-8")
    poscar = tmp_path / "POSCAR"
    Poscar(Structure(Lattice(np.diag([12., 12., 24.])), ["Cu"], [[6, 6, 5]],
                     coords_are_cartesian=True)).write_file(poscar)
    monkeypatch.setattr(pipeline, "enumerate_binding_modes", lambda *args, **kwargs: [
        {"kind": "free", "anchors": (), "denticity": 0, "priority": 1}])
    result = program.generate(poscar, str(molecule), tmp_path / "free", offline=True,
                              site_types=["ontop"], optimize=False, make_plot=False,
                              options=_small(free_orientations=6, budget_per_stratum=6))
    meta = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert result["stats"]["accepted"] == 6
    coverage = meta["sampling_coverage"][0]
    assert coverage["observed_free_orientation_count"] == 6
    assert len(coverage["observed_free_quaternions_xyzw"]) == 6
    assert coverage["observed_orientations"] == []
    records = [json.loads(line) for line in Path(meta["candidate_ledger"]).read_text(encoding="utf-8").splitlines()]
    indices = np.array(meta["adsorbate_poscar_indices"]) - 1
    for row in records:
        orientation = row["orientation"]
        matrix = np.array(orientation["rotation_matrix_cartesian"])
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-10)
        assert np.linalg.det(matrix) == pytest.approx(1.)
        replayed = ((reference - orientation["reference_center"]) @ matrix.T
                    + orientation["translation_cartesian"])
        structure = Poscar.from_file(Path(result["output"]) / row["file"], check_for_potcar=False).structure
        np.testing.assert_allclose(structure.cart_coords[indices], replayed, atol=1e-8)
        nearest = row["nearest_pair"]
        anchor = structure[nearest["molecule_poscar_index"] - 1].coords
        target = (structure[nearest["surface_poscar_index"] - 1].coords
                  + np.array(nearest["image"]) @ structure.lattice.matrix)
        assert np.linalg.norm(anchor - target) == pytest.approx(nearest["distance"], abs=1e-8)
        assert orientation["sampling"]["root_seed"] == program.DEFAULT_SEED
