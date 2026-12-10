import csv
import importlib.util
import json
from pathlib import Path
import threading

from ase.build import fcc111
import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar
import pytest


@pytest.fixture(scope="module")
def program():
    script = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("periodic_under_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def setup(tmp_path):
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(1, 1, 3), vacuum=8.))
    slab.add_site_property("selective_dynamics", [[False] * 3, [True] * 3, [True] * 3])
    path = tmp_path / "POSCAR"
    Poscar(slab).write_file(path)
    return path, slab


def small(**kwargs):
    return {"conformers": 1, "azimuths": [0], "tilts": [0, 90], "rolls": [0],
            "off_symmetry": 0, "free_orientations": 1, "budget_per_stratum": 4,
            "max_candidates": 1000, **kwargs}


def test_default_pipeline_saves_periodic_contacts_and_lineage(program, tmp_path):
    poscar, slab = setup(tmp_path)
    result = program.generate(poscar, "CO2", tmp_path / "run", offline=True,
                              make_plot=False, options=small())
    meta = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert meta["schema_version"] == "adsorption-enumerator-3.2"
    assert meta["surface_optimized"] is False
    assert meta["adsorption_energy_calculated"] is False
    assert meta["site_counts"]["hollow"] == 2
    assert meta["effective_config"]["poscar"] == str(poscar.resolve())
    assert meta["effective_config"]["options"]["budget_per_stratum"] == 4
    assert "_surface_input_indices" not in meta["effective_config"]["options"]
    assert meta["input_files"]["poscar"]["sha256"]
    replay = program.parser().parse_args(meta["replay_argv"][3:])
    assert replay.poscar == str(poscar.resolve())
    assert replay.offline and replay.no_plot and replay.budget_per_stratum == 4
    rows = read_csv(result["csv"])
    assert rows
    all_rows = rows + read_csv(result["rejections_csv"])
    assert len(all_rows) == result["stats"]["attempted"]
    assert len(read_csv(result["membership"])) == result["stats"]["attempted"]
    ledger = [json.loads(line) for line in Path(meta["candidate_ledger"]).read_text(encoding="utf-8").splitlines()]
    assert len(ledger) == result["stats"]["attempted"]
    assert any(any(edge["image"] != [0, 0, 0] for edge in item["expected_contacts"]) for item in ledger)
    adsorbate_indices = [i - 1 for i in meta["adsorbate_poscar_indices"]]
    substrate_indices = [i - 1 for i in meta["substrate_poscar_indices"]]
    for file in result["files"][:4]:
        structure = Poscar.from_file(file, check_for_potcar=False).structure
        distances = slab.lattice.get_all_distances(
            structure.frac_coords[substrate_indices], slab.frac_coords)
        np.testing.assert_allclose(np.diag(distances), 0., atol=1e-8)
        np.testing.assert_array_equal(structure.site_properties["selective_dynamics"][:len(slab)],
                                      slab.site_properties["selective_dynamics"])
        coords = structure.cart_coords[adsorbate_indices]
        assert np.linalg.norm(coords[0] - coords[1]) == pytest.approx(1.178658, abs=.02)
    assert len(meta["sampling_coverage"]) > 1


def test_budget_insufficient_for_strata_records_partial_coverage(program, tmp_path):
    poscar, _ = setup(tmp_path)
    result = program.generate(poscar, "CO2", tmp_path / "run", offline=True,
                              make_plot=False, options=small(max_candidates=1))
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert result["stats"]["sampled"] == 1
    assert any(row["sampled"] == 0 for row in metadata["sampling_coverage"])


def test_cancel_saves_real_sample_and_repair_counts(program, tmp_path):
    poscar, _ = setup(tmp_path)
    stop = threading.Event()

    def progress(done, total, stats):
        if done >= 10:
            stop.set()

    result = program.generate(poscar, "CO2", tmp_path / "run", offline=True,
                              make_plot=False, options=small(budget_per_stratum=12),
                              cancel_event=stop, progress=progress)
    assert result["stats"]["status"] == "cancelled"
    assert result["stats"]["sampled"] == 10
    assert result["stats"]["attempted"] >= 10


def test_approximate_membership_retains_both_poscars(program, tmp_path, monkeypatch):
    from adsorption_support import pipeline
    poscar, _ = setup(tmp_path)

    def streams(conformer, sites, modes, options, seed, **kwargs):
        site = next(site for site in sites if site["site_type"] == "ontop")
        atom = site["surface_atoms"][0]
        coords = np.array([atom["coordinate"] + 2 * site["normals"][0]])
        contact = {"molecule_index": 0, "surface_index": atom["index"],
                   "image": atom["image"], "target_distance": 2.,
                   "interval": [1.8, 2.3], "contact_type": "single_center"}
        pose = {"coords": coords, "site": site, "mode": {"kind": "single", "anchors": (0,)},
                "contacts": [contact], "normal": site["normals"][0], "flags": []}
        return [{"key": ("test", "single", (0,), 0), "site_count": 1,
                 "generator": iter([pose, dict(pose, coords=coords + [.02, 0, 0])])}]

    monkeypatch.setattr(pipeline, "pose_streams", streams)
    result = program.generate(poscar, "C", tmp_path / "run", offline=True, make_plot=False,
                              options=small(similarity_tol=.1))
    assert result["stats"]["accepted"] == 2
    assert result["stats"]["similarity"] == 1
    assert result["stats"]["duplicate"] == 0
    rows = read_csv(result["csv"])
    assert rows[1]["approximate_representative"] == rows[0]["file"]
    assert all(Path(file).is_file() for file in result["files"])
    from adsorption_support.curation import curate_run
    original_bytes = {file: Path(file).read_bytes() for file in result["files"]}
    curated = curate_run(result["output"], tolerance=.1, log=lambda _: None)
    assert len(curated["files"]) == 1
    assert json.loads(Path(curated["metadata"]).read_text(encoding="utf-8"))["curation"]["contact_aware"]
    assert all(Path(file).read_bytes() == content for file, content in original_bytes.items())


def test_both_faces_keep_distinct_candidates_without_global_plane_rejection(program, tmp_path):
    poscar, _ = setup(tmp_path)
    result = program.generate(poscar, "C", tmp_path / "both", offline=True, make_plot=False,
                              options=small(surface_side="both", budget_per_stratum=1))
    rows = read_csv(result["csv"])
    assert {row["surface_side"] for row in rows} == {"top", "bottom"}


def test_cancelled_preparation_writes_cancelled_report(program, tmp_path):
    poscar, _ = setup(tmp_path)
    stop = threading.Event()
    stop.set()
    result = program.generate(poscar, "C", tmp_path / "cancelled", offline=True,
                              make_plot=False, options=small(), cancel_event=stop)
    assert result["stats"]["status"] == "cancelled"
    assert result["files"] == []
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert metadata["cancelled_during"] == "preparation"
    assert metadata["effective_config"]["adsorbate"] == "C"
    assert metadata["replay_argv"][2] == "--cli"


def test_off_symmetry_anchor_remains_off_center_in_written_poscar(program, tmp_path):
    slab = Structure(Lattice(np.diag([2.6, 2.6, 20.])), ["Cu"], [[0, 0, 5]],
                     coords_are_cartesian=True)
    poscar = tmp_path / "POSCAR_square"
    Poscar(slab).write_file(poscar)
    result = program.generate(
        poscar, "O", tmp_path / "off_center", site_types=["hollow"],
        offline=True, optimize=False, make_plot=False,
        options=small(anchors="1", max_denticity=1, off_symmetry=2,
                      free_orientations=0, distance_scales=[1.], budget_per_stratum=24),
    )
    rows = read_csv(result["csv"])
    off_center = [row for row in rows if row["site_type"] == "off_symmetry"]
    assert len(off_center) >= 2
    actual_positions = []
    for row in off_center:
        structure = Poscar.from_file(Path(result["output"]) / row["file"],
                                     check_for_potcar=False).structure
        anchor = structure[int(row["anchor_poscar_index"]) - 1].coords
        reference = np.array(json.loads(row["reference_position"]))
        np.testing.assert_allclose(anchor[:2], reference[:2], atol=1e-9)
        np.testing.assert_allclose(anchor, json.loads(row["actual_anchor_positions"])[0], atol=1e-9)
        assert not np.allclose(anchor[:2] % 2.6, [1.3, 1.3], atol=1e-4)
        actual_positions.append(anchor[:2])
    assert any(np.linalg.norm(point - actual_positions[0]) > 1e-4 for point in actual_positions[1:])


def test_cross_boundary_cif_keeps_h2_bond_in_final_poscar(program, tmp_path):
    from ase import Atoms
    from ase.io import write

    molecule_path = tmp_path / "boundary_h2.cif"
    write(molecule_path, Atoms("H2", scaled_positions=[[.037, .5, .5], [.963, .5, .5]],
                              cell=[10, 10, 10], pbc=True), format="cif")
    slab = Structure(Lattice(np.diag([4., 4., 20.])), ["Cu"], [[0, 0, 5]],
                     coords_are_cartesian=True)
    poscar = tmp_path / "POSCAR"
    Poscar(slab).write_file(poscar)
    result = program.generate(
        poscar, str(molecule_path), tmp_path / "cif_import", site_types=["ontop"],
        offline=True, optimize=False, make_plot=False,
        options=small(anchors="1", max_denticity=1, free_orientations=0,
                      distance_scales=[1.], budget_per_stratum=4),
    )
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert metadata["molecular_input_provenance"]["component"] == 1
    indices = [index - 1 for index in metadata["adsorbate_poscar_indices"]]
    assert result["files"]
    for path in result["files"]:
        coordinates = Poscar.from_file(path, check_for_potcar=False).structure.cart_coords[indices]
        assert np.linalg.norm(coordinates[0] - coordinates[1]) == pytest.approx(.74, abs=1e-8)


def test_left_handed_input_keeps_output_contact_images_and_surface_side(program, tmp_path):
    poscar = tmp_path / "POSCAR_left_handed"
    poscar.write_text("left handed square\n1\n-2.6 0 0\n0 2.6 0\n0 0 20\n"
                      "Cu\n1\nSelective dynamics\nCartesian\n0.3 0.4 5 F T F\n", encoding="utf-8")
    result = program.generate(
        poscar, "O", tmp_path / "left_handed", offline=True, optimize=False, make_plot=False,
        options=small(anchors="1", max_denticity=1, free_orientations=0,
                      distance_scales=[1.], budget_per_stratum=1),
    )
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    np.testing.assert_array_equal(metadata["input_cell_basis_transform"], np.diag([-1, 1, 1]))
    np.testing.assert_allclose(metadata["surface_normal"], [0, 0, 1], atol=1e-9)
    rows = read_csv(result["csv"])
    assert rows and any(any(edge["image"] != [0, 0, 0]
                            for edge in json.loads(row["expected_contacts"])) for row in rows)
    for row in rows:
        parsed = Poscar.from_file(Path(result["output"]) / row["file"], check_for_potcar=False)
        structure = parsed.structure
        assert np.linalg.det(structure.lattice.matrix) > 0
        substrate_index = metadata["substrate_poscar_indices"][0] - 1
        np.testing.assert_allclose(structure[substrate_index].coords, [.3, .4, 5], atol=1e-9)
        np.testing.assert_array_equal(parsed.selective_dynamics[substrate_index], [False, True, False])
        distances = []
        for edge in json.loads(row["expected_contacts"]):
            anchor = structure[edge["molecule_poscar_index"] - 1].coords
            center = (structure[edge["surface_poscar_index"] - 1].coords
                      + np.array(edge["image"]) @ structure.lattice.matrix)
            distances.append(np.linalg.norm(anchor - center))
        np.testing.assert_allclose(distances, json.loads(row["contact_distances"]), atol=1e-9)
