"""The experimental search shares placement, strict checks and raw-pose budgets."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import threading

from ase.build import fcc111
import numpy as np
from pymatgen.core import Molecule
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar
import pytest
from scipy.spatial.distance import pdist

from adsorption_support.binding import iter_binding_poses
from adsorption_support.tests.test_binding import atom, options, site


@pytest.fixture(scope="module")
def program():
    path = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("progressive_pipeline_program", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source(tmp_path):
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(1, 1, 3), vacuum=8.))
    slab.add_site_property("selective_dynamics", [[False] * 3, [True] * 3, [True] * 3])
    path = tmp_path / "POSCAR"
    Poscar(slab).write_file(path)
    return path


def parameters(**updates):
    return {"search_strategy": "adaptive", "conformers": 1, "off_symmetry": 0,
            "binding_kinds": ["single", "free"], "max_denticity": 1,
            "distance_policy": "auto", "distance_scales": [.9, 1., 1.1],
            "budget_per_stratum": 16, "max_candidates": 32, "free_orientations": 8, **updates}


def read_result(result):
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    records = [json.loads(line) for line in Path(metadata["candidate_ledger"]).read_text(encoding="utf-8").splitlines()]
    return metadata, records


def test_budget_smaller_than_strata_is_partial_coverage_not_an_exception(program, tmp_path):
    poscar = source(tmp_path)
    settings = parameters(max_candidates=1)
    with pytest.raises(ValueError, match="分层"):
        program.generate(poscar, "smiles:O", tmp_path / "stable", offline=True, optimize=False,
                         make_plot=False, site_types=["ontop"],
                         options={**settings, "search_strategy": "stratified"}, log=lambda _: None)
    result = program.generate(poscar, "smiles:O", tmp_path / "adaptive", offline=True, optimize=False,
                              make_plot=False, site_types=["ontop"], options=settings, log=lambda _: None)
    metadata, records = read_result(result)
    search = metadata["adaptive_search"]
    assert metadata["scientific_defaults_version"] == "periodic-adaptive-search-1.1+quality-1"
    assert result["stats"]["sampled"] == search["sampled"] == 1
    assert search["stream_count"] > 1 and search["unvisited_streams"] == search["stream_count"] - 1
    assert not search["coverage_complete"] and not search["search_converged"]
    assert not search["energy_signal_used"] and not search["confidence_estimated"]
    assert search["stop_reason"] == "budget" and search["pending_stream"] is None
    assert len(metadata["sampling_coverage"]) == search["stream_count"]
    assert {row["sampled_id"] for row in records} == {1}
    assert all(row["sampling_decision"]["phase"] == "coarse" for row in records)
    replay = program.parser().parse_args(metadata["replay_argv"][3:])
    assert replay.search_strategy == "adaptive"


@pytest.mark.parametrize("budget", [8, 32])
def test_actual_feedback_and_coverage_ledger_share_the_raw_pose_budget(program, tmp_path, budget):
    result = program.generate(source(tmp_path), "smiles:N", tmp_path / "output", offline=True,
                              optimize=False, make_plot=False, site_types=["ontop"],
                              options=parameters(max_candidates=budget), log=lambda _: None)
    metadata, records = read_result(result)
    search, coverage = metadata["adaptive_search"], metadata["sampling_coverage"]
    assert 0 < search["sampled"] == result["stats"]["sampled"] <= budget
    assert sum(row["sampled"] for row in coverage) == search["sampled"]
    assert sum(row["adaptive_budget"]["novel"] for row in coverage) == search["novel"]
    assert sum(search["phase_counts"].values()) == search["sampled"]
    assert len({row["sampled_id"] for row in records}) == search["sampled"]
    assert all(row["allocation"] == row["sampled"] <= row["adaptive_budget"]["cap"] for row in coverage)
    assert all(row["budget_reached"] == (row["sampled"] >= 16) for row in coverage)
    assert not metadata["surface_optimized"] and not metadata["adsorption_energy_calculated"]
    assert not metadata.get("backend_refinement")


@pytest.mark.parametrize("kind", ["single", "free"])
def test_sampled_matrices_replay_the_actual_anchored_and_free_coordinates(kind):
    molecule = Molecule(["N", "H", "H", "H"], [[0., 0., 0.], [1., 0., .3], [-.3, .9, .3], [-.3, -.9, .3]])
    normal = np.array([.2, -.3, 1.])
    normal /= np.linalg.norm(normal)
    surface = site([atom(0, [0., 0., 0.])], normals=[normal])
    mode = {"kind": kind, "anchors": (0,) if kind == "single" else (), "denticity": int(kind == "single")}
    poses = list(iter_binding_poses(molecule, [surface], [mode],
        options(search_strategy="adaptive", budget_per_stratum=8, max_candidates=8,
                free_orientations=8), seed=17))
    assert len(poses) == 8
    for index, pose in enumerate(poses):
        transform = pose["orientation"]
        rotation = np.array(transform["rotation_matrix_cartesian"])
        predicted = (molecule.cart_coords - transform["reference_center"]) @ rotation.T + transform["translation_cartesian"]
        np.testing.assert_allclose(predicted, pose["coords"], atol=1e-12)
        np.testing.assert_allclose(pdist(pose["coords"]), pdist(molecule.cart_coords), atol=1e-12)
        assert transform["sampling"]["schema_version"] == "progressive-orientation-1"
        assert transform["sampling"]["sequence_index"] == index
        assert pose["azimuth"] is None and pose["tilt"] is None and pose["roll"] is None


@pytest.mark.parametrize("kind", ["single", "free"])
def test_larger_stream_budget_keeps_the_entire_existing_pose_prefix(kind):
    molecule = Molecule(["O", "H", "H"], [[0, 0, 0], [.96, 0, 0], [-.25, .92, 0]])
    mode = {"kind": kind, "anchors": (0,) if kind == "single" else (), "denticity": int(kind == "single")}
    def poses(count):
        return list(iter_binding_poses(molecule, [site([atom(0, [0, 0, 0])])], [mode],
            options(search_strategy="adaptive", budget_per_stratum=count, max_candidates=64,
                    free_orientations=count), seed=4))
    short, long = poses(5), poses(12)
    assert len(short) == 5 and len(long) == 12
    for before, after in zip(short, long, strict=False):
        np.testing.assert_array_equal(before["coords"], after["coords"])
        assert before["orientation"] == after["orientation"]


@pytest.mark.parametrize("kind", ["single", "free"])
@pytest.mark.parametrize("linear", [False, True])
@pytest.mark.parametrize("normal", [[0., 0., 1.], [.2, -.3, 1.]])
def test_reference_prefix_protects_both_macro_orientations_before_sobol(kind, linear, normal):
    molecule = (Molecule(["O", "C", "O"], [[-1.2, 0, 0], [0, 0, 0], [1.2, 0, 0]]) if linear else
                Molecule(["O", "H", "H"], [[0, 0, 0], [.96, 0, 0], [-.25, .92, 0]]))
    normal = np.asarray(normal, dtype=float)
    normal /= np.linalg.norm(normal)
    mode = {"kind": kind, "anchors": (0,) if kind == "single" else (), "denticity": int(kind == "single")}
    poses = list(iter_binding_poses(molecule, [site([atom(0, [0, 0, 0])], normals=[normal])], [mode],
        options(search_strategy="adaptive", budget_per_stratum=5, max_candidates=5,
                free_orientations=5), seed=4))
    alignments = []
    for pose in poses[:2]:
        points = pose["coords"]
        _, _, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=True)
        axis = axes[0] if linear else axes[-1]
        alignments.append(abs(float(axis @ normal)))
        assert pose["orientation"]["sampling"]["sampler"] == "geometry_reference"
    np.testing.assert_allclose(sorted(alignments), [0., 1.], atol=1e-12)
    assert [pose["orientation"]["sampling"]["sobol_sequence_index"] for pose in poses[2:]] == [0, 1, 2]


@pytest.mark.parametrize("kind", ["single", "free"])
@pytest.mark.parametrize("linear", [False, True])
def test_atomic_and_linear_degrees_of_freedom_are_reduced_at_placement(kind, linear):
    molecule = Molecule(["C", "O"], [[0, 0, 0], [1.1, .3, .4]]) if linear else Molecule(["O"], [[0, 0, 0]])
    mode = {"kind": kind, "anchors": (0,) if kind == "single" else (), "denticity": int(kind == "single")}
    poses = list(iter_binding_poses(molecule, [site([atom(0, [0, 0, 0])])], [mode],
        options(search_strategy="adaptive", budget_per_stratum=6, max_candidates=6,
                free_orientations=6), seed=3))
    assert len(poses) == (6 if linear else 1)
    assert {pose["orientation"]["sampling"]["manifold"] for pose in poses} == ({"sphere"} if linear else {"identity"})


def test_repair_variants_earn_only_one_raw_pose_and_one_novelty_credit(program, tmp_path, monkeypatch):
    from adsorption_support.screening import ContactScreen
    original = ContactScreen.variants
    def repeated(self, pose, symbols, **kwargs):
        for variant in original(self, pose, symbols, **kwargs):
            yield variant
            yield {**deepcopy(variant), "repair": {"method": "nonphysical_duplicate_test_variant"}}
    monkeypatch.setattr(ContactScreen, "variants", repeated)
    result = program.generate(source(tmp_path), "C", tmp_path / "output", offline=True, optimize=False,
                              make_plot=False, site_types=["ontop"],
                              options=parameters(max_candidates=1, chemistry_policy="geometry",
                                                 binding_kinds=["single"], anchors="1"), log=lambda _: None)
    metadata, _ = read_result(result)
    assert result["stats"]["sampled"] == 1 and result["stats"]["attempted"] == 2
    assert metadata["adaptive_search"]["sampled"] == metadata["adaptive_search"]["novel"] == 1
    assert metadata["adaptive_search"]["duplicate"] == 1


def test_cancel_finishes_feedback_before_publishing_the_partial_search(program, tmp_path):
    stop = threading.Event()
    def progress(done, total, counts):
        if counts.get("sampled") == 10:
            stop.set()
    result = program.generate(source(tmp_path), "smiles:O", tmp_path / "output", offline=True,
                              optimize=False, make_plot=False, site_types=["ontop"],
                              options=parameters(), progress=progress, cancel_event=stop, log=lambda _: None)
    metadata, _ = read_result(result)
    assert result["stats"]["status"] == "cancelled" and result["stats"]["sampled"] == 10
    assert metadata["adaptive_search"]["sampled"] == 10
    assert metadata["adaptive_search"]["pending_stream"] is None
    assert metadata["adaptive_search"]["stop_reason"] == "cancelled"
