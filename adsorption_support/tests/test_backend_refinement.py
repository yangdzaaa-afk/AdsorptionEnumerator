"""Real SOAP and nonphysical ASE mechanics, without model-science claims."""

from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import shutil
import threading

from ase.calculators.calculator import Calculator, all_changes
import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Poscar
import pytest

from adsorption_support.backend_config import BackendOptions
from adsorption_support.descriptors import interface_features, select_diverse, shortlist_ledger, soap_distance
from adsorption_support.refinement import _groups, refine_result
from adsorption_support.energy import compare_model_rankings


@pytest.fixture(scope="module")
def program():
    spec = importlib.util.spec_from_file_location("backend_program", Path(__file__).resolve().parents[2] / "adsorption-C.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def slab():
    return Structure(Lattice([[5.2, 0, 0], [0, 5.2, 0], [0, 0, 16]]), ["Cu"] * 3,
                     [[0, 0, 3], [0, 0, 5], [0, 0, 7]], coords_are_cartesian=True,
                     site_properties={"selective_dynamics": [[False] * 3] * 3})


def candidate(i, coords, mode="single"):
    return {"candidate_id": i, "coords": coords, "binding_mode": mode, "surface_side": "top",
            "surface_atoms": [{"element": "Cu", "index": 2, "image": [0, 0, 0]}],
            "expected_contacts": [{"molecule_index": 0, "surface_index": 2, "image": [0, 0, 0]}]}


def test_real_soap_periodic_translation_and_orientation_sensitivity(slab):
    pytest.importorskip("dscribe")
    one = candidate(1, [[0, 0, 9], [0, 0, 10.2]])
    two = candidate(2, [[5.2, 0, 9], [5.2, 0, 10.2]])
    three = candidate(3, [[0, 0, 9], [1.2, 0, 9]])
    features, info = interface_features(slab, ["C", "O"], [one, two, three], n_max=3, l_max=3)
    assert info["periodic_axes"] == [True, True, False]
    assert soap_distance(features[0], features[1]) < 1e-6
    assert soap_distance(features[0], features[2]) > .01
    plan = select_diverse([one, two, three], features, 2)
    assert set(plan["indices"]) == {0, 2}


def test_small_budget_reports_uncovered_contact_classes(slab):
    pytest.importorskip("dscribe")
    rows = [candidate(1, [[0, 0, 9]]), candidate(2, [[1, 0, 9]], "free")]
    features, _ = interface_features(slab, ["O"], rows)
    assert len(select_diverse(rows, features, 1)["uncovered_classes"]) == 1


def small_run(program, tmp_path, slab, **kwargs):
    poscar = tmp_path / "POSCAR"
    Poscar(slab).write_file(poscar)
    return program.generate(poscar, "name:CO2", tmp_path / "run", offline=True, make_plot=False,
                            site_types=["ontop"], options={"conformers": 1, "off_symmetry": 0,
                            "free_orientations": 1, "max_denticity": 1, "budget_per_stratum": 4,
                            "distance_scales": [1.0], "max_candidates": 1000}, **kwargs)


def test_generation_integrates_joint_sites_and_soap_preserving_original_poscars(program, tmp_path, slab):
    pytest.importorskip("dscribe")
    result = small_run(program, tmp_path, slab, backend={"site_backends": ["native", "voronoi"], "selection_budget": 2})
    assert result["backend"]["status"] == "completed", result["backend"].get("error")
    assert len(result["backend"]["recommended"]) == 2
    meta = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert meta["site_backends"]["version"] == "periodic-site-union-1.1"
    assert meta["backend_refinement"]["status"] == "completed"
    assert meta["energy_model"] is None
    replay = program.parser().parse_args(meta["replay_argv"][3:])
    assert json.loads(replay.backend_json)["selection_budget"] == 2
    root = Path(result["backend"]["manifest"]).parent
    for item in result["backend"]["recommended"]:
        parsed = Poscar.from_file(root / item["file"], check_for_potcar=False).structure
        assert len(parsed) == len(slab) + 3
    moved = tmp_path / "moved"
    shutil.move(result["output"], moved)
    reopened = refine_result(moved, {"site_backends": ["native"], "selection_budget": 1})
    assert reopened["status"] == "completed", reopened.get("error")


def test_postprocess_startup_failure_leaves_a_reopenable_geometric_run(program, tmp_path, slab, monkeypatch):
    from adsorption_support.result_selection import load_run

    def fail(*_args, **_kwargs):
        raise RuntimeError("测试模型初始化失败")

    monkeypatch.setattr("adsorption_support.refinement.refine_result", fail)
    result = small_run(program, tmp_path, slab, backend={"site_backends": ["native"], "postprocess": True})
    assert result["stats"]["status"] == "completed" and result["files"]
    assert result["backend"]["status"] == "failed"
    assert program.cli_result_code(result) == 4
    reopened, rows, _ = load_run(result["output"])
    assert reopened["files"] == result["files"] and len(rows) == len(result["files"])
    assert reopened["backend"]["status"] == "failed"
    assert "测试模型初始化失败" in reopened["backend"]["error"]


def test_disabling_postprocess_preserves_joint_sites_without_soap_or_refinement(program, tmp_path, slab):
    result = small_run(program, tmp_path, slab, backend={"site_backends": ["native"], "postprocess": False})
    assert result["files"] and "backend" not in result
    meta = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert "backend_refinement" not in meta
    assert meta["site_backends"]["requested"] == ["native"]


class Harmonic(Calculator):
    implemented_properties = ["energy", "forces"]
    model_info = {"name": "nonphysical-test", "scope": "mechanics", "qualified": False}

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        target = self.atoms.positions.copy()
        target[:, 2] -= .05
        difference = self.atoms.positions - target
        self.results = {"energy": float(np.sum(difference ** 2)), "forces": -2 * difference}


@contextmanager
def factory(config):
    yield Harmonic()


def test_pre_relaxation_records_actual_contacts_trajectory_and_fixed_substrate(program, tmp_path, slab):
    pytest.importorskip("dscribe")
    result = small_run(program, tmp_path, slab)
    settings = {"site_backends": ["native"], "models": [{"kind": "mace", "path": "test-injection-only"}],
                "model_mode": "direct_relax", "selection_budget": 2, "relaxation_budget": 3, "relaxation": {"max_steps": 1, "fmax": .2}}
    log = []
    refined = refine_result(result["output"], settings, calculator_factory=factory, log=log.append)
    assert refined["status"] == "completed", refined.get("error")
    assert refined["models"][0]["name"] == "nonphysical-test"
    assert refined["candidates"] and refined["endpoint_groups"]
    assert refined["counts"]["model_energy_force_evaluations"] > 0
    assert any("ML 预弛豫 1/3" in line for line in log)
    root = Path(refined["manifest"]).parent
    for item in refined["candidates"]:
        trajectory = json.loads((root / item["trajectory"]).read_text(encoding="utf-8"))
        assert item["trajectory_frames"] == len(trajectory["trajectory"])
        np.testing.assert_allclose(trajectory["slab_coords"], slab.cart_coords)
        assert "actual_contacts" in item
        assert item["metrics"]["nearest_pair"]["distance"] > 0
    from adsorption_support.result_selection import export_selected, load_run
    from adsorption_support.result_catalog import view_rows
    from adsorption_support.viewer_scene import build_scene
    reopened, rows, _ = load_run(result["output"])
    endpoints = view_rows(rows, "endpoints")
    assert endpoints
    for row in endpoints:
        scene = build_scene(Path(result["output"]) / row["file"], Path(result["metadata"]), candidate=row)
        assert scene["contact_source"] == "geometric_inferred"
        assert len(scene["contacts"]) == len(row["expected_contacts"])
    assert reopened["active_refinement"] == root.name
    recommendations = json.loads((Path(result["output"]) / "recommendations.json").read_text(encoding="utf-8"))
    assert recommendations["recommended_count"] == len(refined["recommended"])
    assert recommendations["model_energy_force_evaluations"] == sum(item["trajectory_frames"] for item in refined["candidates"])
    selected = view_rows(rows, "recommended", active=reopened["active_refinement"])
    exported = export_selected(result["output"], selected, tmp_path / "small bundle", layout="directories")
    moved = tmp_path / "moved small bundle"
    shutil.move(exported["output"], moved)
    copied, copied_rows, _ = load_run(moved)
    assert copied["default_view"] == "all" and len(copied_rows) == len(selected)
    for row in copied_rows:
        scene = build_scene(moved / row["file"], moved / "metadata.json", candidate=row)
        expected = json.loads(row["expected_contacts"])
        assert len(scene["contacts"]) == len(expected)
        assert scene["contact_source"] == ("geometric_inferred" if row["structure_state"] == "pre_relaxed" else "expected_contact")


def test_model_feedback_respects_total_budget_and_keeps_parent_lineage(program, tmp_path, slab):
    pytest.importorskip("dscribe")
    result = small_run(program, tmp_path, slab)
    settings = {"site_backends": ["native"], "models": [{"kind": "mace", "path": "injected"}],
                "selection_budget": 3, "model_mode": "direct_relax", "relaxation_budget": 8, "adaptive_rounds": 1,
                "relaxation": {"max_steps": 0, "fmax": .2}}
    refined = refine_result(result["output"], settings, calculator_factory=factory)
    assert refined["status"] == "completed", refined.get("error")
    assert len(refined["candidates"]) <= 8
    children = [row for row in refined["candidates"] if row["adaptive_round"] > 0]
    assert children
    identifiers = {row["candidate_id"] for row in refined["candidates"]}
    root = Path(refined["manifest"]).parent
    for child in children:
        assert child["parent_candidate_id"] in identifiers
        assert child["mutation"]["method"].startswith("seeded")
        assert (root / child["adaptive_initial_file"]).is_file()


def test_failed_model_keeps_core_and_cancel_saves_state(program, tmp_path, slab):
    pytest.importorskip("dscribe")
    result = small_run(program, tmp_path, slab)
    refined = refine_result(result["output"], {"site_backends": ["native"],
                            "models": [{"kind": "mace", "path": "/missing/checkpoint"}]})
    assert refined["status"] == "completed"
    assert refined["model_routing"]["fallback"] == "geometry_only"
    assert not refined["models"]
    assert Path(result["metadata"]).is_file() and all(Path(p).is_file() for p in result["files"])
    stop = threading.Event()
    stop.set()
    cancelled = refine_result(result["output"], {"site_backends": ["native"]}, cancel_event=stop)
    assert cancelled["status"] == "cancelled"
    assert Path(cancelled["manifest"]).is_file()


def test_endpoint_grouping_checks_each_representative_without_transitive_chaining(slab):
    from pymatgen.core import Molecule
    rows = [candidate(i, [[0, 0, 9 + delta]]) for i, delta in enumerate([0, .003, .0045])]
    groups, _ = _groups(slab, Molecule(["O"], [[0, 0, 9]]), rows)
    assert groups == [[0], [1, 2]]


@pytest.mark.parametrize("value", [{"selection_budget": 0}, {"site_backends": ["missing"]},
                                   {"soap": {"unrecognized": 1}}, {"models": [{"kind": "mace"}]}])
def test_invalid_settings_fail_before_execution(value):
    with pytest.raises(ValueError):
        BackendOptions.from_dict(value)


def test_model_agreement_uses_relative_ranks_not_absolute_offsets():
    def table(values):
        return [{"candidate_id": i, "energy_eV": e, "status": "evaluated"} for i, e in enumerate(values)]
    first = compare_model_rankings([table([1, 2, 3]), table([103, 102, 101])])
    second = compare_model_rankings([table([-99, -98, -97]), table([3, 2, 1])])
    assert first == second
    assert first["candidates"][0]["rank_span"] == 1
    assert first["candidates"][0]["consensus_rank"] == .5
    assert first["calibrated_uncertainty"] is False


def test_model_agreement_retains_incomplete_cases_and_ties():
    first = [{"candidate_id": 1, "energy_eV": 1}, {"candidate_id": 2, "energy_eV": 1.000001}]
    tied = compare_model_rankings([first, first])
    assert tied["candidates"][0]["normalized_ranks"] == [.5, .5]
    partial = compare_model_rankings([first, first[:1]])
    assert partial["status"] == "partial"
    assert partial["incomplete_candidate_ids"] == [2]


def test_experimental_three_anchor_mapping_reaches_written_poscar(program, tmp_path, slab):
    molecule = tmp_path / "three.xyz"
    molecule.write_text("3\nsynthetic geometry regression\nO -1 0 0\nN 0 1 0\nO 1 0 0\n", encoding="utf-8")
    poscar = tmp_path / "POSCAR"
    Poscar(slab).write_file(poscar)
    result = program.generate(poscar, str(molecule), tmp_path / "three_run", offline=True, make_plot=False,
                              site_types=["ontop"], log=lambda _: None,
                              options={"experimental_multidentate": True, "max_denticity": 3,
                                       "binding_kinds": ["triple"], "required_anchor_indices": [1, 2, 3],
                                       "chemistry_policy": "geometry", "conformers": 1, "off_symmetry": 0,
                                       "free_orientations": 0, "distance_scales": [1.],
                                       "budget_per_stratum": 4, "max_candidates": 100})
    meta = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert meta["scientific_defaults_version"] == "unified-science-4.2"
    ledger = [json.loads(line) for line in Path(meta["candidate_ledger"]).read_text(encoding="utf-8").splitlines()]
    retained = [row for row in ledger if row["file"]]
    assert retained
    assert any(len({(c["surface_index"], tuple(c["image"])) for c in row["expected_contacts"]}) == 2 for row in retained)
    for row in retained:
        written = Poscar.from_file(Path(result["output"]) / row["file"], check_for_potcar=False).structure
        assert len(row["expected_contacts"]) == 3
        for edge in row["expected_contacts"]:
            point = written[edge["surface_poscar_index"] - 1].coords + np.array(edge["image"]) @ written.lattice.matrix
            atom = written[edge["molecule_poscar_index"] - 1].coords
            assert np.linalg.norm(point - atom) > 1e-4


def test_large_ledger_shortlist_has_fixed_coordinate_memory_and_keeps_strata(tmp_path):
    path = tmp_path / "ledger.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for i in range(5000):
            row = candidate(i, [[0, 0, 9]], mode=f"mode_{i % 7}")
            row.update(file=f"candidate_{i}.vasp", reason=None, conformer_id=i % 3)
            handle.write(json.dumps(row) + "\n")
    rows, info = shortlist_ledger(path, 42, seed=6)
    again, _ = shortlist_ledger(path, 42, seed=6)
    assert rows == again
    assert len(rows) == 42 and info["source_count"] == 5000
    assert info["stratum_count"] == 21 and info["uncovered_stratum_count"] == 0
    assert info["coordinate_record_memory_bound"] == 42


def test_backend_config_paths_are_relative_and_venv_python_symlink_is_preserved(tmp_path):
    from adsorption_support.backend_config import load_backend_config
    config = tmp_path / "backend.json"
    config.write_text(json.dumps({"models": [{"kind": "mace", "path": "weights/model", "python": "venv/bin/python"}]}), encoding="utf-8")
    result = load_backend_config(config)
    assert result.models[0]["path"] == str(tmp_path / "weights/model")
    assert result.models[0]["python"] == str(tmp_path / "venv/bin/python")


def test_batch_does_not_report_model_failure_as_completed(tmp_path):
    from adsorption_support.tasks import run_queue
    calls = []
    def generate(**config):
        calls.append(config["adsorbate"])
        return {"stats": {"status": "completed"}, "output": config["output"],
                "backend": {"status": "failed" if len(calls) == 1 else "completed"}}
    result = run_queue(["CO", "CO2"], {"poscar": "POSCAR", "output": str(tmp_path)}, generate)
    assert calls == ["CO", "CO2"]
    assert result["status"] == "completed_with_errors"
    assert [row["status"] for row in result["items"]] == ["backend_incomplete", "completed"]
