"""Cost controls and counterexamples to selection by initial energy alone."""

from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
import pytest

from adsorption_support.backend_config import BackendOptions
from adsorption_support.refinement import refine_result
from adsorption_support.runtime_budget import ModelEvaluationBudget
from adsorption_support.selection_groups import search_plan
from adsorption_support.single_point import reselect_result
from adsorption_support.tests.test_single_point import CoordinateScore, geometric_run, options, independent_mechanics_routing  # noqa: F401


@pytest.mark.parametrize("strategy,budget", [("geometry", 20), ("geometry_ml", 2), ("full_ml", 3), ("geometry_ml", 0)])
def test_strategies_bound_actual_calls_and_preserve_unknown_candidates(tmp_path, strategy, budget):
    if strategy != "geometry" and budget:
        pytest.importorskip("dscribe")
    result = geometric_run(tmp_path / "source")
    calls = []
    @contextmanager
    def factory(config):
        assert strategy != "geometry" and budget > 0
        class Counting(CoordinateScore):
            def calculate(self, *args, **kwargs):
                calls.append(config.get("name", "primary"))
                super().calculate(*args, **kwargs)
        yield Counting()
    record = refine_result(result["output"], {**options(), "screening_strategy": strategy,
        "model_evaluation_budget": budget, "research_goal": "training_data"}, calculator_factory=factory)
    assert record["status"] == "completed", record.get("error")
    assert record["recommended"]
    assert len(calls) <= budget
    assert record["model_evaluation_budget"]["attempts"] == len(calls)
    assert sum(row["status"] == "not_evaluated" for row in record["candidates"]) == len(result["files"])-len(calls)
    assert all(row["energy_eV"] is None if "energy_eV" in row else True for row in record["candidates"] if row["status"] == "not_evaluated")
    if strategy == "geometry_ml":
        assert len(calls) <= record["settings"]["descriptor_budget"]


def test_all_valid_training_output_ignores_twenty_limit_and_needs_no_models_or_soap(tmp_path, monkeypatch):
    result = geometric_run(tmp_path / "source")
    before = {Path(path).name: Path(path).read_bytes() for path in result["files"]}
    def forbidden(*args, **kwargs):
        raise AssertionError("all-valid output must skip models and SOAP")
    monkeypatch.setattr("adsorption_support.single_point.interface_features", forbidden)
    record = refine_result(result["output"], {**options(), "research_goal": "training_data", "training_output": "all",
        "descriptor_budget": 1, "selection_budget": 1}, calculator_factory=forbidden)
    assert record["status"] == "completed", record.get("error")
    assert len(record["recommended"]) == len(result["files"]) > 1
    assert record["counts"]["model_single_point_attempts"] == record["counts"]["descriptor_candidates"] == 0
    assert all(Path(path).read_bytes() == before[Path(path).name] for path in result["files"])
    for row in record["recommended"]:
        assert (Path(record["manifest"]).parent / row["file"]).read_bytes() == before[row["source_file"]]


def test_custom_training_output_can_exceed_descriptor_default(tmp_path):
    pytest.importorskip("dscribe")
    result = geometric_run(tmp_path / "source")
    @contextmanager
    def factory(config):
        yield CoordinateScore()
    record = refine_result(result["output"], {**options(), "research_goal": "training_data", "training_output": "custom",
        "descriptor_budget": 1, "selection_budget": 4}, calculator_factory=factory)
    assert record["status"] == "completed", record.get("error")
    assert len(record["recommended"]) == 4
    assert record["counts"]["descriptor_candidates"] == 1
    assert all(row.get("adsorbate_max_force_eV_per_angstrom") is not None for row in record["candidates"])
    assert all(row.get("interface_max_force_eV_per_angstrom") is not None for row in record["candidates"])
    assert all(row["training_environment"]["contact_graph"] for row in record["candidates"])


def test_secondary_sees_independent_geometries_with_shared_budget_and_failures_charged(tmp_path):
    pytest.importorskip("dscribe")
    result = geometric_run(tmp_path / "source")
    calls = []
    @contextmanager
    def factory(config):
        class Model(CoordinateScore):
            def calculate(self, *args, **kwargs):
                calls.append(config["name"])
                if config["name"] == "review":
                    raise ValueError("review numerical failure")
                super().calculate(*args, **kwargs)
        yield Model()
    record = refine_result(result["output"], {**options(), "screening_strategy": "geometry_ml", "descriptor_budget": 4,
        "model_evaluation_budget": 4, "models": [
            {"kind": "mace", "path": "injected", "name": name} for name in ("primary", "review")]}, calculator_factory=factory)
    assert record["status"] == "completed_with_errors", record.get("error")
    assert len(calls) == record["model_evaluation_budget"]["attempts"] <= 4
    assert "review" in calls
    reviewed = record["secondary_evaluations"][0]["evaluations"]
    assert {r["candidate_id"] for r in reviewed} & set(record["independent_exploration_ids"])
    assert any(r["status"] == "failed" for r in reviewed)
    assert any(r["status"] == "evaluated" for r in record["candidates"])


def test_high_initial_energy_independent_candidate_can_win_after_relaxation():
    # A numeric counterexample: initially B is outside every energy window,
    # but the independent channel retains it for an endpoint comparison.
    rows = [{"candidate_id": cid, "status": "evaluated", "energy_eV": energy,
             "coords": [[0., 0., height]], "geometry_summary": {
                 "kind": "atom", "label": "单原子", "side": "top", "height_angstrom": height}}
            for cid, energy, height in [(1, 0., 2.), (2, 40., 4.), (3, .1, 2.01)]]
    features = [{"vectors": np.array([[1., 0.]]), "labels": ["O"]} for _ in rows]
    plan = search_plan(rows, features, 2, .5, exploration_ids={2})
    selected_ids = {rows[i]["candidate_id"] for i in plan["indices"]}
    assert selected_ids == {1, 2}
    endpoints = {1: -1., 2: -4., 3: -.5}
    assert min(selected_ids, key=endpoints.get) == 2
    assert plan["reasons"][1] == "independent_geometry_exploration"


def test_staged_search_keeps_independent_high_initial_energy_that_wins_at_endpoint(tmp_path, monkeypatch):
    pytest.importorskip("dscribe")
    from pymatgen.io.vasp.inputs import Poscar
    from pymatgen.core import Structure
    from adsorption_support.descriptors import contact_class
    from adsorption_support.selection_groups import training_pool_ids, pose_summary, training_environment
    from adsorption_support.single_point import accepted_rows
    result = geometric_run(tmp_path / "source")
    root = Path(result["output"])
    metadata = json.loads((root/"metadata.json").read_text(encoding="utf-8"))
    originals = list(accepted_rows(root/"candidate_ledger.jsonl"))
    structure = Poscar.from_file(root/originals[0]["file"], check_for_potcar=False).structure
    slab = Structure.from_sites([structure[i-1] for i in metadata["substrate_poscar_indices"]])
    symbols = [str(structure[i-1].specie) for i in metadata["adsorbate_poscar_indices"]]
    rows = [{**row, "status": "not_evaluated", "contact_class": contact_class(row),
             "geometry_summary": pose_summary(row["coords"], slab, symbols),
             "training_environment": training_environment(row, symbols, slab)} for row in originals]
    winner = next(iter(training_pool_ids(rows, 1)))
    def identify(coords):
        return min(originals, key=lambda row: np.linalg.norm(np.asarray(row["coords"])-coords))["candidate_id"]
    @contextmanager
    def factory(config):
        class InitialScore(CoordinateScore):
            def calculate(self, atoms=None, *args, **kwargs):
                super().calculate(atoms, *args, **kwargs)
                cid = identify(self.atoms.positions[self.atoms.get_tags() == 2])
                self.results["energy"] = 40. if cid == winner else 0.
        yield InitialScore()
    def endpoint(surface, coords, symbols, calculator, **kwargs):
        # Deliberately nonphysical protocol scores test the workflow's ordering,
        # not an energy prediction or a claim about real basins.
        energy = -4. if identify(coords) == winner else -1.
        return {"status": "converged", "numerical_converged": True, "events": [], "steps": 0,
                "positions": np.vstack((surface.cart_coords, coords)).tolist(),
                "trajectory": [{"energy_eV": energy}], "final_max_force_eV_per_angstrom": 0.}
    monkeypatch.setattr("adsorption_support.staged_screening.pre_relax", endpoint)
    record = refine_result(root, {**options(), "model_mode": "screen_relax", "descriptor_budget": 6,
        "relaxation_budget": 2, "selection_budget": 2, "bypass_fraction": .5,
        "grouping": {"energy_window_eV": .5}}, calculator_factory=factory)
    assert record["status"] == "completed", record.get("error")
    assert record["recommended"][0]["candidate_id"] == winner
    candidate = next(row for row in record["candidates"] if row["candidate_id"] == winner)
    assert candidate["initial_energy_eV"] == 40. and candidate["energy_eV"] == -4.
    assert candidate["shortlist_reason"] == "independent_geometry_exploration"
    assert len(record["candidates"]) == 2


def test_shared_budget_is_replayable_and_model_failures_are_charged():
    budget = ModelEvaluationBudget(3)
    assert budget.claim("primary", reserve=1)
    assert budget.claim("primary", reserve=1)
    assert not budget.claim("primary", reserve=1)
    assert budget.claim("secondary")
    assert not budget.claim("secondary")
    saved = json.loads(json.dumps(budget.summary()))
    resumed = ModelEvaluationBudget(saved["limit"], used=saved["attempts"])
    assert not resumed.claim("primary")


def test_staged_model_failure_falls_back_without_attempting_relaxation(tmp_path, monkeypatch):
    result = geometric_run(tmp_path / "source")
    @contextmanager
    def factory(config):
        raise ValueError("model cannot load")
        yield
    def forbidden(*args, **kwargs):
        raise AssertionError("failed prescreen must not start relaxation")
    monkeypatch.setattr("adsorption_support.staged_screening.pre_relax", forbidden)
    record = refine_result(result["output"], {**options(), "model_mode": "screen_relax"}, calculator_factory=factory)
    assert record["status"] == "completed_with_errors", record.get("error")
    assert record["recommended"] and record["fallback_from_staged_screening"]
    assert record["counts"]["model_relaxation_attempts"] == 0


def test_score_reuse_spends_no_budget_and_retains_force_partitions(tmp_path):
    pytest.importorskip("dscribe")
    result = geometric_run(tmp_path / "source")
    @contextmanager
    def factory(config):
        yield CoordinateScore()
    record = refine_result(result["output"], {**options(), "research_goal": "training_data"}, calculator_factory=factory)
    second = reselect_result(result["output"], {**record["settings"], "model_evaluation_budget": 0}, source_round=record["manifest"])
    assert second["status"] == "completed", second.get("error")
    assert second["model_evaluation_budget"]["attempts"] == 0
    assert [r.get("adsorbate_max_force_eV_per_angstrom") for r in record["candidates"]] == [
        r.get("adsorbate_max_force_eV_per_angstrom") for r in second["candidates"]]


@pytest.mark.parametrize("value", [-1, True, 2.5])
def test_invalid_model_budget_is_rejected(value):
    with pytest.raises(ValueError):
        BackendOptions.from_dict({"model_evaluation_budget": value})
