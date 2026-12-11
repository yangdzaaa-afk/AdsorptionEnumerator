"""Physical constraints, replay and independent raw/fit budgets."""

from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import threading

import numpy as np
import pytest
from pymatgen.core import Molecule
from rdkit import Chem

from adsorption_support.binding import training_contact_poses, replay_training_coords
from adsorption_support.flexible import fit_contact_torsions
from adsorption_support.geometry import SamplingOptions
from adsorption_support.runtime_budget import FitBudgetExceeded
from adsorption_support.task_store import cli_argv


ROOT = Path(__file__).resolve().parents[2]


def program():
    spec = importlib.util.spec_from_file_location("goal_production_program", ROOT / "adsorption-C.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def parent(anchors):
    points = np.array([[0., 0., 4.], [1.4, 0., 4.], [1.4, 1.4, 4.], [2.7, 1.4, 4.5]])
    graph = Chem.MolFromSmiles("CCCO")
    molecule = Molecule(["C", "C", "C", "O"], points, properties={"source_molblock": Chem.MolToMolBlock(graph)})
    return molecule, {"coords": points, "normal": [0., 0., 1.],
        "mode": {"kind": "single" if len(anchors) == 1 else "cross_center", "anchors": anchors},
        "contacts": [{"molecule_index": i, "target_distance": 2.2} for i in anchors]}


@pytest.mark.parametrize("anchors", [(0,), (0, 3), (0, 1, 2)])
def test_non_equilibrium_motions_replay_and_respect_anchor_constraints(anchors):
    molecule, pose = parent(anchors)
    children = list(training_contact_poses(pose, 17, molecule, SamplingOptions().perturbation_scales))
    kinds = {c["training_proposal"]["motion"]["kind"] for c in children}
    assert {"contact_distance", "surface_position"} <= kinds
    if len(anchors) == 3:
        assert "constrained_rotation" not in kinds
    for child in children:
        proposal = child["training_proposal"]
        np.testing.assert_allclose(replay_training_coords(pose["coords"], proposal), child["coords"], atol=1e-12)
        assert proposal["parent_candidate_id"] == 17
        if proposal["motion"]["kind"] not in {"contact_distance", "surface_position"}:
            np.testing.assert_allclose(child["coords"][list(anchors)], pose["coords"][list(anchors)], atol=1e-12)
        else:
            before = pose["coords"][list(anchors)]
            after = child["coords"][list(anchors)]
            np.testing.assert_allclose(after - after[0], before - before[0], atol=1e-12)
        with pytest.raises(ValueError, match="散列"):
            replay_training_coords(pose["coords"] + .01, proposal)


def test_perturbation_scale_tracks_actual_geometry_and_internal_bonds():
    molecule, pose = parent((0,))
    children = list(training_contact_poses(pose, 1, molecule, SamplingOptions().perturbation_scales))
    stretch = next(c for c in children if c["training_proposal"]["motion"]["kind"] == "bond_stretch")
    motion = stretch["training_proposal"]["motion"]
    first, second = motion["bond"]
    assert np.linalg.norm(stretch["coords"][second] - stretch["coords"][first]) == pytest.approx(motion["reference_bond_length_A"] * (1 + motion["fraction"]))
    doubled = {**pose, "contacts": [{**c, "target_distance": 4.4} for c in pose["contacts"]]}
    child = next(training_contact_poses(doubled, 1, molecule, SamplingOptions().perturbation_scales))
    np.testing.assert_allclose(child["coords"]-pose["coords"], 2*(children[0]["coords"]-pose["coords"]))


def test_generation_goal_changes_space_in_the_same_raw_budget_and_cli_roundtrips(tmp_path):
    app = program()
    common = {"conformers": 1, "off_symmetry": 0, "free_orientations": 0, "max_denticity": 1,
        "binding_kinds": ["single"], "distance_scales": [1.], "azimuths": [0, 90], "tilts": [0, 45],
        "rolls": [0], "budget_per_stratum": 8, "training_perturbations": True, "fit_evaluation_budget": 40}
    outputs = []
    for goal in ("structure_search", "training_data"):
        result = app.generate(ROOT / "adsorption_support/examples/POSCAR_Cu111", "smiles:CCO", tmp_path / goal,
            site_types=["ontop"], offline=True, make_plot=False, seed=42, options=common,
            backend={"site_backends": ["native"], "postprocess": False, "research_goal": goal})
        meta = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
        ledger = [json.loads(line) for line in Path(meta["candidate_ledger"]).read_text(encoding="utf-8").splitlines()]
        outputs.append((result, meta, ledger))
        argv = cli_argv(meta["effective_config"])
        replay = app.cli_settings(app.parser().parse_args(argv[3:]))
        assert replay["options"]["training_perturbations"] is True
        assert replay["options"]["fit_evaluation_budget"] == 40
        assert replay["options"]["perturbation_scales"] == SamplingOptions().perturbation_scales
    search, training = outputs
    assert search[0]["stats"]["sampled"] == training[0]["stats"]["sampled"]
    assert not any(row.get("training_proposal") for row in search[2])
    accepted = [row for row in training[2] if row.get("file")]
    assert any(row.get("training_proposal") for row in accepted)
    assert any(row.get("internal_deformation", {}).get("motion") == "bond_stretch" for row in accepted)
    by_id = {row["candidate_id"]: row for row in training[2]}
    for row in accepted:
        if row.get("training_proposal") and not row.get("repair"):
            proposal = row["training_proposal"]
            np.testing.assert_allclose(replay_training_coords(by_id[proposal["parent_candidate_id"]]["coords"], proposal), row["coords"], atol=1e-10)
    assert training[1]["training_production"]["sampled"] > 0
    assert training[1]["training_production"]["shares_raw_and_stratum_budget"]
    assert {hashlib.sha256(np.asarray(row["coords"]).tobytes()).hexdigest() for row in accepted} != {
        hashlib.sha256(np.asarray(row["coords"]).tobytes()).hexdigest() for row in search[2] if row.get("file")}


def test_fit_budget_counts_jacobian_residual_calls_and_is_not_cancellation(tmp_path):
    from pymatgen.core import Lattice, Structure
    slab = Structure(Lattice.cubic(15.), ["Cu", "Cu"], [[0, 0, 0], [.2, 0, 0]])
    molecule, pose = parent((0, 3))
    contacts = [{"molecule_index": i, "surface_index": j, "image": [0, 0, 0], "target_distance": 2.2}
                for j, i in enumerate((0, 3))]
    diagnostics = {"fit_evaluation_budget": 2}
    with pytest.raises(FitBudgetExceeded):
        fit_contact_torsions(pose["coords"], Chem.MolFromMolBlock(molecule.properties["source_molblock"]),
                            contacts, slab, [0, 0, 1], diagnostics=diagnostics)
    assert diagnostics["fit_evaluations"] == 2
    assert diagnostics["status"] == "fit_budget_exhausted"
    event = threading.Event()
    event.set()
    with pytest.raises(InterruptedError):
        fit_contact_torsions(pose["coords"], None, [], slab, [0, 0, 1], cancel_event=event, diagnostics=diagnostics)


@pytest.mark.parametrize("region", [(), (1,)])
def test_generation_reports_fit_exhaustion_without_losing_valid_partial_structures(tmp_path, region):
    app = program()
    result = app.generate(ROOT / "adsorption_support/examples/POSCAR_Cu111", "smiles:NCCN", tmp_path,
        site_types=["ontop"], offline=True, make_plot=False,
        options={"conformers": 1, "off_symmetry": 0, "free_orientations": 0, "max_denticity": 2,
                 "binding_kinds": ["single", "cross_center"], "budget_per_stratum": 4,
                 "fit_evaluation_budget": 0, "joint_torsions": True, "surface_region_indices": region})
    assert result["stats"]["status"] == "fit_budget_exhausted"
    meta = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert meta["generation_work"]["fit_evaluations"] == 0
    assert meta["generation_work"]["status"] == "fit_budget_exhausted"
    assert meta["generation_work"]["stream_preparation"]["fit_evaluations"] == 0
    assert meta["generation_work"]["stream_preparation"]["constructed_site_generators"] == 0
    assert all(Path(path).is_file() for path in result["files"])


def test_fit_budget_exhaustion_while_building_lazy_streams_is_recorded(monkeypatch, tmp_path):
    from adsorption_support.runtime_budget import FitBudgetExceeded
    from adsorption_support import pipeline
    def exhausted(*args, **kwargs):
        raise FitBudgetExceeded("test budget")
    monkeypatch.setattr(pipeline, "pose_streams", exhausted)
    app = program()
    result = app.generate(ROOT / "adsorption_support/examples/POSCAR_Cu111", "smiles:NCCN", tmp_path,
        site_types=["ontop"], offline=True, make_plot=False,
        options={"conformers": 1, "off_symmetry": 0, "free_orientations": 0,
                 "binding_kinds": ["single"], "fit_evaluation_budget": 0})
    meta = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert result["stats"]["status"] == meta["stats"]["status"] == "fit_budget_exhausted"
    assert meta["stopped_during"] == "preparation"
    assert meta["stop_reason"] == "fit_evaluation_budget"
    assert meta["generation_work"]["stream_preparation"]["fit_evaluations"] == 0


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_independent_fit_budget_validates(value):
    with pytest.raises(ValueError):
        SamplingOptions.from_dict({"fit_evaluation_budget": value})
    assert asdict(SamplingOptions.from_dict({}))["training_perturbations"] is False
