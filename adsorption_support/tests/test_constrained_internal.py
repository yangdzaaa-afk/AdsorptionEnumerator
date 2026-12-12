"""Independent flexible/ring inputs, exact multi-anchor constraints and finite work."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import threading

import numpy as np
import pytest
from rdkit import Chem

from adsorption_support.binding import replay_training_coords, surface_internal_poses
from adsorption_support.flexible import constrained_internal_samples
from adsorption_support.geometry import SamplingOptions
from adsorption_support.runtime_budget import FitBudgetExceeded
from adsorption_support.tests.test_general_internal_search import molecule
from adsorption_support.tests.test_contact_screen import make_screen, edge


@pytest.mark.parametrize("smiles,anchors", [("OCCO", [0, 3]), ("OC1CCCCC1", [0, 3, 5])])
def test_finite_internal_search_preserves_exact_contacts_and_ring_graph(smiles, anchors):
    mol = molecule(smiles)
    graph = Chem.MolFromMolBlock(mol.properties["source_molblock"], removeHs=False)
    diagnostics = {"fit_evaluation_budget": 1000}
    output = list(constrained_internal_samples(mol.cart_coords, graph, anchors, 2, seed=23,
                                              max_evaluations=80, diagnostics=diagnostics))
    assert len(output) == 2
    for coords, audit in output:
        np.testing.assert_array_equal(coords[anchors], mol.cart_coords[anchors])
        assert np.isfinite(coords).all() and np.max(np.linalg.norm(coords-mol.cart_coords, axis=1)) > .1
        for bond in graph.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            assert .75 < np.linalg.norm(coords[i]-coords[j])/np.linalg.norm(mol.cart_coords[i]-mol.cart_coords[j]) < 1.25
        assert audit["optimizer_evaluations"] <= 80
        assert np.isfinite(audit["molecular_energy_change_kcal_mol"])
        assert "not_global_minimum_or_adsorption_energy" in audit["energy_reference"]
    assert diagnostics["fit_evaluations"] <= 1 + 2*(1+80)


def test_fixed_anchor_ring_proposal_replays_and_rejects_tampered_anchor_motion():
    mol = molecule("OC1CCCCC1")
    parent = {"coords": mol.cart_coords, "normal": [0., 0., 1.], "mode": {"kind": "triple", "anchors": [0, 3, 5]}, "contacts": []}
    rows = list(surface_internal_poses(parent, 7, mol, SamplingOptions(constrained_internal_samples=2), 23))
    assert rows
    for row in rows:
        np.testing.assert_allclose(replay_training_coords(parent["coords"], row["internal_proposal"]), row["coords"], atol=1e-12)
        np.testing.assert_array_equal(row["coords"][[0, 3, 5]], parent["coords"][[0, 3, 5]])
    tampered = deepcopy(rows[0]["internal_proposal"])
    tampered["motion"]["moving_atoms"].append(0)
    tampered["motion"]["displacements_cartesian"].append([.1, 0, 0])
    with pytest.raises(ValueError, match="锚点"):
        replay_training_coords(parent["coords"], tampered)


@pytest.mark.parametrize("smiles", ["[C-]#[O+]", "O=C=O", "n1ccccc1"])
def test_rigid_graph_does_not_spend_internal_fit_budget(smiles):
    mol = molecule(smiles)
    graph = Chem.MolFromMolBlock(mol.properties["source_molblock"], removeHs=False)
    diagnostics = {"fit_evaluation_budget": 0}
    assert not list(constrained_internal_samples(mol.cart_coords, graph, [0], 2, seed=17, diagnostics=diagnostics))
    assert diagnostics.get("fit_evaluations", 0) == 0
    assert diagnostics["constrained_internal_skipped"]


def test_global_work_budget_and_cooperative_cancel_apply_inside_force_field():
    mol = molecule("OCCO")
    graph = Chem.MolFromMolBlock(mol.properties["source_molblock"], removeHs=False)
    diagnostics = {"fit_evaluation_budget": 2}
    with pytest.raises(FitBudgetExceeded):
        list(constrained_internal_samples(mol.cart_coords, graph, [0, 3], 2, seed=23, diagnostics=diagnostics))
    assert diagnostics["fit_evaluations"] == 2
    event = threading.Event()
    event.set()
    with pytest.raises(InterruptedError):
        list(constrained_internal_samples(mol.cart_coords, graph, [0, 3], 2, seed=23, cancel_event=event))


@pytest.mark.parametrize("constraint", ["contact_atoms_fixed_exactly", "all_heavy_atoms_and_contact_H_fixed"])
def test_collision_repair_cannot_silently_move_fixed_internal_atoms(constraint):
    pose = {"coords": np.array([[0., 0., 5.2]]), "contacts": [edge()], "normal": [0., 0., 1.],
            "internal_proposal": {"constraint": constraint}}
    variants = list(make_screen().variants(pose, ["O"]))
    assert len(variants) == 1 and variants[0]["reason"] == "extreme_interface_overlap"
    assert not variants[0]["repair"]
    np.testing.assert_array_equal(variants[0]["coords"], pose["coords"])


@pytest.mark.parametrize("smiles", ["[CH2]CO", "[NH3+]CCO"])
def test_unqualified_radical_or_charge_does_not_receive_molecular_field_energy(smiles):
    mol = molecule(smiles)
    graph = Chem.MolFromMolBlock(mol.properties["source_molblock"], removeHs=False)
    diagnostics = {}
    assert not list(constrained_internal_samples(mol.cart_coords, graph, [0], 2, seed=23, diagnostics=diagnostics))
    assert diagnostics["constrained_internal_skipped"]["requires_neutral_closed_shell_explicit_H_graph"] == 1


@pytest.mark.parametrize("value", [-1, 9, True, 1.5])
def test_internal_sample_limit_has_explicit_bounds(value):
    with pytest.raises(ValueError, match="constrained_internal_samples"):
        SamplingOptions.from_dict({"constrained_internal_samples": value})


@pytest.mark.parametrize("fit_budget", [1, 1000])
def test_real_pipeline_uses_shared_raw_and_internal_work_budgets(tmp_path, fit_budget):
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("constrained_program", root/"adsorption-C.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    result = app.generate(root/"adsorption_support/examples/POSCAR_Cu111", "smiles:CCO", tmp_path,
        offline=True, make_plot=False, optimize=False, site_types=["ontop"],
        options={"conformers": 1, "constrained_internal_samples": 1, "search_strategy": "adaptive",
            "max_candidates": 24, "budget_per_stratum": 8, "binding_kinds": ["single"], "max_denticity": 1,
            "off_symmetry": 0, "distance_scales": [1.], "free_orientations": 0, "fit_evaluation_budget": fit_budget})
    meta = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert meta["generation_work"]["fit_evaluations"] <= fit_budget
    assert result["stats"]["sampled"] <= 24
    assert result["files"] and all(Path(path).is_file() for path in result["files"])
    if fit_budget == 1:
        assert result["stats"]["status"] == "fit_budget_exhausted"
    else:
        assert meta["generation_work"]["constrained_internal_proposals"] > 0
        assert meta["surface_internal_sampling"]["sampled"] > 0
        rows = [json.loads(line) for line in Path(meta["candidate_ledger"]).read_text(encoding="utf-8").splitlines()]
        parents = {row["candidate_id"]: row for row in rows if row.get("file")}
        for row in parents.values():
            proposal = row.get("internal_proposal")
            if proposal:
                anchors = proposal["protected_anchor_indices"]
                original = parents[proposal["parent_candidate_id"]]
                np.testing.assert_array_equal(np.array(row["coords"])[anchors], np.array(original["coords"])[anchors])
                assert row.get("repair") is None
