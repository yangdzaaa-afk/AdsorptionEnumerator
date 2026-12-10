"""Transfer counterexamples use synthetic structures, never private calculation files."""

from copy import deepcopy
from contextlib import contextmanager

import numpy as np
from pymatgen.core import Lattice, Structure
import pytest

from adsorption_support.backend_config import BackendOptions
from adsorption_support.endpoint_review import force_evidence, qualify_endpoint, review_endpoint
from adsorption_support.energy import detect_trajectory_events, pre_relax
from adsorption_support.tests.test_energy import HarmonicCalculator, MODEL
from adsorption_support.workflow_controls import fields, from_values


@pytest.fixture
def slab():
    return Structure(Lattice.cubic(20), ["Ti"], [[0., 0., 0.]], coords_are_cartesian=True,
                     site_properties={"selective_dynamics": [[False]*3]})


def test_low_force_does_not_admit_dissociated_target_and_records_each_lost_bond(slab):
    symbols = ["N", "O", "O", "O", "H"]
    initial = np.array([[0., 0., 3.], [1.35, 0., 3.], [-1.35, 0., 3.], [0., 1.4, 3.], [0., 2.36, 3.]])
    final = initial.copy()
    final[1, 0], final[2, 0] = 3.08, -3.69
    final[3:, 1] += 1.19
    bonds = [{"i": 0, "j": i} for i in (1, 2, 3)] + [{"i": 3, "j": 4}]
    review = review_endpoint(slab, initial, symbols, np.vstack((slab.cart_coords, final)), bonds, BackendOptions().admission)
    evidence = review["identity_evidence"]
    assert evidence["lost_bonds"] == [[0, 1], [0, 2], [0, 3]]
    assert evidence["added_bonds"] == []
    np.testing.assert_allclose([b["final_angstrom"] for b in evidence["bond_lengths"][:3]], [3.08, 3.69, 2.59])
    hydrogen = evidence["hydrogen_ownership"][0]
    assert hydrogen["expected_owners"] == [3]
    assert hydrogen["nearest_heavy_system_index"] == len(slab)+3
    level = qualify_endpoint({"status": "converged", "numerical_converged": True,
                              "trajectory": [{"energy_eV": -100., "max_force_eV_per_angstrom": .015}]}, review)
    assert level["ML_converged"] and not level["ML_reviewed"]
    assert not level["recommendable_endpoint"] and not level["DFT_validated"]


def test_wrapped_molecule_in_skew_cell_preserves_bond_and_deformation_evidence():
    slab = Structure(Lattice([[10., 0., 0.], [4., 10., 0.], [0., 0., 20.]]), ["Ti"], [[0., 0., 0.]],
                     coords_are_cartesian=True)
    initial = np.array([[0., 0., 3.], [1.4, 0., 3.]])
    final = initial.copy()
    final[1] += slab.lattice.matrix[1]
    review = review_endpoint(slab, initial, ["N", "O"], np.vstack((slab.cart_coords, final)),
                             [{"i": 0, "j": 1}], BackendOptions().admission)
    assert review["identity_evidence"]["lost_bonds"] == []
    assert review["internal_geometry_change"]["max_relative_bond_length_change"] < 1e-10
    assert review["identity_evidence"]["bond_lengths"][0]["final_angstrom"] == pytest.approx(1.4)


def test_hydrogen_only_identity_evidence_handles_absence_of_adsorbate_heavy_atoms(slab):
    initial = [[0., 0., 3.], [.74, 0., 3.]]
    review = review_endpoint(slab, initial, ["H", "H"], [*slab.cart_coords, *initial],
                             [{"i": 0, "j": 1}], BackendOptions().admission)
    assert len(review["identity_evidence"]["hydrogen_ownership"]) == 2


@pytest.mark.parametrize("optimizer", ["FIRE", "BFGS"])
def test_persistent_guard_stops_model_calls_and_replays_identical_events(slab, optimizer):
    initial = [[0., 0., 3.], [1.4, 0., 3.]]
    targets = [[0., 0., 0.], initial[0], [4., 0., 3.]]
    kwargs = dict(model_info=MODEL, optimizer=optimizer, max_steps=50, maxstep=.2, fmax=.05,
                  internal_bonds=[{"i": 0, "j": 1}])
    guarded = pre_relax(slab, initial, ["N", "O"], HarmonicCalculator(targets), identity_guard=True, **kwargs)
    normal = pre_relax(slab, initial, ["N", "O"], HarmonicCalculator(targets), **kwargs)
    assert guarded["status"] == "identity_guard_stopped"
    assert guarded["steps"] < normal["steps"]
    assert not guarded["numerical_converged"] and not guarded["scientific_result_qualified"]
    event = guarded["identity_guard"]["events"][0]
    assert event["atoms"] == [1, 2] and event["consecutive_frames"] == 2
    replay = detect_trajectory_events(guarded["trajectory"], ["Ti", "N", "O"], [0], [1, 2],
                internal_bonds=[{"i": 1, "j": 2}], cell=slab.lattice.matrix, pbc=True)
    assert replay == guarded["events"]
    assert guarded["positions"] == guarded["trajectory"][-1]["positions"]
    np.testing.assert_allclose(slab.cart_coords, [[0., 0., 0.]])
    assert initial == [[0., 0., 3.], [1.4, 0., 3.]]


def test_unknown_graph_cannot_enable_inferred_identity_stop(slab):
    result = pre_relax(slab, [[0., 0., 3.], [1.4, 0., 3.]], ["N", "O"],
        HarmonicCalculator([[0., 0., 0.], [0., 0., 3.], [4., 0., 3.]]), model_info=MODEL,
        optimizer="BFGS", max_steps=20, maxstep=.2, identity_guard=True)
    assert not result["identity_guard"]["available"] and not result["identity_guard"]["stopped"]


def test_substrate_hydrogen_transfer_is_also_guarded():
    slab = Structure(Lattice.cubic(20), ["O", "H"], [[0., 0., 0.], [0., 0., .97]], coords_are_cartesian=True,
                     site_properties={"selective_dynamics": [[False]*3, [True]*3]})
    result = pre_relax(slab, [[0., 0., 3.]], ["N"], HarmonicCalculator([[0., 0., 0.], [0., 0., 1.97], [0., 0., 3.]]),
        model_info=MODEL, optimizer="BFGS", max_steps=30, maxstep=.15, internal_bonds=[], identity_guard=True, fmax=.01)
    assert result["status"] == "identity_guard_stopped"
    transfer = next(e for e in result["identity_guard"]["events"] if e["event"] == "hydrogen_transfer")
    assert transfer["old_owner"]["role"] == "substrate" and transfer["new_owner"]["role"] == "adsorbate"


def test_force_review_separates_fixed_reactions_and_skew_movable_components():
    surface = Structure(Lattice([[10., 0., 0.], [4., 10., 0.], [0., 0., 20.]]), ["Ti", "Ti", "N"],
        [[0., 0., 0.], [0., 0., 1.], [0., 0., 3.]], coords_are_cartesian=True,
        site_properties={"selective_dynamics": [[False]*3, [True, False, False], [True]*3]})
    evidence = force_evidence(surface, [[100., 0., 0.], [0., 20., 0.], [.1, 0., 0.]], [2])
    assert evidence["raw_all_atom_max_eV_per_angstrom"] == 100
    assert evidence["active_max_eV_per_angstrom"] == pytest.approx(.1)
    assert evidence["raw_adsorbate_max_eV_per_angstrom"] == .1
    assert not evidence["calibrated_uncertainty"]


def test_opt_in_setting_round_trip_preserves_legacy_and_training_semantics():
    original = BackendOptions().as_dict()
    assert not original["relaxation"].get("identity_guard", False)
    values = fields(original, enabled=True)
    values["model_identity_guard"] = True
    result = from_values(values)
    assert result["relaxation"]["identity_guard"] is True
    training = deepcopy(result)
    training["research_goal"] = "training_data"
    assert BackendOptions.from_dict(training).effective_model_mode == "single_point"
    with pytest.raises(ValueError, match="布尔"):
        BackendOptions.from_dict({"relaxation": {"identity_guard": 1}})


def test_secondary_scoring_retains_forces_it_already_computed(tmp_path, slab):
    from pymatgen.io.vasp.inputs import Poscar
    from adsorption_support.staged_screening import secondary_scores
    structure = slab.copy()
    structure.append("N", [0., 0., 3.], coords_are_cartesian=True, properties={"selective_dynamics": [True]*3})
    Poscar(structure).write_file(tmp_path/"POSCAR")
    @contextmanager
    def factory(config):
        calculator = HarmonicCalculator([[100., 0., 0.], [.2, 0., 3.]])
        calculator.model_info = MODEL
        yield calculator
    tables, models, calls = secondary_scores(tmp_path, [{"candidate_id": 1, "file": "POSCAR"}],
        [{"kind": "mace", "path": "injection_only"}], {"substrate_poscar_indices": [1], "adsorbate_poscar_indices": [2]},
        factory, lambda: None)
    assert calls == 1 and tables[0][0]["status"] == "evaluated"
    assert tables[0][0]["force_evidence"]["active_max_eV_per_angstrom"] == pytest.approx(.2)
    assert tables[0][0]["force_evidence"]["raw_all_atom_max_eV_per_angstrom"] == 100.
    assert models[0]["single_point_force_evaluations"] == 1


def test_chinese_evidence_details_explain_identity_and_force_quantities():
    from adsorption_support.result_labels import endpoint_evidence_lines
    lines = endpoint_evidence_lines({"qualification": {"DFT_validated": False},
        "endpoint_review": {"passed": False, "findings": ["molecular_connectivity_changed"],
            "identity_evidence": {"bond_lengths": [{"expected": True, "present": False, "atoms": [0, 1],
                                                   "initial_angstrom": 1.5, "final_angstrom": 3.59}]}},
        "secondary_force_evidence": [{"model_name": "test model", "active_max_eV_per_angstrom": .16,
                                       "raw_all_atom_max_eV_per_angstrom": 2.3}]})
    assert any("1.500 → 3.590" in text for text in lines)
    assert any("活动力 0.160" in text and "原始全原子最大力 2.300" in text for text in lines)
    assert "未验证 DFT 稳定性" in lines[-1]
