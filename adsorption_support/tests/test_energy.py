"""Nonphysical harmonic calculators verify optional mechanics, not chemistry."""

import copy
import json

from ase.calculators.calculator import Calculator, all_changes
import numpy as np
from pymatgen.core import Lattice, Structure
import pytest

from adsorption_support.energy import (
    detect_trajectory_events,
    pre_relax,
    scan_normal_shifts,
    stratified_representatives,
)


MODEL = {"name": "nonphysical harmonic smoke calculator", "qualified": False,
         "scope": "software mechanics only", "validation_evidence": []}


class HarmonicCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, targets, **kwargs):
        super().__init__(**kwargs)
        self.targets = np.asarray(targets, dtype=float)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        difference = self.atoms.positions - self.targets
        self.results = {"energy": float(0.5 * np.sum(difference**2)), "forces": -difference}


@pytest.fixture
def slab():
    return Structure(Lattice.cubic(20), ["Cu"], [[0, 0, 0]], coords_are_cartesian=True,
                     site_properties={"selective_dynamics": [[False, False, False]]})


def test_normal_scan_is_a_relative_combined_system_curve_and_preserves_inputs(slab):
    coords = np.array([[0.0, 0.0, 3.0]])
    normal = np.array([0.0, 0.0, 2.0])
    calculator = HarmonicCalculator([[0, 0, 0], [0, 0, 2]])
    result = scan_normal_shifts(slab, coords, ["O"], calculator, normal=normal,
                                shifts=(-1, 0, 1), model_info=MODEL)
    assert result["status"] == "evaluated"
    assert [row["energy_eV"] for row in result["points"]] == [0, 0.5, 2]
    assert [row["relative_energy_eV"] for row in result["points"]] == [0, 0.5, 2]
    assert not result["adsorption_energy_calculated"]
    assert not result["scientific_result_qualified"]
    assert not result["poses_pruned"]
    np.testing.assert_array_equal(coords, [[0, 0, 3]])
    np.testing.assert_array_equal(normal, [0, 0, 2])
    json.dumps(result, allow_nan=False)


def test_scan_energy_only_calculator_is_accepted_and_failure_points_remain_explicit(slab):
    class EnergyOnly(Calculator):
        implemented_properties = ["energy"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            z = self.atoms.positions[-1, 2]
            if z < 2.5:
                raise RuntimeError("test point failed")
            self.results = {"energy": float(z)}

    result = scan_normal_shifts(slab, [[0, 0, 3]], ["O"], EnergyOnly(), normal=[0, 0, 1],
                                shifts=(-1, 0, 1), model_info=MODEL)
    assert result["status"] == "partial"
    assert [row["status"] for row in result["points"]] == ["failed", "evaluated", "evaluated"]
    assert result["points"][0]["energy_eV"] is None
    assert result["points"][1]["max_force_eV_per_angstrom"] is None
    assert result["points"][1]["relative_energy_eV"] == 0


@pytest.mark.parametrize("optimizer", ["FIRE", "BFGS"])
def test_bounded_pre_relax_converges_numerically_without_qualifying_science(slab, optimizer):
    coords = np.array([[0.0, 0.0, 3.0]])
    calculator = HarmonicCalculator([[4, 0, 0], [0, 0, 2]])
    declaration = {**MODEL, "qualified": True, "validation_evidence": ["caller supplied external record"]}
    progress = []
    result = pre_relax(slab, coords, ["O"], calculator, optimizer=optimizer, max_steps=150,
                      fmax=0.01, maxstep=0.2, model_info=declaration,
                      progress=lambda *values: progress.append(values))
    assert result["status"] == "converged"
    assert result["numerical_converged"]
    assert result["steps"] <= 150
    assert result["model"]["qualified"]
    assert not result["scientific_result_qualified"]
    assert result["candidate_state"] == "provisional_pre_relaxed_structure"
    assert result["atom_mapping"] == [0, 1]
    assert result["symbols"] == ["Cu", "O"]
    np.testing.assert_array_equal(result["slab_coords"], slab.cart_coords)
    np.testing.assert_allclose(result["adsorbate_coords"], [[0, 0, 2]], atol=0.02)
    np.testing.assert_array_equal(coords, [[0, 0, 3]])
    assert len(result["trajectory"]) == result["steps"] + 1
    assert progress == [(frame["step"], 150, frame["energy_eV"], frame["max_force_eV_per_angstrom"])
                        for frame in result["trajectory"]]
    json.dumps(result, allow_nan=False)


def test_pre_relax_honors_fractional_selective_dynamics_in_skew_cell():
    slab = Structure(Lattice([[10, 0, 0], [4, 10, 0], [0, 0, 20]]), ["Cu"],
                     [[1, 2, 3]], coords_are_cartesian=True,
                     site_properties={"selective_dynamics": [[True, False, False]]})
    initial_fractional = slab.frac_coords[0]
    result = pre_relax(slab, [[2, 2, 5]], ["O"],
                      HarmonicCalculator([[3, 4, 7], [2, 2, 5]]),
                      model_info=MODEL, optimizer="BFGS", max_steps=100, fmax=0.01)
    final_fractional = slab.lattice.get_fractional_coords(result["slab_coords"])[0]
    assert final_fractional[0] != pytest.approx(initial_fractional[0])
    np.testing.assert_allclose(final_fractional[1:], initial_fractional[1:], atol=1e-10)


def test_step_limit_and_calculator_failure_are_distinct(slab):
    calculator = HarmonicCalculator([[0, 0, 0], [0, 0, 1]])
    result = pre_relax(slab, [[0, 0, 3]], ["O"], calculator, model_info=MODEL, max_steps=0)
    assert result["status"] == "step_limit"
    assert result["numerical_converged"] is False
    assert result["steps"] == 0

    class Failing(HarmonicCalculator):
        def calculate(self, *args, **kwargs):
            raise RuntimeError("nonphysical test failure")

    result = pre_relax(slab, [[0, 0, 3]], ["O"], Failing([[0, 0, 0], [0, 0, 1]]),
                      model_info=MODEL)
    assert result["status"] == "failed"
    assert "nonphysical test failure" in result["error"]
    assert not result["numerical_converged"]
    assert result["trajectory"] == []


def frame(positions):
    return {"positions": positions}


def test_h_transfer_and_internal_dissociation_require_persistent_geometric_change():
    # Index 0 is surface Cu; adsorbate O-H are indices 1 and 2.
    initial = [[0, 0, 0], [0, 0, 3], [0, 0, 2.04]]
    transferred = [[0, 0, 0], [0, 0, 3], [0, 0, 1.1]]
    arguments = dict(symbols=["Cu", "O", "H"], substrate_indices=[0],
                     adsorbate_indices=[1, 2], internal_bonds=[{"i": 1, "j": 2}])
    short = detect_trajectory_events([frame(initial), frame(transferred), frame(initial)], **arguments)
    assert not any(event["event"] in {"hydrogen_transfer", "internal_dissociation"} for event in short)
    result = detect_trajectory_events([frame(initial), frame(transferred), frame(transferred)], **arguments)
    events = {event["event"]: event for event in result}
    assert events["hydrogen_transfer"]["before"] == 1
    assert events["hydrogen_transfer"]["after"] == 0
    assert events["internal_dissociation"]["atoms"] == [1, 2]
    assert all(event["provisional"] and event["consecutive_frames"] >= 2 for event in result)
    detached = [[0, 0, 0], [0, 0, 3], [5, 5, 5]]
    dissociated = detect_trajectory_events([frame(initial), frame(detached), frame(detached)], **arguments)
    assert any(event["event"] == "internal_dissociation" for event in dissociated)
    assert not any(event["event"] == "hydrogen_transfer" for event in dissociated)


@pytest.mark.parametrize(
    ("symbols", "substrate", "adsorbate", "initial", "transferred", "hydrogen", "old_owner", "new_owner"),
    [
        # A substrate C-H proton moves to an adsorbate N.
        (["C", "H", "N"], [0, 1], [2],
         [[0, 0, 0], [0, 0, .97], [5, 0, 0]],
         [[0, 0, 0], [0, 0, .97], [0, 0, 1.9]], 1, 0, 2),
        # An adsorbate N-H proton moves to a substrate C.
        (["C", "N", "H"], [0], [1, 2],
         [[0, 0, 0], [5, 0, 0], [5, 0, .97]],
         [[0, 0, 0], [5, 0, 0], [0, 0, .97]], 2, 1, 0),
    ],
)
def test_hydrogen_ownership_tracks_transfer_in_both_directions(
    symbols, substrate, adsorbate, initial, transferred, hydrogen, old_owner, new_owner
):
    result = detect_trajectory_events(
        [frame(initial), frame(transferred), frame(transferred)], symbols, substrate, adsorbate,
        persistence=2,
    )
    events = [event for event in result if event["event"] == "hydrogen_transfer"]
    assert len(events) == 1
    event = events[0]
    assert event["hydrogen_index"] == hydrogen
    assert event["before"] == old_owner
    assert event["after"] == new_owner
    assert event["old_owner"] == {
        "atom_index": old_owner,
        "role": "substrate" if old_owner in substrate else "adsorbate",
    }
    assert event["new_owner"] == {
        "atom_index": new_owner,
        "role": "substrate" if new_owner in substrate else "adsorbate",
    }
    assert event["hydrogen_role"] == ("substrate" if hydrogen in substrate else "adsorbate")
    assert event["duration_frames"] == event["consecutive_frames"] == 2
    assert event["start_frame"] == 1
    assert event["confirmed_frame"] == 2


def test_hydrogen_owner_short_excursion_and_detach_return_do_not_emit_transfer():
    # H starts on C, is briefly close to N, then returns to C. A separate
    # excursion fully detaches and reattaches to the same C owner.
    symbols = ["C", "H", "N"]
    base = [[0, 0, 0], [0, 0, .97], [5, 0, 0]]
    near_other = [[0, 0, 0], [0, 0, .97], [0, 0, 1.9]]
    detached = [[0, 0, 0], [7, 4, 3], [5, 0, 0]]
    same_owner = detect_trajectory_events(
        [frame(base), frame(detached), frame(base), frame(base)],
        symbols, [0, 1], [2], persistence=2,
    )
    brief_switch = detect_trajectory_events(
        [frame(base), frame(near_other), frame(base)],
        symbols, [0, 1], [2], persistence=2,
    )
    assert not any(event["event"] == "hydrogen_transfer" for event in same_owner + brief_switch)


def test_hydrogen_detaches_then_persistently_binds_a_new_owner():
    symbols = ["C", "H", "N"]
    initial = [[0, 0, 0], [0, 0, .97], [6, 0, 0]]
    detached = [[0, 0, 0], [3, 5, 3], [6, 0, 0]]
    rebound = [[0, 0, 0], [3, 5, 3.97], [3, 5, 3]]
    events = detect_trajectory_events(
        [frame(initial), frame(detached), frame(detached), frame(rebound), frame(rebound)],
        symbols, [0, 1], [2], persistence=2,
    )
    transfers = [event for event in events if event["event"] == "hydrogen_transfer"]
    assert len(transfers) == 1
    assert transfers[0]["before"] == 0
    assert transfers[0]["after"] == 2
    assert transfers[0]["old_owner"]["role"] == "substrate"
    assert transfers[0]["new_owner"]["role"] == "adsorbate"
    assert transfers[0]["start_frame"] == 3
    assert transfers[0]["confirmed_frame"] == 4


def test_contact_switch_denticity_desorption_and_reconstruction_are_annotations():
    initial = [[0, 0, 0], [3, 0, 0], [0, 0, 2]]
    shifted = [[0, 0, 0], [3, 0, 0], [3, 0, 2]]
    detached = [[0.6, 0, 0], [3, 0, 0], [3, 0, 6]]
    frames = [frame(p) for p in [initial, shifted, shifted, detached, detached]]
    events = detect_trajectory_events(frames, ["Cu", "Cu", "O"], [0, 1], [2])
    kinds = {event["event"] for event in events}
    assert {"contact_mode_change", "denticity_change", "desorption_trend", "surface_reconstruction"} <= kinds
    assert all(event["provisional"] for event in events)


def test_bond_hysteresis_does_not_toggle_in_the_on_off_interval():
    frames = [frame([[0, 0, 0], [0, 0, z]]) for z in [1.9, 2.4, 2.4, 1.9]]
    events = detect_trajectory_events(frames, ["Cu", "O"], [0], [1])
    assert not events
    with pytest.raises(ValueError, match="at least two"):
        detect_trajectory_events(frames, ["Cu", "O"], [0], [1], persistence=1)


def test_selection_preserves_strata_uncertain_and_bypass_without_modifying_inputs():
    candidates = [{"stratum": "rare", "energy_eV": 100, "uncertain": True}]
    candidates += [{"stratum": "common", "energy_eV": float(i)} for i in range(9)]
    before = copy.deepcopy(candidates)
    selected = stratified_representatives(candidates, 6, seed=8, bypass_fraction=0.34,
                                          model_info={**MODEL, "qualified": True,
                                                      "validation_evidence": ["declared evidence"]})
    assert selected == stratified_representatives(candidates, 6, seed=8, bypass_fraction=0.34,
                                                  model_info={**MODEL, "qualified": True,
                                                              "validation_evidence": ["declared evidence"]})
    assert selected["energy_ranking_used"]
    assert selected["covered_strata"] == 2
    assert 0 in selected["selected_indices"]
    assert "model_bypass" in selected["selection_reasons"].values()
    assert len(selected["selected_indices"]) == len(set(selected["selected_indices"])) == 6
    assert candidates == before
    unqualified = stratified_representatives(candidates, 1, model_info=MODEL)
    assert not unqualified["energy_ranking_used"]
    assert unqualified["uncovered_strata"]


def test_optional_calculator_and_model_declaration_are_explicit(slab):
    with pytest.raises(ValueError, match="explicit ASE Calculator"):
        pre_relax(slab, [[0, 0, 3]], ["O"], None, model_info=MODEL)
    with pytest.raises(ValueError, match="model_info"):
        scan_normal_shifts(slab, [[0, 0, 3]], ["O"], HarmonicCalculator([[0, 0, 0], [0, 0, 1]]),
                           normal=[0, 0, 1], model_info=None)
