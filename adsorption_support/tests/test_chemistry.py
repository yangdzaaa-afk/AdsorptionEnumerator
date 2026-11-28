"""Chemical hypotheses are tested against roles, not molecule-name lists."""

from types import SimpleNamespace

import numpy as np
from pymatgen.core import Lattice, Molecule, Structure
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from adsorption_support.binding import _graph, enumerate_binding_modes
from adsorption_support.chemistry import apply_chemistry_policy, chemical_anchor_rejection
from adsorption_support.pipeline import _plan
from adsorption_support.geometry import SamplingOptions
from adsorption_support.screening import ContactScreen


def molecular(smiles, **properties):
    graph = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(graph, randomSeed=61453) == 0
    return Molecule([atom.GetSymbol() for atom in graph.GetAtoms()],
                    graph.GetConformer().GetPositions(), charge=Chem.GetFormalCharge(graph),
                    properties={"source_molblock": Chem.MolToMolBlock(graph),
                                "graph_source": "provided_by_smiles", **properties})


def analyzed(smiles, **properties):
    molecule = molecular(smiles, **properties)
    raw = enumerate_binding_modes(molecule, "all")
    modes, analysis = apply_chemistry_policy(molecule, _graph(molecule), raw)
    return molecule, modes, analysis


def singles(modes):
    return {row["anchors"][0]: row for row in modes
            if row["kind"] == "single" and row.get("interaction_type") != "hydrogen_bond"}


@pytest.mark.parametrize("smiles", ["CO", "CCO", "CC(C)(C)O", "COC", "CC(=O)O", "CC(=O)N"])
def test_saturated_carbon_is_not_an_intact_sigma_anchor_but_remains_in_geometry(smiles):
    molecule, modes, analysis = analyzed(smiles)
    graph = _graph(molecule)
    blocked = {atom.GetIdx() for atom in graph.GetAtoms()
               if atom.GetSymbol() == "C" and atom.GetDegree() == 4}
    assert blocked
    assert not (set(singles(modes)) & blocked)
    assert not any(set(row["anchors"]) & blocked for row in modes if row["kind"] == "pair")
    assert any(row["kind"] == "free" for row in modes)
    assert analysis["excluded_mode_count"] > 0
    assert len(analysis["atoms"]) == len(molecule)


def test_carbonyl_co_is_ranked_through_carbon_instead_of_formal_charge_magnitude():
    molecule, modes, analysis = analyzed("[C-]#[O+]")
    ranked = singles(modes)
    assert ranked[0]["priority"] > ranked[1]["priority"]
    assert "carbon_monoxide_c" in analysis["atoms"][0]["roles"]
    assert {molecule[i].specie.symbol for i in ranked} == {"C", "O"}


@pytest.mark.parametrize("smiles,index", [("[NH4+]", 0), ("C[N+](C)(C)C", 1),
                                         ("C[N+](=O)[O-]", 1), ("C[N+]#[C-]", 1)])
def test_non_donor_nitrogen_is_excluded_without_removing_ionic_or_oxygen_modes(smiles, index):
    _, modes, analysis = analyzed(smiles)
    assert index not in singles(modes)
    assert any(row["kind"] == "free" for row in modes)
    assert analysis["atoms"][index]["sigma_eligible"] is False
    if "[O-]" in smiles:
        assert any(row["kind"] == "single" and row["anchors"][0] in (2, 3) for row in modes)


def test_amide_and_pyrrole_are_distinguished_from_amine_and_pyridine():
    _, _, amine = analyzed("CN")
    _, _, amide = analyzed("CC(=O)N")
    assert amide["atoms"][3]["priority"] < amine["atoms"][1]["priority"]
    _, pyrrole_modes, pyrrole = analyzed("c1cc[nH]c1")
    assert not pyrrole["atoms"][3]["sigma_eligible"]
    assert any(mode["kind"] == "ring" for mode in pyrrole_modes)
    _, pyridine_modes, pyridine = analyzed("c1ccncc1")
    assert pyridine["atoms"][3]["sigma_eligible"]
    assert {"single", "ring", "free"} <= {mode["kind"] for mode in pyridine_modes}
    _, _, deprotonated_amide = analyzed("CC(=O)[NH-]")
    assert deprotonated_amide["atoms"][3]["priority"] > amide["atoms"][3]["priority"]


@pytest.mark.parametrize("smiles", ["Cn1cccc1", "CCn1cccc1", "Cn1ccnc1"])
def test_n_substituted_pyrrole_n_is_not_promoted_to_a_pyridine_donor(smiles):
    molecule, modes, analysis = analyzed(smiles)
    graph = _graph(molecule)
    pyrrole_indices = {atom.GetIdx() for atom in graph.GetAtoms()
                       if atom.GetSymbol() == "N" and atom.GetIsAromatic() and atom.GetDegree() == 3}
    assert pyrrole_indices
    assert not (pyrrole_indices & set(singles(modes)))
    assert all(analysis["atoms"][index]["roles"] == ["pyrrole_like_nitrogen"] for index in pyrrole_indices)
    assert any(mode["kind"] == "ring" for mode in modes)
    if smiles == "Cn1ccnc1":
        assert any(atom.GetSymbol() == "N" and atom.GetIdx() in singles(modes) for atom in graph.GetAtoms())


@pytest.mark.parametrize("smiles", ["CC(=O)[O-]", "C[N+](=O)[O-]", "[O-][N+](=O)[O-]"])
def test_resonance_equivalent_terminal_oxygens_receive_equal_sampling_weights(smiles):
    molecule, modes, analysis = analyzed(smiles)
    oxygens = [atom.GetIdx() for atom in _graph(molecule).GetAtoms() if atom.GetSymbol() == "O"]
    assert len({analysis["atoms"][index]["priority"] for index in oxygens}) == 1
    assert len({singles(modes)[index]["chemistry_weight"] for index in oxygens}) == 1
    assert {analysis["atoms"][index]["formal_charge"] for index in oxygens} == {0, -1}


@pytest.mark.parametrize("smiles", ["O=C1CCCCC1", "O=C1CCCC1", "C1=CCCCC1"])
def test_isolated_or_exocyclic_pi_bond_does_not_make_a_whole_ring_pi_face(smiles):
    _, modes, _ = analyzed(smiles)
    ring = next(mode for mode in modes if mode["kind"] == "ring")
    assert ring.get("interaction_type") == "weak_face"
    assert ring["priority"] == 1.
    assert any(mode["kind"] == "pi" and mode["priority"] > 1 for mode in modes)


def test_protonated_carboxyl_oxygens_remain_distinct_and_conjugated_ring_remains_high_priority():
    molecule, modes, analysis = analyzed("CC(=O)O")
    oxygens = [atom.GetIdx() for atom in _graph(molecule).GetAtoms() if atom.GetSymbol() == "O"]
    assert all("resonance_priority_group" not in analysis["atoms"][index] for index in oxygens)
    assert len({singles(modes)[index]["priority"] for index in oxygens}) == 2
    _, modes, _ = analyzed("c1ccncc1")
    ring = next(mode for mode in modes if mode["kind"] == "ring")
    assert ring["priority"] == 4. and ring.get("interaction_type") != "weak_face"


@pytest.mark.parametrize("smiles", ["[CH3]", "[O-]C", "[C]", "C=C", "C#N", "O=C=O", "OO", "N=O"])
def test_radical_unsaturated_and_ambidentate_chemistry_has_kept_modes(smiles):
    _, modes, analysis = analyzed(smiles)
    assert analysis["hard_filter_active"]
    assert singles(modes)
    assert any(mode["kind"] == "free" for mode in modes)
    if smiles in {"C=C", "C#N", "O=C=O"}:
        assert any(mode["kind"] == "pi" for mode in modes)


@pytest.mark.parametrize("properties", [
    {"graph_source": "inferred_from_coordinates", "graph_confidence": "inferred"},
    {"electronic_state": {"graph_charge_differs_from_requested_state": True}},
])
def test_uncertain_graph_or_electronic_state_does_not_hard_delete_anchors(properties):
    _, modes, analysis = analyzed("CO", **properties)
    assert not analysis["hard_filter_active"]
    assert 0 in singles(modes)
    assert analysis["excluded_mode_count"] == 0


def test_geometry_policy_and_unsupported_elements_preserve_all_hypotheses():
    for smiles, policy in [("CO", "geometry"), ("CS", "chon")]:
        molecule = molecular(smiles)
        raw = enumerate_binding_modes(molecule)
        modes, analysis = apply_chemistry_policy(molecule, _graph(molecule), raw, policy)
        assert modes == raw
        assert not analysis["hard_filter_active"]


def test_bond_list_without_provenance_is_not_treated_as_an_explicit_graph():
    molecule = molecular("CO")
    graph = _graph(molecule)
    molecule.properties.clear()
    raw = enumerate_binding_modes(molecule)
    modes, analysis = apply_chemistry_policy(molecule, graph, raw)
    assert analysis["graph_source"] == "unknown" and not analysis["hard_filter_active"]
    assert 0 in singles(modes)


def test_last_screen_rejects_an_injected_saturated_anchor_but_not_pi_or_extra_neighbours():
    molecule, _, analysis = analyzed("CO")
    pose = {"mode": {"kind": "single", "anchors": [0]}, "contacts": []}
    assert chemical_anchor_rejection(pose, analysis) == "invalid_chemical_anchor"
    assert chemical_anchor_rejection({"mode": {"kind": "single", "anchors": [1]}}, analysis) is None
    assert chemical_anchor_rejection({"mode": {"kind": "free", "anchors": []}}, analysis) is None
    slab = Structure(Lattice.cubic(20), ["Cu"], [[0., 0., 0.]])
    screen = ContactScreen(slab, SamplingOptions())
    screen.molecular_analysis = analysis
    candidate = {**pose, "coords": molecule.cart_coords + [0, 0, 5], "normal": [0, 0, 1]}
    checked = list(screen.variants(candidate, [site.specie.symbol for site in molecule]))
    assert len(checked) == 1 and checked[0]["reason"] == "invalid_chemical_anchor"


def test_surface_bound_h_is_not_mislabelled_as_an_ordinary_sigma_acceptor():
    _, _, analysis = analyzed("CO")
    pose = {"mode": {"kind": "single", "anchors": [1]},
            "contacts": [{"surface_index": 7, "contact_class": "chemical"}]}
    assert chemical_anchor_rejection(pose, analysis, {"bound_hydrogen_indices": [8]}) == "surface_bound_h_not_sigma_center"
    assert chemical_anchor_rejection(pose, analysis, {"bound_hydrogen_indices": [9]}) is None


def test_default_heavy_selection_adds_only_polar_donor_hydrogen_hypotheses():
    molecule = molecular("CO")
    modes = enumerate_binding_modes(molecule, include_donor_hydrogens=True)
    kept, _ = apply_chemistry_policy(molecule, _graph(molecule), modes)
    hbonds = [row for row in kept if row.get("interaction_type") == "hydrogen_bond"]
    assert len(hbonds) == 1
    graph = _graph(molecule)
    assert graph.GetAtomWithIdx(hbonds[0]["anchors"][0]).GetNeighbors()[0].GetSymbol() == "O"


def test_saturated_ring_is_weak_face_exploration_not_pi_priority():
    _, modes, _ = analyzed("C1CCCCC1")
    ring = next(row for row in modes if row["kind"] == "ring")
    assert ring["interaction_type"] == "weak_face" and ring["priority"] == 1.


def test_priority_allocates_extra_budget_while_preserving_every_retained_stratum():
    streams = [{"budget_weight": weight} for weight in (5, 1, 1)]
    total, allocations = _plan(streams, SimpleNamespace(max_candidates=12, budget_per_stratum=6))
    assert total == sum(allocations) == 12
    assert all(1 <= value <= 6 for value in allocations)
    assert allocations[0] > allocations[1]
    assert allocations[1] == allocations[2]
    equal_total, equal = _plan([{}, {}, {}], SimpleNamespace(max_candidates=8, budget_per_stratum=6))
    assert equal_total == 8 and equal == [3, 3, 2]
    np.testing.assert_array_equal(allocations, _plan(streams, SimpleNamespace(max_candidates=12, budget_per_stratum=6))[1])
