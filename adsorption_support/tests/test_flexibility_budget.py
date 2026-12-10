"""The new policy is finite, explicit and leaves the historical path intact."""
import pytest
from rdkit import Chem

from adsorption_support.conformers import build_conformers, conformer_allocation
from adsorption_support.tests.test_conformers import from_smiles


@pytest.mark.parametrize("smiles,expected", [("O", 1), ("n1ccccc1", 1), ("CCCC", 12),
                                            ("C1CCCCC1", 12), ("CCCCCCCCCCCC", 64)])
def test_graph_flexibility_controls_bounded_allocation(smiles, expected):
    assert conformer_allocation(Chem.AddHs(Chem.MolFromSmiles(smiles)), 1000)["allocated"] == expected
    assert conformer_allocation(Chem.AddHs(Chem.MolFromSmiles(smiles)), 2)["allocated"] <= 2


def test_rigid_molecule_allocates_one_and_records_original_request():
    output, info = build_conformers(from_smiles("O"), "O", count=64, reference_policy="auto_ensemble")
    assert len(output) == 1
    assert info["requested_count"] == 64
    assert info["budget_allocation"]["allocated"] == 1


def test_open_shell_auto_policy_does_not_apply_unqualified_force_field(monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("open-shell force-field optimization must be skipped")
    monkeypatch.setattr("adsorption_support.conformers._optimize", reject)
    output, info = build_conformers(from_smiles("[CH2]CCC"), "[CH2]CCC", count=16,
                                    reference_policy="auto_ensemble")
    assert output
    assert info["optimization_skip_reason"] == "charged_or_open_shell_force_field_unqualified"
