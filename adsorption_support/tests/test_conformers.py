"""Focused checks for real RDKit sampling and explicit fallback outcomes."""

from collections import Counter
from unittest.mock import patch

import numpy as np
from pymatgen.core import Molecule
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from adsorption_support.conformers import build_conformers


def from_smiles(smiles):
    graph = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(graph, randomSeed=52) == 0
    return Molecule(
        [atom.GetSymbol() for atom in graph.GetAtoms()],
        graph.GetConformer().GetPositions(),
        charge=Chem.GetFormalCharge(graph),
    )


def test_butane_has_multiple_distinct_optimized_conformers_and_is_reproducible():
    molecule = from_smiles("CCCC")
    output, metadata = build_conformers(molecule, "CCCC", reference_policy="resample", count=24)
    repeated, repeated_metadata = build_conformers(molecule, "CCCC", reference_policy="resample", count=24)
    assert len(output) >= 2
    assert metadata["generated_count"] == 24
    assert metadata["kept_count"] == len(output)
    assert metadata["optimization_summary"] == {"converged": 24}
    assert metadata["force_field"] == "MMFF94"
    assert not metadata["energy_window_applied"]
    assert any(r.get("rejection_reason") == "duplicate_rmsd" for r in metadata["conformers"])
    assert metadata == repeated_metadata
    for first, second in zip(output, repeated, strict=True):
        assert np.allclose(first.cart_coords, second.cart_coords)
        assert Counter(first.species) == Counter(molecule.species)
        assert first.properties["force_field"] == "MMFF94"
        assert first.properties["energy_kcal_mol"] is not None


def test_energy_window_filters_higher_minima():
    _, metadata = build_conformers(from_smiles("CCCC"), "CCCC", count=24, energy_window=0.1, prune_energy=True, reference_policy="resample")
    assert metadata["energy_window_applied"]
    assert any(r.get("rejection_reason") == "outside_energy_window" for r in metadata["conformers"])
    minimum = metadata["minimum_energy_kcal_mol"]
    assert all(e <= minimum + 0.1 for e in metadata["energies_kcal_mol"])


def test_default_energy_window_annotates_without_discarding_higher_minima():
    output, metadata = build_conformers(from_smiles("CCCC"), "CCCC", count=24, energy_window=0.1, reference_policy="resample")
    assert not metadata["energy_window_applied"]
    assert not metadata["energy_pruning_requested"]
    assert any(r.get("outside_energy_window") for r in metadata["conformers"])
    assert any(m.properties["energy_kcal_mol"] > metadata["minimum_energy_kcal_mol"] + 0.1 for m in output)


def test_local_reference_default_preserves_coordinates_and_records_graph():
    molecule = from_smiles("O=C=O")
    # Deliberately supply a reference geometry different from MMFF's minimum.
    molecule = Molecule(molecule.species, [[-1.16, 0, 0], [0, 0, 0], [1.16, 0, 0]])
    graph = Chem.MolFromSmiles("O=C=O")
    molecule.properties["source_molblock"] = Chem.MolToMolBlock(graph)
    with patch("adsorption_support.conformers.AllChem.EmbedMultipleConfs", side_effect=AssertionError("must not reembed")):
        with patch("adsorption_support.conformers._optimize", side_effect=AssertionError("must not optimize reference")):
            output, metadata = build_conformers(molecule, None, count=12, optimize=True)
    assert metadata["reference_geometry_preserved"]
    assert metadata["method"] == "reference_geometry"
    assert metadata["generated_count"] == 0
    assert metadata["kept_count"] == 1
    assert metadata["optimization_summary"] == {"reference_preserved": 1}
    np.testing.assert_array_equal(output[0].cart_coords, molecule.cart_coords)
    assert len(output[0].properties["molecular_bonds"]) == 2
    assert all(b["order"] == 2 for b in output[0].properties["molecular_bonds"])
    assert output[0].properties["source_molblock"]


def test_explicit_reference_marker_preserves_geometry_even_with_smiles():
    molecule = Molecule(["O", "C", "O"], [[-1.16, 0, 0], [0, 0, 0], [1.16, 0, 0]],
                        properties={"reference_geometry": {"source": "test reference", "version": 1}})
    with patch("adsorption_support.conformers.AllChem.EmbedMultipleConfs", side_effect=AssertionError("reference lock")):
        output, metadata = build_conformers(molecule, "O=C=O")
    assert metadata["reference_source"] == molecule.properties["reference_geometry"]
    assert metadata["reference_geometry_preserved"]
    np.testing.assert_array_equal(output[0].cart_coords, molecule.cart_coords)


def test_reference_marker_requires_graph_to_match_coordinate_atom_order():
    molecule = Molecule(["C", "O", "O"], [[0, 0, 0], [-1.16, 0, 0], [1.16, 0, 0]],
                        properties={"reference_geometry": "test C-first reference"})
    with pytest.raises(ValueError, match="explicit consistent atom mapping"):
        build_conformers(molecule, "O=C=O")
    graph = Chem.RenumberAtoms(Chem.MolFromSmiles("O=C=O"), [1, 0, 2])
    molecule.properties["source_molblock"] = Chem.MolToMolBlock(graph)
    output, metadata = build_conformers(molecule, "O=C=O")
    assert metadata["reference_geometry_preserved"]
    np.testing.assert_array_equal(output[0].cart_coords, molecule.cart_coords)


def test_local_coordinates_use_inferred_bond_orders_without_changing_atoms():
    molecule = from_smiles("CCO")
    output, metadata = build_conformers(molecule, None, count=8, reference_policy="resample")
    assert metadata["graph_status"] == "inferred_from_coordinates"
    assert metadata["generated_count"] == 8
    assert output
    for conformer in output:
        assert list(conformer.species) == list(molecule.species)


def test_local_molblock_takes_priority_over_inference_and_preserves_atom_order():
    smiles = "F[C@](Cl)(Br)C"
    molecule = from_smiles(smiles)
    graph = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(graph, randomSeed=52) == 0
    molecule.properties["source_molblock"] = Chem.MolToMolBlock(graph)
    with patch("adsorption_support.conformers._from_coordinates", side_effect=AssertionError("must not infer")):
        output, metadata = build_conformers(molecule, None, count=4)
    assert metadata["graph_status"] == "provided_by_local_file"
    assert metadata["source"] == "local_molblock"
    assert "@" in metadata["canonical_smiles"]
    assert output
    for conformer in output:
        assert list(conformer.species) == list(molecule.species)


def test_local_molblock_does_not_add_hydrogens():
    graph = Chem.MolFromSmiles("C=O")
    assert AllChem.EmbedMolecule(graph, randomSeed=52) == 0
    molecule = Molecule([a.GetSymbol() for a in graph.GetAtoms()], graph.GetConformer().GetPositions())
    molecule.properties["source_molblock"] = Chem.MolToMolBlock(graph)
    output, metadata = build_conformers(molecule, None, count=2, optimize=False)
    assert metadata["graph_status"] == "provided_by_local_file"
    assert len(molecule) == 2
    assert all(len(conformer) == 2 for conformer in output)


def test_invalid_or_mismatching_explicit_graph_is_not_silently_inferred():
    molecule = from_smiles("CCO")
    molecule.properties["source_molblock"] = "not a molblock"
    with pytest.raises(ValueError, match="explicit local graph is invalid"):
        build_conformers(molecule, None)
    graph = Chem.AddHs(Chem.MolFromSmiles("O"))
    molecule.properties["source_molblock"] = Chem.MolToMolBlock(graph)
    with pytest.raises(ValueError, match="atom count"):
        build_conformers(molecule, None)
    molecule = from_smiles("CCO")
    graph = Chem.AddHs(Chem.MolFromSmiles("COC"))
    molecule.properties["source_molblock"] = Chem.MolToMolBlock(graph)
    with pytest.raises(ValueError, match="atom order"):
        build_conformers(molecule, None)
    molecule = from_smiles("CCO")
    graph = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    molecule.properties["source_molblock"] = Chem.MolToMolBlock(graph)
    molecule.set_charge_and_spin(1)
    with pytest.raises(ValueError, match="formal charge"):
        build_conformers(molecule, None)


def test_local_graph_failure_returns_original_geometry_with_explanation():
    molecule = from_smiles("CCO")
    with patch("adsorption_support.conformers.rdDetermineBonds.DetermineBondOrders", side_effect=ValueError("cannot assign bond orders")):
        output, metadata = build_conformers(molecule, None)
    assert metadata["status"] == "single_conformer"
    assert metadata["generated_count"] == 0
    assert metadata["kept_count"] == 1
    assert metadata["graph_status"] == "inference_failed"
    assert metadata["reference_geometry_preserved"]
    assert "cannot assign bond orders" in metadata["reason"]
    assert np.array_equal(output[0].cart_coords, molecule.cart_coords)


@pytest.mark.parametrize("smiles", ["CC.O", "[Na+].[Cl-]"])
def test_smiles_fragments_are_rejected(smiles):
    with pytest.raises(ValueError, match="select a single intermediate"):
        build_conformers(from_smiles(smiles), smiles)


def test_coordinate_only_disconnected_inference_preserves_geometry_with_low_confidence():
    molecule = Molecule(["C", "C"], [[0, 0, 0], [20, 0, 0]])
    output, metadata = build_conformers(molecule, None)
    assert metadata["graph_status"] == "inference_failed"
    assert metadata["graph_confidence"] == "low"
    assert "multiple disconnected fragments" in metadata["reason"]
    np.testing.assert_array_equal(output[0].cart_coords, molecule.cart_coords)
    assert "molecular_bonds" not in output[0].properties


def test_single_atom_is_stable():
    molecule = Molecule(["C"], [[1, 2, 3]])
    for smiles in (None, "[C]"):
        output, metadata = build_conformers(molecule, smiles)
        assert metadata["status"] == "single_conformer"
        assert len(output) == 1
        assert np.array_equal(output[0].cart_coords, molecule.cart_coords)
        assert output[0].properties["conformer_id"] == 0


def test_no_optimization_and_force_field_failure_are_distinguished():
    molecule = from_smiles("O=C=O")
    output, metadata = build_conformers(molecule, "O=C=O", count=12, reference_policy="resample", optimize=False)
    assert len(output) == 1
    assert metadata["optimization_summary"] == {"not_requested": 12}
    assert not metadata["energy_window_applied"]
    with patch("adsorption_support.conformers._force_field", return_value=(None, None)):
        output, metadata = build_conformers(molecule, "O=C=O", count=12, reference_policy="resample")
    assert output
    assert metadata["optimization_summary"] == {"unsupported": 12}
    assert all(e is None for e in metadata["energies_kcal_mol"])


def test_uff_fallback_is_used_when_mmff_has_no_parameters():
    smiles = "CC"
    with patch("adsorption_support.conformers.AllChem.MMFFHasAllMoleculeParams", return_value=False):
        output, metadata = build_conformers(from_smiles(smiles), smiles, count=4, reference_policy="resample")
    assert metadata["force_field"] == "UFF"
    assert metadata["optimization_summary"] == {"converged": 4}
    assert len(output) == 1
    assert output[0].properties["force_field"] == "UFF"


def test_all_atom_default_keeps_oh_rotamers_that_heavy_atom_rmsd_merges():
    molecule = from_smiles("CCO")
    output, metadata = build_conformers(molecule, "CCO", reference_policy="resample", count=24)
    heavy, heavy_metadata = build_conformers(molecule, "CCO", reference_policy="resample", count=24, rmsd_atoms="heavy")
    assert len(output) > len(heavy)
    assert len(heavy) == 1
    assert metadata["rmsd_atoms"] == "all_atoms"
    assert heavy_metadata["rmsd_atoms"] == "heavy_atoms"
    assert metadata["rmsd_max_matches"] == 10000
    assert metadata["rmsd_mapping_exhaustive"] is False
    assert "not guaranteed" in metadata["rmsd_mapping_note"]


def test_rmsd_uses_finite_symmetry_mapping_limit():
    from adsorption_support import conformers

    with patch("adsorption_support.conformers.rdMolAlign.GetBestRMS", wraps=conformers.rdMolAlign.GetBestRMS) as alignment:
        build_conformers(from_smiles("O=C=O"), "O=C=O", count=2, reference_policy="resample")
    assert alignment.call_count == 1
    assert alignment.call_args.kwargs["maxMatches"] == 10000


def test_stereochemistry_is_preserved():
    smiles = "F[C@](Cl)(Br)C"
    molecule = from_smiles(smiles)
    output, metadata = build_conformers(molecule, smiles, reference_policy="resample", count=6)
    assert "@" in metadata["canonical_smiles"]
    reference = Chem.AddHs(Chem.MolFromSmiles(smiles))
    expected = Chem.FindMolChiralCenters(reference, includeUnassigned=False)
    for sampled in output:
        graph = Chem.Mol(reference)
        conf = Chem.Conformer(len(sampled))
        for index, xyz in enumerate(sampled.cart_coords):
            conf.SetAtomPosition(index, tuple(xyz))
        graph.RemoveAllConformers()
        graph.AddConformer(conf)
        Chem.AssignAtomChiralTagsFromStructure(graph, replaceExistingTags=True)
        Chem.AssignStereochemistry(graph, cleanIt=True, force=True)
        assert Chem.FindMolChiralCenters(graph, includeUnassigned=False) == expected


def test_optimizer_nonconvergence_and_failure_are_not_reported_as_success():
    molecule = from_smiles("CCCC")
    fake = {
        "conformer_id": 0,
        "energy_kcal_mol": 12.5,
        "force_field": "MMFF94",
        "optimization_status": "not_converged",
        "kept": False,
    }
    with patch("adsorption_support.conformers._optimize", return_value=fake):
        _, metadata = build_conformers(molecule, "CCCC", reference_policy="resample", count=1)
    assert metadata["optimization_summary"] == {"not_converged": 1}
    assert not metadata["energy_window_applied"]


def test_invalid_count_or_composition_is_rejected():
    with pytest.raises(ValueError, match="positive integer"):
        build_conformers(from_smiles("O"), "O", count=0)
    with pytest.raises(ValueError, match="composition"):
        build_conformers(Molecule(["C"], [[0, 0, 0]]), "C")
    with pytest.raises(ValueError, match="rmsd_atoms"):
        build_conformers(from_smiles("O"), "O", rmsd_atoms="something_else")


@pytest.mark.parametrize("optimize", [True, False])
def test_recognized_smiles_co2_uses_ase_g2_reference_without_force_field(optimize):
    from ase.build import molecule as ase_molecule

    molecule = from_smiles("O=C=O")
    with patch("adsorption_support.conformers._optimize", side_effect=AssertionError("reference must not optimize")):
        output, metadata = build_conformers(molecule, "O=C=O", optimize=optimize)
    reference = ase_molecule("CO2")
    # ASE orders CO2 C,O,O; compare its actual C-O length independently.
    symbols = reference.get_chemical_symbols()
    carbon = symbols.index("C")
    oxygen = symbols.index("O")
    expected_length = np.linalg.norm(reference.positions[carbon] - reference.positions[oxygen])
    assert metadata["method"] == "ASE_G2"
    assert metadata["reference_geometry_preserved"]
    assert metadata["reference_source"]["entry"] == "CO2"
    assert metadata["force_field"] is None
    assert metadata["generated_count"] == 0
    assert metadata["kept_count"] == 1
    assert [site.specie.symbol for site in output[0]] == ["O", "C", "O"]
    assert np.linalg.norm(output[0][0].coords - output[0][1].coords) == pytest.approx(expected_length)
    assert np.linalg.norm(output[0][2].coords - output[0][1].coords) == pytest.approx(expected_length)
    assert len(output[0].properties["molecular_bonds"]) == 2
    assert output[0].properties["source_molblock"]
