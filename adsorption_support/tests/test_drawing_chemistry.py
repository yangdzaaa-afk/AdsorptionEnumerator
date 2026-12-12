"""Graph identity must survive drawing, hydrogen completion and 3D import."""
import json

import numpy as np
import pytest
from rdkit import Chem
from pymatgen.core import Molecule

from adsorption_support.drawing_chemistry import (
    align_ring, drawing_from_clipboard, drawing_from_source, drawing_to_clipboard,
    graph_from_drawing, inspect_drawing, merge_drawings, save_drawing,
)
from adsorption_support.conformers import build_conformers


def unmap_smiles(graph):
    graph = Chem.Mol(graph)
    for atom in graph.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(Chem.RemoveHs(graph), isomericSmiles=True)


@pytest.mark.parametrize("smiles", ["n1ccccc1", "[O-][N+](=O)O", "[NH]O", "[NH4+]", "F[C@](Cl)(Br)I",
                                    "F/C=C/F", "F/C=C\\F", "[13CH3]CO"])
def test_round_trip_preserves_charge_radicals_stereo_and_formula(smiles, tmp_path):
    drawing = drawing_from_source("smiles:" + smiles)
    drawing["anchors"] = [0]
    before = inspect_drawing(drawing)
    saved = save_drawing(drawing, tmp_path)
    graph = Chem.MolFromMolFile(saved["path"], removeHs=False)
    assert graph.GetConformer().Is3D()
    assert unmap_smiles(graph) == unmap_smiles(Chem.MolFromSmiles(smiles))
    assert Chem.GetFormalCharge(graph) == before["charge"]
    assert sum(a.GetNumRadicalElectrons() for a in graph.GetAtoms()) == before["radicals"]
    assert saved["anchors"] == [1]
    assert graph.GetAtomWithIdx(0).GetAtomMapNum() == drawing["atoms"][0]["map"]
    payload = json.loads(next(tmp_path.glob("*.drawing.json")).read_text(encoding="utf-8"))
    assert payload["spin_multiplicity"] is None
    assert payload["drawing"] == drawing


@pytest.mark.parametrize("reader", [drawing_from_source, drawing_from_clipboard])
def test_drawing_text_never_parses_only_the_ascii_prefix(reader):
    for text in ("CO₂", "CO2"):
        assert unmap_smiles(graph_from_drawing(reader(text))) == "O=C=O"
    for text in ("smiles:CO₂", "CO₂⁻", "O⁻", "CO\nC"):
        with pytest.raises(ValueError):
            reader(text)
    assert unmap_smiles(graph_from_drawing(reader("smiles:CO"))) == "CO"


def test_explicit_zero_hydrogens_does_not_turn_intermediate_into_parent():
    drawing = {"atoms": [{"symbol": "N", "x": 0, "y": 0, "radicals": 2, "hydrogens": 1}],
               "bonds": [], "anchors": [0]}
    info = inspect_drawing(drawing)
    assert info["hydrogens"] == 1 and info["radicals"] == 2
    drawing["atoms"][0].update(hydrogens=0, radicals=3)
    info = inspect_drawing(drawing)
    assert info["hydrogens"] == 0 and info["radicals"] == 3


@pytest.mark.parametrize(("source", "declared"), [("[OH]", 0), ("[O]", 1), ("[OH-]", 1)])
def test_inconsistent_radical_count_is_not_silently_rewritten(source, declared, tmp_path):
    drawing = drawing_from_source(source)
    drawing["atoms"][0]["radicals"] = declared
    with pytest.raises(ValueError, match="原子 #1.*自由基电子"):
        inspect_drawing(drawing)
    with pytest.raises(ValueError, match="原子 #1.*自由基电子"):
        save_drawing(drawing, tmp_path)
    assert drawing["atoms"][0]["radicals"] == declared
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("source", ["[OH-]", "[O]", "[NH]O", "F/C=C\\F", "F[C@](Cl)(Br)I", "[13CH3]CO"])
def test_standard_clipboard_preserves_chemical_identity(source):
    drawing = drawing_from_source(source)
    drawing["anchors"] = [0]
    block = drawing_to_clipboard(drawing)
    assert "M  END" in block and "AdsorptionAnchors" in block
    restored = drawing_from_clipboard(block.replace("\n", "\r\n"))
    before, after = inspect_drawing(drawing), inspect_drawing(restored)
    for key in ("formula", "charge", "radicals", "smiles", "anchors"):
        assert before[key] == after[key]
    smiles = drawing_to_clipboard(drawing, smiles=True)
    assert unmap_smiles(Chem.MolFromSmiles(smiles)) == unmap_smiles(Chem.MolFromSmiles(source))
    assert unmap_smiles(graph_from_drawing(drawing_from_clipboard(smiles))) == unmap_smiles(Chem.MolFromSmiles(source))


@pytest.mark.parametrize(("source", "multiplicity", "anchors"), [("[O]", 1, []), ("[OH]", 2, [0])])
def test_sdf_round_trip_keeps_declared_spin_without_inference(source, multiplicity, anchors, tmp_path):
    drawing = drawing_from_source(source)
    drawing.update(spin_multiplicity=str(multiplicity), anchors=anchors)
    text = drawing_to_clipboard(drawing)
    assert f">  <AdsorptionSpinMultiplicity>\n{multiplicity}\n" in text
    restored = drawing_from_clipboard(text.replace("\n", "\r\n"))
    path = tmp_path / "intermediate.sdf"
    path.write_text(text, encoding="utf-8")
    for candidate in (restored, drawing_from_source(str(path))):
        assert inspect_drawing(candidate)["spin_multiplicity"] == multiplicity
        assert candidate["anchors"] == anchors
        assert candidate["atoms"][0]["radicals"] == drawing["atoms"][0]["radicals"]
    plain_mol = text.split(">  <", 1)[0]
    assert inspect_drawing(drawing_from_clipboard(plain_mol))["spin_multiplicity"] is None
    mismatched_spin = text.replace(f"<AdsorptionSpinMultiplicity>\n{multiplicity}\n",
                                  f"<AdsorptionSpinMultiplicity>\n{multiplicity + 1}\n")
    with pytest.raises(ValueError, match="分子电荷与多重度不相容"):
        drawing_from_clipboard(mismatched_spin)


def test_ring_fusion_reuses_edge_and_preserves_surface_anchor_mapping():
    benzene = drawing_from_source("c1ccccc1")
    benzene["anchors"] = [0]
    template = drawing_from_source("c1ccccc1")
    edge_points, shared = align_ring(template, benzene, 0)
    for atom, (x, y) in zip(template["atoms"], edge_points):
        atom.update(x=x, y=y)
    fused = merge_drawings(benzene, template, shared=shared)
    assert fused["atoms"][:6] == benzene["atoms"]
    assert fused["anchors"] == [0]
    assert len(fused["atoms"]) == 10 and len(fused["bonds"]) == 11
    assert unmap_smiles(graph_from_drawing(fused)) == "c1ccc2ccccc2c1"
    assert align_ring(template, drawing_from_source("CC"), 0) is None


def test_dummy_atoms_disconnected_graphs_and_bad_valence_are_rejected():
    with pytest.raises(ValueError, match="哑原子"):
        graph_from_drawing({"atoms": [{"symbol": "*", "x": 0, "y": 0}]})
    disconnected = drawing_from_source("C.O")
    with pytest.raises(ValueError, match="连通"):
        inspect_drawing(disconnected)
    bad = drawing_from_source("CF")
    bad["bonds"][0]["order"] = 3
    with pytest.raises(ValueError):
        inspect_drawing(bad)


def test_saved_graph_feeds_reference_ensemble_without_changing_atom_order(tmp_path):
    drawing = drawing_from_source("CCCC")
    saved = save_drawing(drawing, tmp_path)
    graph = Chem.MolFromMolFile(saved["path"], removeHs=False)
    reference = Molecule([a.GetSymbol() for a in graph.GetAtoms()], graph.GetConformer().GetPositions(),
                         properties={"source_molblock": Chem.MolToMolBlock(graph)})
    output, info = build_conformers(reference, None, count=64, reference_policy="auto_ensemble")
    assert len(output) >= 2
    assert info["requested_count"] == 64
    assert info["budget_allocation"]["allocated"] == 12
    np.testing.assert_array_equal(output[0].cart_coords, reference.cart_coords)
    assert all([a.specie.symbol for a in sample] == [a.specie.symbol for a in reference] for sample in output)
