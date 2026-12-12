"""Graph identity must survive drawing, hydrogen completion and 3D import."""
import json
from copy import deepcopy
from itertools import combinations
import math

import numpy as np
import pytest
from rdkit import Chem
from pymatgen.core import Molecule

from adsorption_support.drawing_chemistry import (
    align_ring, drawing_from_clipboard, drawing_from_source, drawing_to_clipboard,
    graph_from_drawing, inspect_drawing, merge_drawings, save_drawing, sketch_summary,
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


def _benzene(*, kekule=False):
    drawing = drawing_from_source("c1ccccc1")
    if kekule:
        for index, edge in enumerate(drawing["bonds"]):
            edge["order"] = 1 + index % 2
    return drawing


def _attach(drawing, index, template):
    before = deepcopy(drawing)
    points, shared = align_ring(template, drawing, index, explain=True)
    fragment = deepcopy(template)
    for atom, (x, y) in zip(fragment["atoms"], points, strict=True):
        atom.update(x=x, y=y)
    fused = merge_drawings(drawing, fragment, shared=shared)
    assert drawing == before
    assert fused["atoms"][:len(drawing["atoms"])] == drawing["atoms"]
    assert fused["bonds"][:len(drawing["bonds"])] == drawing["bonds"]
    assert fused["anchors"] == drawing["anchors"]
    assert len({a["map"] for a in fused["atoms"]}) == len(fused["atoms"])
    coords = [(a["x"], a["y"]) for a in fused["atoms"]]
    assert min(math.dist(a, b) for a, b in combinations(coords, 2)) > 97.49
    for edge in fused["bonds"]:
        assert math.dist(coords[edge["i"]], coords[edge["j"]]) == pytest.approx(97.5)
    return fused


@pytest.mark.parametrize("kekule,template_kekule", [(True, False), (True, True), (False, True), (False, False)])
def test_benzene_annulation_on_every_edge_then_linear_or_bent_third_ring(kekule, template_kekule):
    benzene = _benzene(kekule=kekule)
    benzene["anchors"] = [0, 5]
    template = _benzene(kekule=template_kekule)
    for index in range(6):
        fused = _attach(benzene, index, template)
        assert drawing_to_clipboard(fused, smiles=True) == "c1ccc2ccccc2c1"
        assert inspect_drawing(fused)["formula"] == "C10H8"
        assert len(fused["atoms"]) == 10 and len(fused["bonds"]) == 11
        with pytest.raises(ValueError, match="共用|共享"):
            align_ring(template, fused, index, explain=True)
        assert align_ring(template, fused, index) is None
    products = []
    blocked = []
    for index in range(11):
        try:
            align_ring(template, fused, index, explain=True)
        except ValueError as exc:
            blocked.append(str(exc))
            continue
        tricycle = _attach(fused, index, template)
        assert inspect_drawing(tricycle)["formula"] == "C14H10"
        products.append(drawing_to_clipboard(tricycle, smiles=True))
    assert len(products) == 6
    assert sum("共用" in error for error in blocked) == 1
    assert sum("价键" in error for error in blocked) == 4
    assert set(products) == {"c1ccc2cc3ccccc3cc2c1", "c1ccc2c(c1)ccc1ccccc12"}


def test_fusion_never_substitutes_heteroatoms_or_accepts_an_occupied_endpoint():
    template = _benzene()
    pyridine = drawing_from_source("n1ccccc1")
    with pytest.raises(ValueError, match="碳|元素"):
        align_ring(template, pyridine, 0, explain=True)
    with pytest.raises(ValueError, match="碳|元素"):
        merge_drawings(pyridine, template, shared={0: 0, 1: 1})
    assert inspect_drawing(_attach(pyridine, 2, template))["formula"] == "C9H7N"
    for change in ({"charge": 1}, {"radicals": 1}, {"hydrogens": 1}):
        benzene = _benzene()
        benzene["atoms"][0].update(change)
        assert align_ring(template, benzene, 0) is None
    substituted = drawing_from_source("Cc1ccccc1")
    assert align_ring(template, substituted, 1) is None
    assert align_ring(template, drawing_from_source("F/C=C/F"), 1) is None


@pytest.mark.parametrize("smiles,formula", [("n1ccccc1", "C9H7N"), ("o1cccc1", "C8H6O"),
                                             ("c1ncc[nH]1", "C7H6N2"), ("c1ccc2ccccc2c1", "C14H10")])
def test_builtin_aromatic_templates_keep_their_heteroatoms_and_explicit_hydrogens(smiles, formula):
    template = drawing_from_source(smiles)
    assert drawing_to_clipboard(template, smiles=True) == Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
    for kekule in (True, False):
        benzene = _benzene(kekule=kekule)
        points, shared = align_ring(template, benzene, 0, explain=True)
        fragment = deepcopy(template)
        for atom, (x, y) in zip(fragment["atoms"], points, strict=True):
            atom.update(x=x, y=y)
        fused = merge_drawings(benzene, fragment, shared=shared)
        assert sketch_summary(fused)["formula"] == formula


def test_sketch_summary_returns_bond_order_and_atom_indices_without_editing_the_graph():
    benzene = _benzene()
    fused = _attach(benzene, 0, benzene)
    for graph, formula, doubles, rings in ((benzene, "C6H6", 3, 1), (fused, "C10H8", 5, 2)):
        before = deepcopy(graph)
        display = sketch_summary(graph)
        assert graph == before
        assert display["formula"] == formula and display["charge"] == 0 and display["fragments"] == 1
        assert len(display["ring_atoms"]) == rings
        assert all(len(set(ring)) == 6 for ring in display["ring_atoms"])
        assert set().union(*display["ring_atoms"]) == set(range(len(graph["atoms"])))
        assert display["display_orders"].count(2) == doubles and set(display["display_orders"]) == {1, 2}
        double_ends = [b[k] for b, order in zip(graph["bonds"], display["display_orders"], strict=True)
                       if order == 2 for k in ("i", "j")]
        assert sorted(double_ends) == list(range(len(graph["atoms"])))
    separate = sketch_summary(drawing_from_source("C.[OH-]"))
    assert separate["fragments"] == 2 and separate["charge"] == -1


def test_annulation_on_a_single_edge_survives_3d_conversion(tmp_path):
    benzene = _benzene(kekule=True)
    benzene["anchors"] = [0, 4]
    fused = _attach(benzene, 0, _benzene())
    saved = save_drawing(fused, tmp_path, seed=61453)
    structure = Chem.MolFromMolFile(saved["path"], removeHs=False)
    assert saved["anchors"] == [1, 5]
    assert structure.GetConformer().Is3D() and structure.GetNumAtoms() == 18
    assert unmap_smiles(structure) == "c1ccc2ccccc2c1"
    assert [structure.GetAtomWithIdx(i).GetAtomMapNum() for i in range(10)] == list(range(1, 11))


def test_geometry_preview_never_runs_rdkit_and_rejects_crossing_or_buried_bonds(monkeypatch):
    from adsorption_support.drawing_chemistry import check_ring_space
    template = _benzene()
    existing = drawing_from_source("C=C")
    triangle = drawing_from_source("C1CC1")
    monkeypatch.setattr(Chem, "SanitizeMol", lambda *_a, **_kw: pytest.fail("preview ran RDKit"))
    with pytest.raises(ValueError, match="环内|重叠"):
        check_ring_space(triangle, template, [(a["x"], a["y"]) for a in triangle["atoms"]])
    for side in (-1, 1):
        points, _ = align_ring(template, existing, 0, pointer=(360, 240 + side * 8), explain=True)
        assert side * (sum(y for _, y in points) / 6 - 240) > 0
    points = [(a["x"], a["y"]) for a in template["atoms"]]
    for atom, x in zip(existing["atoms"], (120, 600), strict=True):
        atom.update(x=x, y=240)
    with pytest.raises(ValueError, match="重叠|交叉"):
        check_ring_space(template, existing, points)
    existing["atoms"][0].update(x=360, y=240)
    existing["atoms"].pop()
    existing["bonds"].clear()
    with pytest.raises(ValueError, match="重叠|环内"):
        check_ring_space(template, existing, points)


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
