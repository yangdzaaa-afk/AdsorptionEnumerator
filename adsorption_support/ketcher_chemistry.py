"""Strict single-molecule exchange for the embedded Ketcher editor."""
from __future__ import annotations

from copy import deepcopy
import json

from rdkit import Chem

from .drawing_chemistry import drawing_from_molecule, graph_from_drawing, inspect_drawing


def _identity(graph):
    graph = Chem.Mol(graph)
    for atom in graph.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(graph, isomericSmiles=True)


def _concrete(graph):
    if not 0 < graph.GetNumAtoms() <= 500:
        raise ValueError("请选择 1–500 个原子组成的一个分子。")
    if (any(a.HasQuery() or not a.GetAtomicNum() or a.HasProp('_MolFileRLabel')
            or a.HasProp('atomLabel') or a.HasProp('dummyLabel') for a in graph.GetAtoms())
            or any(b.HasQuery() or b.GetBondTypeAsDouble() not in (1., 1.5, 2., 3.) for b in graph.GetBonds())
            or Chem.GetMolSubstanceGroups(graph) or graph.GetStereoGroups()):
        raise ValueError("请展开缩写并使用确定的原子和键。查询原子、R 基团、聚合物和配位虚线不能作为本次单分子导入。")
    if len(Chem.GetMolFrags(graph)) != 1:
        raise ValueError("本次吸附物需要一个连通分子。请连接片段，或分别输入。")


def from_ketcher(molblock, *, spin=None, previous=None):
    """MOL atom order defines the returned drawing. Preserve metadata only with a proven correspondence."""
    if not isinstance(molblock, str) or len(molblock.encode("utf-8")) > 1_000_000 or "$$$$" in molblock:
        raise ValueError("请返回一份单分子 MOL。")
    graph = Chem.MolFromMolBlock(molblock, sanitize=True, removeHs=False, strictParsing=True)
    if graph is None:
        raise ValueError("MOL 无法解析，请检查键级、电荷与氢数。")
    _concrete(graph)
    drawing = drawing_from_molecule(graph, keep_layout=True)
    # A map must be unique and match each atom and each edge, including stereo.
    # Reordering is allowed, identity-changing edits require fresh anchors.
    correspondence = None
    if previous and previous.get("atoms"):
        before = graph_from_drawing(previous)
        old_map = {a.GetAtomMapNum(): a.GetIdx() for a in before.GetAtoms()}
        new_map = {a.GetAtomMapNum(): a.GetIdx() for a in graph.GetAtoms()}
        if (0 not in old_map and set(old_map) == set(new_map) and len(old_map) == before.GetNumAtoms()
                and len(new_map) == graph.GetNumAtoms() and _identity(before) == _identity(graph)):
            order = [old_map[a.GetAtomMapNum()] for a in graph.GetAtoms()]
            aligned = Chem.RenumberAtoms(before, order)
            # Same canonical SMILES alone is insufficient for symmetry-related anchors.
            if (Chem.MolToSmiles(aligned, canonical=False) == Chem.MolToSmiles(graph, canonical=False)):
                correspondence = {old_map[k]: new_map[k] for k in old_map}
    if correspondence is not None:
        drawing["anchors"] = [correspondence[i] for i in previous.get("anchors", [])]
        if previous.get("required_anchors"):
            drawing["required_anchors"] = [correspondence[i] for i in previous["required_anchors"]]
    if spin not in (None, ""):
        if isinstance(spin, bool) or not str(spin).isdigit():
            raise ValueError("自旋多重度应为正整数，未知时留空。")
        drawing["spin_multiplicity"] = int(spin)
    # Enforce the actual native sketcher's representable chemistry, including
    # isotope, directed tetrahedral/double-bond stereo, radicals and explicit H.
    rebuilt = graph_from_drawing(drawing)
    if (_identity(rebuilt) != _identity(graph)
            or [(a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsotope(), a.GetNumRadicalElectrons())
                for a in graph.GetAtoms()] != [
                    (a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsotope(), a.GetNumRadicalElectrons())
                    for a in rebuilt.GetAtoms()]):
        raise ValueError("此结构的立体化学或电子状态无法无损返回，请先在编辑器中明确并核对。")
    info = inspect_drawing(drawing)
    return drawing, info


def initial_payload(drawing):
    """Assign unique transfer maps without changing the user's draft."""
    if not drawing.get("atoms"):
        return {"molblock": "", "spin": "", "formula": "", "previous": deepcopy(drawing)}
    transfer = deepcopy(drawing)
    for index, atom in enumerate(transfer["atoms"]):
        atom["map"] = index + 1
    graph = graph_from_drawing(transfer, connected=False)
    if not transfer.get("anchors"):
        for atom in graph.GetAtoms():
            atom.SetAtomMapNum(0)
    return {"molblock": Chem.MolToMolBlock(graph, forceV3000=True),
            "spin": str(drawing.get("spin_multiplicity", "")), "formula": "",
            "previous": transfer}


def checked_payload(data, previous):
    if not isinstance(data, dict):
        raise ValueError("绘图请求必须为对象。")
    ket = data.get("ket", "")
    if not isinstance(ket, str) or len(ket.encode("utf-8")) > 1_000_000:
        raise ValueError("绘图草稿过大。")
    document = json.loads(ket)
    # MOL export must not silently discard reaction arrows, images or R-group
    # definitions. Retain the complete KET draft for editing on rejection.
    root = document.get("root")
    if (not isinstance(root, dict) or not isinstance(root.get("nodes"), list)
            or len(root["nodes"]) != 1 or root.get("connections") or root.get("templates")
            or any(not isinstance(n, dict) or set(n) != {"$ref"}
                   or document.get(n["$ref"], {}).get("type") != "molecule"
                   for n in root["nodes"])
            or document.get("templates")):
        raise ValueError("请只返回一个具体分子。反应箭头、文本、图像和查询结构请保留为绘图文件。")
    drawing, info = from_ketcher(data.get("molblock"), spin=data.get("spin"), previous=previous)
    return drawing, info
