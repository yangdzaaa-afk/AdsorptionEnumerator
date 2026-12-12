"""Validated graph exchange for the offline sketcher; no GUI imports.

Called by a background worker. Drawing atoms keep their order, atom maps,
formal charges, explicit-H choices and radicals through 2D -> 3D conversion.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
import json

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

from .identity import (AMBIGUOUS_INPUTS, DIATOMIC_SMILES, FORMULA_SMILES, SPIN_MULTIPLICITY_PROPERTY,
                       normalize_known_formula, parse_smiles, sdf_declarations, with_identity)


class DrawingAtomError(ValueError):
    def __init__(self, atom_index, message):
        self.atom_index = atom_index
        super().__init__(f"原子 #{atom_index + 1} {message}")


def graph_from_drawing(drawing, *, connected=True):
    atoms = drawing.get("atoms", [])
    if not atoms or len(atoms) > 500:
        raise ValueError("请绘制 1–500 个原子。")
    graph = Chem.RWMol()
    for index, record in enumerate(atoms):
        symbol = record["symbol"]
        if symbol == "*":
            raise ValueError("吸附锚点请使用锚点标记，不能作为 * 哑原子导入。")
        atom = Chem.Atom(symbol)
        atom.SetFormalCharge(int(record.get("charge", 0)))
        atom.SetNumRadicalElectrons(int(record.get("radicals", 0)))
        atom.SetIsotope(int(record.get("isotope", 0)))
        hydrogen = int(record.get("hydrogens", -1))
        if int(record.get("radicals", 0)) > 0 and hydrogen < 0:
            raise DrawingAtomError(index, "有自由基电子，请明确显式氢数（可以为 0）。")
        if hydrogen >= 0:
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(hydrogen)
        atom.SetAtomMapNum(int(record.get("map", index + 1)))
        graph.AddAtom(atom)
    for record in drawing.get("bonds", []):
        i, j = int(record["i"]), int(record["j"])
        if i == j or min(i, j) < 0 or max(i, j) >= len(atoms):
            raise ValueError("键端点无效。")
        order = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
                 3: Chem.BondType.TRIPLE, 1.5: Chem.BondType.AROMATIC}[record["order"]]
        graph.AddBond(i, j, order)
        if order == Chem.BondType.AROMATIC:
            graph.GetAtomWithIdx(i).SetIsAromatic(True)
            graph.GetAtomWithIdx(j).SetIsAromatic(True)
        direction = record.get("stereo")
        if direction in {"wedge", "dash"}:
            graph.GetBondBetweenAtoms(i, j).SetBondDir(
                Chem.BondDir.BEGINWEDGE if direction == "wedge" else Chem.BondDir.BEGINDASH)
    molecule = graph.GetMol()
    conformer = Chem.Conformer(len(atoms))
    conformer.Set3D(False)
    for index, atom in enumerate(atoms):
        conformer.SetAtomPosition(index, (float(atom["x"]) / 65, -float(atom["y"]) / 65, 0.))
    molecule.AddConformer(conformer)
    Chem.SanitizeMol(molecule)
    for index, record in enumerate(atoms):
        if "radicals" in record:
            entered = int(record["radicals"])
            assigned = molecule.GetAtomWithIdx(index).GetNumRadicalElectrons()
            if entered != assigned:
                raise DrawingAtomError(
                    index, f"的自由基电子填写为 {entered}，当前键级、电荷和氢数对应 {assigned}。"
                    "请修正该原子的设置后重新核对。"
                )
    Chem.AssignChiralTypesFromBondDirs(molecule)
    Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)
    for record in drawing.get("bonds", []):
        stereo = record.get("bond_stereo")
        endpoints = record.get("stereo_atoms", [])
        if record["order"] == 2 and stereo in {"STEREOE", "STEREOZ", "STEREOCIS", "STEREOTRANS"} and len(endpoints) == 2:
            bond = molecule.GetBondBetweenAtoms(record["i"], record["j"])
            bond.SetStereoAtoms(*endpoints)
            bond.SetStereo(getattr(Chem.BondStereo, stereo))
    Chem.SetDoubleBondNeighborDirections(molecule)
    if connected and len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError("本次吸附物应是一个连通分子；请连接各片段或分别输入。")
    return molecule


def _graph_from_text(value):
    if value.casefold().startswith("smiles:"):
        return parse_smiles(value[7:].strip())
    formula = normalize_known_formula(value).casefold()
    if formula in AMBIGUOUS_INPUTS:
        raise ValueError(AMBIGUOUS_INPUTS[formula])
    if formula.startswith("name:"):
        formula = normalize_known_formula(value[5:].strip()).casefold()
        if formula in DIATOMIC_SMILES:
            return parse_smiles(DIATOMIC_SMILES[formula])
    return parse_smiles("[C]" if formula == "c" else FORMULA_SMILES.get(formula, value))


def drawing_from_source(value):
    """Import graph identity and stereochemistry, then lay it out in 2D."""
    value = value.strip()
    try:
        path = Path(value).expanduser()
        local = not value.casefold().startswith("smiles:") and path.is_file()
    except (OSError, ValueError):
        local = False
    if local:
        if path.suffix.lower() == ".sdf":
            records = list(Chem.SDMolSupplier(str(path), removeHs=False))
            if len(records) != 1:
                raise ValueError("请选择只包含一个分子的文件。")
            molecule = records[0]
        else:
            molecule = Chem.MolFromMolFile(str(path), removeHs=False)
    else:
        molecule = _graph_from_text(value)
    if molecule is None:
        raise ValueError("无法读取；请输入明确的 SMILES 或选择 MOL/SDF 文件。")
    return drawing_from_molecule(molecule)


def drawing_from_molecule(molecule, *, keep_layout=False):
    # Convert the molecule's stereo assignments into wedge and hash directions.
    anchors, declared = sdf_declarations(molecule)
    if not (keep_layout and molecule.GetNumConformers() and not molecule.GetConformer().Is3D()):
        AllChem.Compute2DCoords(molecule)
    Chem.WedgeMolBonds(molecule, molecule.GetConformer())
    result = {"atoms": [], "bonds": [], "anchors": [index - 1 for index in anchors]}
    if declared is not None:
        multiplicity = _declared_multiplicity(declared, Chem.AddHs(molecule))
        if multiplicity is not None:
            result["spin_multiplicity"] = multiplicity
    conf = molecule.GetConformer()
    for atom in molecule.GetAtoms():
        position = conf.GetAtomPosition(atom.GetIdx())
        result["atoms"].append({"symbol": atom.GetSymbol(), "x": position.x * 65 + 360,
            "y": -position.y * 65 + 240, "charge": atom.GetFormalCharge(),
            "radicals": atom.GetNumRadicalElectrons(),
            "isotope": atom.GetIsotope(),
            "hydrogens": atom.GetNumExplicitHs() if atom.GetNoImplicit() else -1,
            "map": atom.GetAtomMapNum() or atom.GetIdx() + 1})
    for bond in molecule.GetBonds():
        result["bonds"].append({"i": bond.GetBeginAtomIdx(), "j": bond.GetEndAtomIdx(),
            "order": bond.GetBondTypeAsDouble(),
            "bond_stereo": str(bond.GetStereo()), "stereo_atoms": list(bond.GetStereoAtoms()),
            "stereo": {Chem.BondDir.BEGINWEDGE: "wedge", Chem.BondDir.BEGINDASH: "dash"}.get(bond.GetBondDir())})
    return result


def drawing_to_clipboard(drawing, *, smiles=False):
    molecule = graph_from_drawing(drawing, connected=False)
    if smiles:
        for atom in molecule.GetAtoms():
            atom.SetAtomMapNum(0)
        return Chem.MolToSmiles(molecule, isomericSmiles=True)
    block = Chem.MolToMolBlock(molecule)
    fields = []
    if drawing["anchors"]:
        anchors = " ".join(str(index + 1) for index in drawing["anchors"])
        fields.append(f">  <AdsorptionAnchors>\n{anchors}\n\n")
    if "spin_multiplicity" in drawing:
        multiplicity = _declared_multiplicity(drawing["spin_multiplicity"], Chem.AddHs(molecule))
        if multiplicity is not None:
            fields.append(f">  <{SPIN_MULTIPLICITY_PROPERTY}>\n{multiplicity}\n\n")
    if fields:
        return block + "".join(fields) + "$$$$\n"
    return block


def drawing_from_clipboard(text):
    if isinstance(text, str) and text.lstrip().startswith("{"):
        payload = json.loads(text)
        return validate_clipboard_drawing(payload.get("adsorption-drawing") if isinstance(payload, dict) else None)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if "\nM  END" in text:
        if "$$$$" in text:
            records = list(Chem.ForwardSDMolSupplier(BytesIO(text.encode("utf-8")), removeHs=False))
            molecule = records[0] if len(records) == 1 else None
        else:
            molecule = Chem.MolFromMolBlock(text, removeHs=False)
    else:
        molecule = _graph_from_text(text.strip())
    if molecule is None or not molecule.GetNumAtoms():
        raise ValueError("剪贴板中没有可用的单分子 MOL、SDF 或 SMILES。")
    return validate_clipboard_drawing(drawing_from_molecule(molecule, keep_layout=True))


def validate_clipboard_drawing(drawing):
    if not isinstance(drawing, dict) or not all(isinstance(drawing.get(k), list) for k in ("atoms", "bonds", "anchors")):
        raise ValueError("剪贴板中没有可用的分子图。")
    graph_from_drawing(drawing, connected=False)
    if any(type(index) is not int or not 0 <= index < len(drawing["atoms"]) for index in drawing["anchors"]):
        raise ValueError("剪贴板分子图含无效锚点。")
    return drawing


def align_ring(template, drawing, bond_index):
    """Fit a ring on a compatible bond. Keep the existing atoms and bond."""
    bond = drawing["bonds"][bond_index]
    atoms = drawing["atoms"]
    first, second = atoms[bond["i"]], atoms[bond["j"]]
    dx, dy = second["x"] - first["x"], second["y"] - first["y"]
    template_atoms = template["atoms"]
    if bond.get("stereo") or math.hypot(dx, dy) < 1e-6:
        return None
    targets = first["symbol"], second["symbol"]
    candidates = []
    for edge in template["bonds"]:
        i, j = edge["i"], edge["j"]
        if edge["order"] != bond["order"]:
            continue
        symbols = template_atoms[i]["symbol"], template_atoms[j]["symbol"]
        if symbols == targets[::-1]:
            i, j = j, i
        elif symbols != targets:
            continue
        a, b = template_atoms[i], template_atoms[j]
        sx, sy = b["x"] - a["x"], b["y"] - a["y"]
        length_sq = sx * sx + sy * sy
        if length_sq < 1e-6:
            continue
        for sign in (1, -1):
            points = []
            for atom in template_atoms:
                x, y = atom["x"] - a["x"], atom["y"] - a["y"]
                along = (x * sx + y * sy) / length_sq
                across = sign * (y * sx - x * sy) / length_sq
                points.append((first["x"] + along * dx - across * dy,
                               first["y"] + along * dy + across * dx))
            clearance = min((math.hypot(x - atom["x"], y - atom["y"])
                             for index, (x, y) in enumerate(points) if index not in (i, j)
                             for atom in atoms if atom is not first and atom is not second), default=float("inf"))
            candidates.append((clearance, points, {i: bond["i"], j: bond["j"]}))
    if not candidates:
        return None
    clearance, points, shared = max(candidates, key=lambda item: item[0])
    if clearance < 0.32 * math.hypot(dx, dy):
        return None
    return points, shared


def merge_drawings(drawing, fragment, *, shared=None):
    """Append a fragment while remapping its graph indices and preserving existing identities."""
    shared = shared or {}
    merged = deepcopy(drawing)
    atoms = merged["atoms"]
    index_map = dict(shared)
    next_map = max((int(atom.get("map", index + 1)) for index, atom in enumerate(atoms)), default=0) + 1
    for index, atom in enumerate(fragment["atoms"]):
        if index in index_map:
            continue
        index_map[index] = len(atoms)
        atoms.append({**atom, "map": next_map})
        next_map += 1
    for bond in fragment["bonds"]:
        i, j = bond["i"], bond["j"]
        if i in shared and j in shared:
            continue
        merged["bonds"].append({**bond, "i": index_map[i], "j": index_map[j],
                                "stereo_atoms": [index_map[a] for a in bond.get("stereo_atoms", [])]})
    merged["anchors"] = list(dict.fromkeys([*merged["anchors"], *(index_map[i] for i in fragment["anchors"])]))
    return merged


def place_drawing(drawing, x, y):
    atoms = drawing["atoms"]
    if atoms:
        dx = x - (min(a["x"] for a in atoms) + max(a["x"] for a in atoms)) / 2
        dy = y - (min(a["y"] for a in atoms) + max(a["y"] for a in atoms)) / 2
        for atom in atoms:
            atom.update(x=atom["x"] + dx, y=atom["y"] + dy)


def layout_drawing(drawing):
    molecule = graph_from_drawing(drawing, connected=False)
    for bond in molecule.GetBonds():
        bond.SetBondDir(Chem.BondDir.NONE)
    AllChem.Compute2DCoords(molecule)
    Chem.WedgeMolBonds(molecule, molecule.GetConformer())
    conformer = molecule.GetConformer()
    for index, atom in enumerate(drawing["atoms"]):
        point = conformer.GetAtomPosition(index)
        atom.update(x=point.x * 65, y=-point.y * 65)
    for record in drawing["bonds"]:
        bond = molecule.GetBondBetweenAtoms(record["i"], record["j"])
        record["stereo"] = {Chem.BondDir.BEGINWEDGE: "wedge", Chem.BondDir.BEGINDASH: "dash"}.get(bond.GetBondDir())
    return drawing


def _declared_multiplicity(value, graph):
    if value is None or not str(value).strip():
        return None
    error_message = "自旋多重度需要正整数。留空时沿用分子来源信息。"
    try:
        multiplicity = int(str(value))
    except ValueError as error:
        raise ValueError(error_message) from error
    if multiplicity < 1:
        raise ValueError(error_message)
    from pymatgen.core import Molecule

    carrier = Molecule([atom.GetSymbol() for atom in graph.GetAtoms()],
                       graph.GetConformer().GetPositions(), charge=Chem.GetFormalCharge(graph))
    with_identity(carrier, {}, charge=carrier.charge, multiplicity=multiplicity)
    return multiplicity


def inspect_drawing(drawing):
    molecule = graph_from_drawing(drawing)
    hydrated = Chem.AddHs(molecule)
    stereo = Chem.FindPotentialStereo(molecule)
    specified = sum(item.specified == Chem.StereoSpecified.Specified for item in stereo)
    return {"formula": rdMolDescriptors.CalcMolFormula(molecule),
            "charge": Chem.GetFormalCharge(molecule),
            "spin_multiplicity": _declared_multiplicity(drawing.get("spin_multiplicity"), hydrated),
            "radicals": sum(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()),
            "hydrogens": sum(atom.GetAtomicNum() == 1 for atom in hydrated.GetAtoms()),
            "smiles": Chem.MolToSmiles(molecule, isomericSmiles=True),
            "stereochemistry": f"立体位点已指定 {specified}/{len(stereo)}",
            "valences": [int(atom.GetTotalValence()) for atom in molecule.GetAtoms()],
            "anchors": [index + 1 for index in drawing.get("anchors", [])],
            "molblock": Chem.MolToMolBlock(molecule)}


def save_drawing(drawing, directory, *, seed=61453):
    """Materialize one 3D MOL plus the editable 2D graph, outside the repo."""
    info = inspect_drawing(drawing)
    graph = Chem.AddHs(graph_from_drawing(drawing))
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = int(seed)
    parameters.numThreads = 1
    parameters.enforceChirality = True
    if AllChem.EmbedMolecule(graph, parameters) < 0:
        raise ValueError("此分子未能生成三维坐标；绘图已保留，请检查键级和立体化学。")
    block = Chem.MolToMolBlock(graph)
    identity = sha256((block + json.dumps(drawing, sort_keys=True)).encode()).hexdigest()[:24]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"drawing-{identity}.mol"
    path.write_text(block, encoding="utf-8")
    from .task_store import atomic_json
    atomic_json(path.with_suffix(".drawing.json"), {"schema_version": "molecular-drawing-1",
        "drawing": deepcopy(drawing), "identity": info, "seed": seed,
        "spin_multiplicity": info["spin_multiplicity"], "anchor_mapping": "drawing_order_before_added_hydrogens"})
    return {**info, "path": str(path)}
