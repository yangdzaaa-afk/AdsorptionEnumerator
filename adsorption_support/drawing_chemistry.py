"""Validated graph exchange for the embedded molecular editor; no GUI imports.

Called by a background worker. Drawing atoms keep their order, atom maps,
formal charges, explicit-H choices and radicals through 2D -> 3D conversion.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

from .identity import (AMBIGUOUS_INPUTS, DIATOMIC_SMILES, FORMULA_SMILES,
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


def drawing_from_resolved(molecule, source):
    """Use the resolver's explicit graph and atom order for the paired 2D view."""
    from .conformers import _from_molblock
    block = molecule.properties.get("source_molblock")
    if block:
        graph = _from_molblock(molecule, block)
    elif source.get("smiles"):
        graph = Chem.MolFromSmiles(source["smiles"])
        if graph is None:
            raise ValueError("分子来源没有可读取的确定分子图。")
        graph = Chem.AddHs(graph)
        graph = _from_molblock(molecule, Chem.MolToMolBlock(graph))
    else:
        raise ValueError("坐标文件未提供确定的键；请导入带键的 MOL/SDF 后编辑二维。")
    drawing = drawing_from_molecule(graph)
    identity = source.get("identity") or {}
    spin = identity.get("spin_multiplicity")
    if spin is not None:
        drawing["spin_multiplicity"] = spin
    return drawing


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
            # RDKit's aromatic [nH] may have an explicit hydrogen with NoImplicit off.
            "hydrogens": atom.GetNumExplicitHs() if atom.GetNoImplicit() or atom.GetNumExplicitHs() else -1,
            "map": atom.GetAtomMapNum() or atom.GetIdx() + 1})
    for bond in molecule.GetBonds():
        result["bonds"].append({"i": bond.GetBeginAtomIdx(), "j": bond.GetEndAtomIdx(),
            "order": bond.GetBondTypeAsDouble(),
            "bond_stereo": str(bond.GetStereo()), "stereo_atoms": list(bond.GetStereoAtoms()),
            "stereo": {Chem.BondDir.BEGINWEDGE: "wedge", Chem.BondDir.BEGINDASH: "dash"}.get(bond.GetBondDir())})
    return result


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
