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
            # RDKit's aromatic [nH] may have an explicit hydrogen with NoImplicit off.
            "hydrogens": atom.GetNumExplicitHs() if atom.GetNoImplicit() or atom.GetNumExplicitHs() else -1,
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


def sketch_summary(drawing):
    """Compute display data on the worker, keeping atom indices and the editable graph intact."""
    graph = graph_from_drawing(drawing, connected=False)
    display = Chem.Mol(graph)
    Chem.Kekulize(display, clearAromaticFlags=True)
    return {"formula": rdMolDescriptors.CalcMolFormula(graph),
            "charge": Chem.GetFormalCharge(graph), "fragments": len(Chem.GetMolFrags(graph)),
            "display_orders": [int(display.GetBondBetweenAtoms(b["i"], b["j"]).GetBondTypeAsDouble())
                               for b in drawing["bonds"]],
            "ring_atoms": [list(indices) for indices in graph.GetRingInfo().AtomRings()]}


def _xy(atom):
    return atom["x"], atom["y"]


def _side(a, b, point):
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


def _near_segment(point, a, b, tolerance):
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / max(1e-12, dx * dx + dy * dy)
    t = min(1., max(0., t))
    return math.hypot(point[0] - a[0] - t * dx, point[1] - a[1] - t * dy) < tolerance


def _inside_cycle(point, vertices, bonds):
    """A closed path around the point crosses its rightward ray an odd number of times.

    Check parity around cycles, not across all bonds. Branches and internal
    shared edges of fused rings would otherwise change the result.
    """
    if len(bonds) < 3:
        return False
    links = [[] for _ in vertices]
    for edge in bonds:
        i, j = edge["i"], edge["j"]
        a, b = vertices[i], vertices[j]
        crossing = ((a[1] > point[1]) != (b[1] > point[1])
                    and _side(a, b, point) * (b[1] - a[1]) > 0)
        links[i].append((j, crossing))
        links[j].append((i, crossing))
    parity = {}
    for start in range(len(vertices)):
        if start in parity:
            continue
        parity[start] = False
        stack = [start]
        while stack:
            i = stack.pop()
            for j, crossing in links[i]:
                value = parity[i] ^ crossing
                if j not in parity:
                    parity[j] = value
                    stack.append(j)
                elif parity[j] != value:
                    return True
    return False


def check_ring_space(template, drawing, points, shared=None):
    """Reject overlapping atoms, buried labels and crossing strokes without chemistry work."""
    shared = shared or {}
    edges = [(points[b["i"]], points[b["j"]]) for b in template["bonds"]]
    tolerance = .32 * min(math.dist(a, b) for a, b in edges)
    if tolerance < 1e-6:
        raise ValueError("环边太短，无法放置。")
    new = [p for i, p in enumerate(points) if i not in shared]
    old = [_xy(a) for a in drawing["atoms"]]
    xmin, xmax = min(x for x, _ in points) - tolerance, max(x for x, _ in points) + tolerance
    ymin, ymax = min(y for _, y in points) - tolerance, max(y for _, y in points) + tolerance
    for index, p in enumerate(old):
        if index in shared.values() or not (xmin <= p[0] <= xmax and ymin <= p[1] <= ymax):
            continue
        if any(_near_segment(p, a, b, tolerance) for a, b in edges):
            raise ValueError("环与已有原子重叠，请换一条外侧边或移到空白处。")
        if _inside_cycle(p, points, template["bonds"]):
            raise ValueError("环内已有原子，请换一条外侧边或移到空白处。")
    for edge in drawing["bonds"]:
        a, b = old[edge["i"]], old[edge["j"]]
        if (max(a[0], b[0]) < xmin or min(a[0], b[0]) > xmax or
                max(a[1], b[1]) < ymin or min(a[1], b[1]) > ymax):
            continue
        if any(_near_segment(p, a, b, tolerance) for p in new):
            raise ValueError("环与已有键重叠，请换一条外侧边或移到空白处。")
        if any(_side(a, b, c) * _side(a, b, d) < 0 and _side(c, d, a) * _side(c, d, b) < 0
               for c, d in edges):
            raise ValueError("环与已有键交叉，请换一条外侧边或移到空白处。")
    if new and _inside_cycle(new[0], old, drawing["bonds"]):
        raise ValueError("新环落在已有环内，请沿外侧边并环或移到空白处。")


def _aromatic_template(template):
    bonds = template["bonds"]
    if all(b["order"] == 1.5 for b in bonds):
        return True
    # Also accept the alternating form of the six-membered and fused templates.
    doubles = [b[k] for b in bonds if b["order"] == 2 for k in ("i", "j")]
    return (len(template["atoms"]) in (6, 10) and len(bonds) in (6, 11)
            and sorted(doubles) == list(range(len(template["atoms"]))))


def _fusion_edge(drawing, bond, aromatic):
    """Protect the shared atoms and locate sides already occupied by a ring."""
    i, j = bond["i"], bond["j"]
    atoms = drawing["atoms"]
    a, b = _xy(atoms[i]), _xy(atoms[j])
    if math.dist(a, b) < 1e-6:
        raise ValueError("键的两个端点重合，请先分开原子。")
    if bond.get("stereo") or bond.get("bond_stereo") not in (None, "STEREONONE"):
        raise ValueError("请避开指定了立体方向的键。")
    if any(atoms[k]["symbol"] != "C" for k in (i, j)):
        raise ValueError("请选择两个碳原子之间的边，并环不会替换杂原子。")
    neighbors = [{} for _ in atoms]
    for edge in drawing["bonds"]:
        u, v = edge["i"], edge["j"]
        neighbors[u][v] = neighbors[v][u] = edge["order"]
    # A cycle must leave and return on the same side of this edge. A second
    # path through a neighboring ring alone does not make this edge shared.
    occupied = set()
    for start in neighbors[i].keys() - {j}:
        side = _side(a, b, _xy(atoms[start])) > 0
        seen, stack = {i, j, start}, [start]
        while stack:
            vertex = stack.pop()
            if j in neighbors[vertex] and (_side(a, b, _xy(atoms[vertex])) > 0) == side:
                occupied.add(side)
                break
            for other in neighbors[vertex].keys() - seen:
                seen.add(other)
                stack.append(other)
    if len(occupied) == 2:
        raise ValueError("这条键已被两个环共用，请选择外侧边。")
    for k in (i, j):
        atom = atoms[k]
        if atom.get("charge") or atom.get("radicals"):
            raise ValueError("请避开带电或有自由基的共享原子。")
        valence = sum(neighbors[k].values()) + max(0, atom.get("hydrogens", -1))
        if valence > 3 or (aromatic and len(neighbors[k]) > 2):
            raise ValueError(f"原子 #{k + 1} 已无可用价键，请选择没有取代基的外侧边。")
        if aromatic and not (bond["order"] in (1.5, 2) or
                             (bond["order"] == 1 and occupied and 2 in neighbors[k].values())):
            raise ValueError("请沿芳香键、双键或交替单双键环的外侧边并环。")
    return occupied


def align_ring(template, drawing, bond_index, *, pointer=None, explain=False):
    """Preview using only the sketch topology and coordinates, never an RDKit conversion."""
    try:
        return _align_ring(template, drawing, bond_index, pointer)
    except ValueError:
        if explain:
            raise
        return None


def _align_ring(template, drawing, bond_index, pointer):
    bond = drawing["bonds"][bond_index]
    aromatic = _aromatic_template(template)
    occupied = _fusion_edge(drawing, bond, aromatic)
    atoms, template_atoms = drawing["atoms"], template["atoms"]
    first, second = atoms[bond["i"]], atoms[bond["j"]]
    dx, dy = second["x"] - first["x"], second["y"] - first["y"]
    preferred = _side(_xy(first), _xy(second), pointer) if pointer is not None else 0
    candidates = []
    degree = [0] * len(template_atoms)
    for edge in template["bonds"]:
        degree[edge["i"]] += 1
        degree[edge["j"]] += 1
    for edge in template["bonds"]:
        i, j = edge["i"], edge["j"]
        if not aromatic and edge["order"] != bond["order"]:
            continue
        if any(degree[k] != 2 or template_atoms[k]["symbol"] != "C" for k in (i, j)):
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
            points[i], points[j] = _xy(first), _xy(second)
            side = sum(_side(points[i], points[j], p) for p in points)
            if (side > 0) in occupied:
                continue
            clearance = min((math.hypot(x - atom["x"], y - atom["y"])
                             for index, (x, y) in enumerate(points) if index not in (i, j)
                             for atom in atoms if atom is not first and atom is not second), default=float("inf"))
            candidates.append((side * preferred > 0, round(clearance, 6), points, {i: bond["i"], j: bond["j"]}))
    reason = "模板与此边的元素或键级不相容，请换一条外侧边。"
    for _, _, points, shared in sorted(candidates, key=lambda item: item[:2], reverse=True):
        try:
            check_ring_space(template, drawing, points, shared)
            return points, shared
        except ValueError as exc:
            reason = str(exc)
    raise ValueError(reason)


def _fusion_orders(drawing, fragment, shared):
    """Assign only the new bonds. The original shared edge keeps its drawn order."""
    if len(shared) != 2 or len(set(shared.values())) != 2:
        raise ValueError("并环需要一条完整的共享边。")
    target = next((b for b in drawing["bonds"] if {b["i"], b["j"]} == set(shared.values())), None)
    origin = next((b for b in fragment["bonds"] if {b["i"], b["j"]} == set(shared)), None)
    if target is None or origin is None:
        raise ValueError("找不到所选共享边。")
    aromatic = _aromatic_template(fragment)
    _fusion_edge(drawing, target, aromatic)
    if any(fragment["atoms"][i]["symbol"] != "C" for i in shared):
        raise ValueError("不能将杂原子替换成共享碳原子。")
    if any(math.dist(_xy(fragment["atoms"][i]), _xy(drawing["atoms"][j])) > 1e-6 for i, j in shared.items()):
        raise ValueError("共享边位置已变化，请重新选择并环位置。")
    if not aromatic and origin["order"] != target["order"]:
        raise ValueError("两个环的共享边键级不相容。")
    check_ring_space(fragment, drawing, [_xy(a) for a in fragment["atoms"]], shared)
    if not aromatic:
        return [b["order"] for b in fragment["bonds"]]
    if target["order"] == 1.5:
        return [1.5] * len(fragment["bonds"])
    # Both shared carbons already participate in a double bond, including
    # when the selected edge itself is single in a Kekulé drawing. Match the
    # remaining pi sites only. The built-in templates have at most ten atoms.
    remaining = {i for i, atom in enumerate(fragment["atoms"]) if i not in shared
                 and (atom["symbol"] == "C" or (atom["symbol"] == "N" and atom.get("hydrogens", -1) <= 0))}
    orders = [1] * len(fragment["bonds"])
    while remaining:
        pairs = [(index, b["i"], b["j"]) for index, b in enumerate(fragment["bonds"])
                 if b["i"] in remaining and b["j"] in remaining]
        endpoints = [k for _, i, j in pairs for k in (i, j)]
        if set(endpoints) != remaining:
            raise ValueError("此边无法保留原有键级并完成并环，请选另一条边。")
        index, i, j = min(pairs, key=lambda p: min(endpoints.count(p[1]), endpoints.count(p[2])))
        orders[index] = 2
        remaining.difference_update((i, j))
    return orders


def merge_drawings(drawing, fragment, *, shared=None):
    """Append a fragment while remapping its graph indices and preserving existing identities."""
    shared = shared or {}
    orders = _fusion_orders(drawing, fragment, shared) if shared else [b["order"] for b in fragment["bonds"]]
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
    for bond, order in zip(fragment["bonds"], orders, strict=True):
        i, j = bond["i"], bond["j"]
        if i in shared and j in shared:
            continue
        merged["bonds"].append({**bond, "i": index_map[i], "j": index_map[j], "order": order,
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
