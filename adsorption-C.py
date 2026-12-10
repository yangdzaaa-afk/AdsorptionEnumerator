"""通用分子吸附构型生成器。

无参数启动图形界面；带参数时运行命令行模式。输入可以是 SMILES、CAS
号、常见名称或本地 .xyz/.mol/.sdf/.pdb/.cif 分子文件。SMILES 和本地
文件完全离线；未知 CAS/名称可通过无需 token 的 PubChem 查询解析，并
缓存 canonical SMILES。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from pymatgen.analysis.adsorption import AdsorbateSiteFinder
from pymatgen.core import Molecule, Structure
from pymatgen.io.vasp.inputs import Poscar

from adsorption_support.conformers import build_conformers
from adsorption_support.geometry import (
    GeometryFilter, SamplingOptions, SurfaceDeduplicator, orient_coordinates,
    select_anchors, surface_frame, unwrap_slab,
)
from adsorption_support.reporting import write_reports
from adsorption_support.identity import identity_text, with_identity
from adsorption_support.surface_input import inspect_surface, preflight_text, read_surface_structure


SITE_TYPES = ("ontop", "bridge", "hollow")
DEFAULT_HEIGHT = 2.0
DEFAULT_REPEAT = (1, 1, 1)
DEFAULT_SEED = 0xF00D

ALIASES = {
    "co2": "O=C=O", "二氧化碳": "O=C=O", "carbon dioxide": "O=C=O",
    "124-38-9": "O=C=O", "co": "[C-]#[O+]", "一氧化碳": "[C-]#[O+]",
    "carbon monoxide": "[C-]#[O+]", "630-08-0": "[C-]#[O+]",
    "水": "O", "water": "O", "h2o": "O", "7732-18-5": "O",
    "氨": "N", "氨气": "N", "ammonia": "N", "nh3": "N", "7664-41-7": "N",
    "甲烷": "C", "methane": "C", "ch4": "C", "74-82-8": "C",
    "氧气": "O=O", "oxygen": "O=O", "o2": "O=O", "7782-44-7": "O=O",
    "氮气": "N#N", "nitrogen": "N#N", "n2": "N#N", "7727-37-9": "N#N",
    "氢气": "[H][H]", "hydrogen": "[H][H]", "h2": "[H][H]", "1333-74-0": "[H][H]",
    "c": "[C]", "碳原子": "[C]", "carbon atom": "[C]",
    "o": "[O]", "氧原子": "[O]", "oxygen atom": "[O]",
    "oh": "[OH]", "羟基": "[OH]", "hydroxyl": "[OH]",
    "ch3": "[CH3]", "甲基": "[CH3]", "methyl": "[CH3]",
    "cho": "[CH]=O", "甲酰基": "[CH]=O", "formyl": "[CH]=O",
    "cooh": "[C](=O)O", "羧基": "[C](=O)O", "carboxyl": "[C](=O)O",
}


class InputError(ValueError):
    pass


def key(value: str) -> str:
    return " ".join(value.strip().casefold().split())


def read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def rdkit_modules():
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem
    except ImportError as exc:
        raise InputError("SMILES 解析需要 RDKit；也可以改用本地 .xyz/.mol 文件。") from exc
    RDLogger.DisableLog("rdApp.error")
    return Chem, AllChem


def molecule_from_smiles(smiles: str, seed: int = DEFAULT_SEED, optimize: bool = True) -> Molecule:
    Chem, AllChem = rdkit_modules()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise InputError(f"不是有效的 SMILES：{smiles}")
    mol = Chem.AddHs(mol)
    if mol.GetNumAtoms() == 1:
        coords = np.zeros((1, 3))
    else:
        status = AllChem.EmbedMolecule(mol, randomSeed=int(seed))
        if status != 0:
            status = AllChem.EmbedMolecule(mol, randomSeed=int(seed), useRandomCoords=True)
        if status != 0:
            raise InputError(f"SMILES 已识别，但无法生成 3D 坐标：{smiles}")
        if optimize:
            try:
                if AllChem.MMFFHasAllMoleculeParams(mol):
                    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
                else:
                    AllChem.UFFOptimizeMolecule(mol, maxIters=500)
            except Exception as exc:
                print(f"提示：RDKit 力场优化未完成，将使用嵌入坐标（{exc}）")
        conf = mol.GetConformer()
        coords = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                            conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())])
    species = [atom.GetSymbol() for atom in mol.GetAtoms()]
    charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
    return Molecule(species, coords, charge=charge)


def molecule_from_xyz(path: Path) -> Molecule:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise InputError(f"XYZ 文件为空：{path}")
    try:
        count = int(lines[0].strip())
    except ValueError as exc:
        raise InputError(f"XYZ 第一行不是原子数：{path}") from exc
    atoms = lines[2:2 + count]
    if len(atoms) != count:
        raise InputError(f"XYZ 原子行数不足：{path}")
    species, coords = [], []
    for line in atoms:
        fields = line.split()
        if len(fields) < 4:
            raise InputError(f"XYZ 原子行格式错误：{line}")
        species.append(fields[0])
        coords.append([float(fields[1]), float(fields[2]), float(fields[3])])
    return Molecule(species, coords)


def molecule_from_file(path: Path, *, component=None) -> Molecule:
    if not path.exists():
        raise InputError(f"找不到分子文件：{path}")
    if component is not None and path.suffix.casefold() != ".cif":
        raise InputError("component 选择当前用于分子 CIF。")
    if path.suffix.casefold() == ".xyz":
        return molecule_from_xyz(path)
    suffix = path.suffix.casefold()
    if suffix in {".mol", ".sdf", ".pdb"}:
        Chem, AllChem = rdkit_modules()
        if suffix == ".sdf":
            records = list(Chem.SDMolSupplier(str(path), removeHs=False))
            if len(records) != 1:
                raise InputError("一个吸附物文件请只包含一个分子；多个构象由程序采样。")
            graph = records[0]
        elif suffix == ".pdb":
            graph = Chem.MolFromPDBFile(str(path), removeHs=False)
        else:
            graph = Chem.MolFromMolFile(str(path), removeHs=False)
        if graph is None:
            raise InputError(f"RDKit 无法读取分子文件：{path}")
        graph = Chem.AddHs(graph, addCoords=True)
        if not graph.GetNumConformers() or not graph.GetConformer().Is3D():
            if AllChem.EmbedMolecule(graph, randomSeed=DEFAULT_SEED) != 0:
                raise InputError(f"无法为分子文件生成 3D 坐标：{path}")
        return Molecule(
            [atom.GetSymbol() for atom in graph.GetAtoms()], graph.GetConformer().GetPositions(),
            charge=Chem.GetFormalCharge(graph),
            properties={"source_molblock": Chem.MolToMolBlock(graph)},
        )
    if suffix == ".cif":
        from adsorption_support.molecule_io import read_molecular_cif
        return read_molecular_cif(path, component=component)
    try:
        loaded = Molecule.from_file(path)
    except Exception as exc:
        raise InputError(f"无法读取分子文件：{path}") from exc
    if isinstance(loaded, Molecule):
        return loaded
    return Molecule([site.specie for site in loaded], loaded.cart_coords)


def pubchem(query: str) -> dict[str, Any]:
    try:
        import pubchempy as pcp
        compounds = pcp.get_compounds(query, "name")
    except ImportError as exc:
        raise InputError("CAS/名称解析需要 pubchempy；SMILES 和本地文件可离线使用。") from exc
    except Exception as exc:
        raise InputError(f"PubChem 查询失败：{query}") from exc
    if not compounds:
        raise InputError(f"PubChem 没有找到：{query}")
    compound = compounds[0]
    smiles = (getattr(compound, "smiles", None)
              or getattr(compound, "isomeric_smiles", None)
              or getattr(compound, "canonical_smiles", None))
    if not smiles:
        raise InputError(f"PubChem 结果没有 SMILES：{query}")
    return {
        "smiles": smiles, "cid": getattr(compound, "cid", None),
        "iupac_name": getattr(compound, "iupac_name", None),
        "molecular_formula": getattr(compound, "molecular_formula", None),
        "source": "PubChem PUG REST via pubchempy",
    }


def resolve(value: str, cache_path: Path, offline: bool = False,
            seed: int = DEFAULT_SEED, optimize: bool = True) -> tuple[Molecule, dict[str, Any]]:
    raw = value.strip()
    if not raw:
        raise InputError("吸附物输入不能为空。")
    match = re.match(r"^(smiles|cas|name|inchi)\s*:\s*(.+)$", raw, re.I)
    kind, lookup = (match.group(1).casefold(), match.group(2).strip()) if match else ("", raw)
    if raw.startswith("InChI="):
        kind, lookup = "inchi", raw
    component_match = re.fullmatch(r"(.+)::component=(\d+)", lookup)
    component = int(component_match.group(2)) if component_match and not kind else None
    file_lookup = component_match.group(1) if component is not None else lookup
    path = Path(os.path.expanduser(file_lookup))
    try:
        is_file = path.is_file() if not kind else False
    except OSError:
        is_file = False
    if is_file:
        return with_identity(molecule_from_file(path, component=component),
                             {"input": raw, "resolved_as": "local_file",
                              "source": str(path.resolve()), "smiles": None})
    if component is not None:
        raise InputError(f"找不到待选择组分的 CIF：{path}")
    cache = read_json(cache_path)
    # SMILES is case-sensitive and explicit kinds must not poison each other.
    cache_key = f"v2:{kind or 'auto'}:{lookup if kind in ('', 'smiles') else key(lookup)}"
    cached = cache.get(cache_key)
    if isinstance(cached, dict) and cached.get("smiles"):
        return with_identity(molecule_from_smiles(cached["smiles"], seed, optimize), {
            "input": raw, "resolved_as": "cache", **cached
        })
    k, smiles = key(lookup), None
    meta: dict[str, Any] = {"input": raw}
    if kind == "inchi":
        Chem, _ = rdkit_modules()
        graph = Chem.MolFromInchi(lookup)
        if graph is None:
            raise InputError("不是有效的 InChI。")
        smiles = Chem.MolToSmiles(graph, isomericSmiles=True)
        meta["resolved_as"], meta["source"] = "inchi", "RDKit"
    elif kind == "smiles":
        smiles, meta["resolved_as"], meta["source"] = lookup, "smiles", "RDKit"
    elif kind in {"cas", "name"}:
        smiles = ALIASES.get(k)
        if smiles:
            meta["resolved_as"], meta["source"] = "builtin_alias", "local alias"
        elif offline:
            raise InputError(f"离线模式没有“{lookup}”的本地记录，请输入 SMILES 或本地文件。")
        else:
            meta = {"input": raw, "resolved_as": "pubchem", **pubchem(lookup)}
            smiles = meta["smiles"]
    else:
        # A valid SMILES wins over an ambiguous formula/name. The one-letter
        # C input remains the legacy single carbon atom; use smiles:C for CH4.
        Chem, _ = rdkit_modules()
        parsed = None if k == "c" else Chem.MolFromSmiles(lookup)
        if parsed is not None:
            smiles, meta["resolved_as"], meta["source"] = lookup, "smiles", "RDKit"
        else:
            smiles = ALIASES.get(k)
            if smiles:
                meta["resolved_as"], meta["source"] = "builtin_alias", "local alias"
            elif offline:
                raise InputError(f"离线模式无法识别“{lookup}”，请输入 SMILES 或内置名称。")
            else:
                meta = {"input": raw, "resolved_as": "pubchem", **pubchem(lookup)}
                smiles = meta["smiles"]
    molecule = molecule_from_smiles(smiles, seed, optimize)
    cache[cache_key] = {"smiles": smiles, "source": meta.get("source", "RDKit"),
                "cid": meta.get("cid"), "iupac_name": meta.get("iupac_name"),
                "molecular_formula": meta.get("molecular_formula")}
    write_json(cache_path, cache)
    return with_identity(molecule, {**meta, "smiles": smiles})


def formula(molecule: Molecule) -> str:
    counts = molecule.composition.get_el_amt_dict()
    order = ([x for x in ("C", "H") if x in counts]
             + sorted(x for x in counts if x not in ("C", "H"))) if "C" in counts else sorted(counts)
    return "".join(x + (str(int(counts[x])) if counts[x] != 1 else "") for x in order)


def enumerate_sites(asf: AdsorbateSiteFinder, site_types: Iterable[str],
                    find_args: dict[str, Any]) -> list[dict[str, Any]]:
    found = asf.find_adsorption_sites(**find_args)
    records = []
    for site_type in site_types:
        for index, coord in enumerate(found.get(site_type, []), 1):
            records.append({"site_type": site_type, "site_index": index,
                            "coordinate": np.asarray(coord, dtype=float)})
    return records


def analyze(structure: Structure, adsorbate_count: int, filename: str,
            site_type: str, site_index: int, anchor_index: int | None = None) -> dict[str, Any]:
    base_count = len(structure) - adsorbate_count
    if base_count <= 0:
        raise ValueError("吸附结构中没有基底原子。")
    ads_indices = range(base_count, len(structure))
    normal, _ = surface_frame(structure)
    anchor = (base_count + anchor_index if anchor_index is not None
              else min(ads_indices, key=lambda i: np.dot(structure[i].coords, normal)))
    atoms = [{"index": i, "element": structure[i].specie.symbol,
              "distance": structure.get_distance(anchor, i), "z": np.dot(structure[i].coords, normal)}
             for i in range(base_count)]
    atoms.sort(key=lambda atom: atom["distance"])
    nearest, second = atoms[:3], atoms[3:6]
    zmean = np.mean([atom["z"] for atom in nearest]) if nearest else 0
    next_layer = sorted((a for a in atoms if a["z"] < zmean - 1.0),
                        key=lambda a: a["distance"])[:3]
    cos_z = "None"
    if next_layer:
        sub = next_layer[0]["index"]
        _, image = structure[anchor].distance_and_image(structure[sub])
        vector = structure[sub].coords + structure.lattice.get_cartesian_coords(image) - structure[anchor].coords
        if np.linalg.norm(vector) > 0:
            cos_z = float(abs(np.dot(vector, normal)) / np.linalg.norm(vector))
    def elements(items):
        return "-".join(item["element"] for item in items)

    def distances(items):
        return "-".join(f'{item["distance"]:.3f}' for item in items)
    return {"original_filename": filename, "site_type": site_type, "site_index": site_index,
            "anchor_element": structure[anchor].specie.symbol,
            "nearest_3": elements(nearest), "nearest_3_dist": distances(nearest),
            "second_3": elements(second), "second_3_dist": distances(second),
            "next_layer": elements(next_layer), "next_layer_dist": distances(next_layer),
            "subsurface_cos_normal": cos_z}


def plot_sites(slab: Structure, records: list[dict[str, Any]], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 10))
    _, frame = surface_frame(slab)
    for element in dict.fromkeys(str(s.specie) for s in slab):
        points = np.array([s.coords @ frame for s in slab if str(s.specie) == element])
        ax.scatter(points[:, 0], points[:, 1], s=120, alpha=.45, label=element)
    cell = np.array([np.zeros(3), slab.lattice.matrix[0],
                     slab.lattice.matrix[0] + slab.lattice.matrix[1],
                     slab.lattice.matrix[1], np.zeros(3)]) @ frame
    ax.plot(cell[:, 0], cell[:, 1], "k-", linewidth=1)
    colors = {"ontop": "tab:red", "bridge": "tab:blue", "hollow": "tab:green"}
    for record in records:
        coord = record["coordinate"] @ frame
        ax.scatter(coord[0], coord[1], s=48, color=colors.get(record["site_type"], "tab:purple"))
        ax.annotate(f'{record["site_type"]}{record["site_index"]}', (coord[0], coord[1]),
                    xytext=(3, 3), textcoords="offset points", fontsize=7)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xlabel("Surface x (Angstrom)")
    ax.set_ylabel("Surface y (Angstrom)")
    ax.legend()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _generate_legacy(poscar: Path, adsorbate: str, output: Path, height: float = DEFAULT_HEIGHT,
             site_types: Iterable[str] = SITE_TYPES, repeat: Iterable[int] = DEFAULT_REPEAT,
             offline: bool = False, seed: int = DEFAULT_SEED, optimize: bool = True,
             make_plot: bool = True, log: Callable[[str], None] | None = None, *,
             options=None, cancel_event=None, progress=None) -> dict[str, Any]:
    say = log or print
    sampling = SamplingOptions.from_dict(options, height=height)
    if sampling.surface_side != "top":
        raise ValueError("旧高度网格仅支持 top；双面或下表面请使用 periodic_contact_v3。")
    selected = tuple(dict.fromkeys(site_types))
    if not selected or any(value not in SITE_TYPES for value in selected):
        raise ValueError("至少选择一种 ontop/bridge/hollow 位点。")
    if len(tuple(repeat)) != 3 or any(int(x) != float(x) or int(x) < 1 for x in repeat):
        raise ValueError("Repeat 需要三个正整数。")
    repeat = tuple(int(x) for x in repeat)
    if repeat[2] != 1:
        raise ValueError("表面模型只沿 a、b 扩胞，请将 Repeat 的第三个数设为 1。")
    poscar, output = Path(poscar).resolve(), Path(output).resolve()
    original = read_surface_structure(poscar)
    surface_preflight = inspect_surface(original, mode=sampling.geometry_mode)
    say(preflight_text(surface_preflight))
    slab = unwrap_slab(original)
    slab.make_supercell(repeat)
    normal, frame = surface_frame(slab)
    output.mkdir(parents=True, exist_ok=True)
    # Resolve only; the multi-conformer engine owns all optional optimization.
    molecule, meta = resolve(adsorbate, output / "molecule_cache.json", offline, seed, False)
    molecule, meta = with_identity(molecule, meta, charge=sampling.molecular_charge,
                                   multiplicity=sampling.molecular_multiplicity)
    say(identity_text(molecule, meta, formula(molecule)))
    say(f"吸附物：{formula(molecule)}，原子数 {len(molecule)}；解析方式：{meta.get('resolved_as')}")
    say("正在采样分子内部构象……")
    conformers, conformer_meta = build_conformers(
        molecule, meta.get("smiles"), count=sampling.conformers, seed=seed,
        optimize=optimize, rmsd_threshold=sampling.conformer_rmsd,
        energy_window=sampling.energy_window,
        preserve_reference=sampling.reference_geometry,
        prune_energy=sampling.energy_prune,
    )
    if not conformers:
        raise ValueError("没有可用的分子内部构象。")
    if conformer_meta["status"] == "single_conformer":
        say(f"内部构象：仅保留输入结构（{conformer_meta.get('reason')}）")
    else:
        say(f"内部构象：生成 {conformer_meta['generated_count']}，去重/筛选后 {len(conformers)}")
    molecule = conformers[0]
    symbols = [site.specie.symbol for site in molecule]
    anchors = select_anchors(molecule, sampling.anchors)
    say("结合原子（分子内索引从1开始）：" + ", ".join(f"{i+1}:{symbols[i]}" for i in anchors))
    asf = AdsorbateSiteFinder(slab, mi_vec=normal.tolist())
    records = enumerate_sites(asf, selected, {"distance": 0.0, "positions": selected,
                                            "symm_reduce": .01 if sampling.site_symmetry else 0})
    if not records:
        raise ValueError(f"没有找到所选位点：{', '.join(selected)}")
    counts = {site_type: sum(r["site_type"] == site_type for r in records) for site_type in selected}
    say("位点枚举：" + ", ".join(f"{k}={v}" for k, v in counts.items()))
    estimate = (len(records) * len(conformers) * len(anchors) * len(sampling.azimuths)
                * len(sampling.tilts) * len(sampling.rolls) * len(sampling.heights))
    if estimate > sampling.max_candidates:
        raise ValueError(f"组合数 {estimate:,} 超过设置的上限 {sampling.max_candidates:,}。"
                         "请降低采样密度或提高 max_candidates；本次没有截断采样。")
    label = formula(molecule).lower()
    run = output / f"{label}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}"
    run.mkdir(exist_ok=False)
    rows, rejected, files = [], [], []
    stats = dict.fromkeys(("attempted", "accepted", "duplicate", "similarity", "collision", "periodic_collision",
                           "below_surface", "outside_cell", "invalid"), 0)
    stats.update(estimated_total=estimate, status="running")
    checker = GeometryFilter(slab, sampling)
    deduplicator = SurfaceDeduplicator(slab, symbols, tolerance=sampling.dedup_tol)
    similar = (SurfaceDeduplicator(slab, symbols, tolerance=sampling.similarity_tol,
                                  slab_tolerance=sampling.similarity_tol)
               if sampling.similarity_tol > 0 else None)
    if similar:
        say(f"实用精简：近似表面/吸附物容差 {sampling.similarity_tol:.3f} Å；"
            "近似归组保留代表，不代表严格重复。")
    else:
        say("精简模式：仅严格几何去重。")
    elements = list(dict.fromkeys([site.specie.symbol for site in slab] + symbols))
    all_symbols = [site.specie.symbol for site in slab] + symbols
    order = sorted(range(len(all_symbols)), key=lambda i: elements.index(all_symbols[i]))
    index_map = {old: new + 1 for new, old in enumerate(order)}
    say(f"将检查 {estimate:,} 个组合；每次运行写入独立目录：{run}")
    if progress:
        progress(0, estimate, dict(stats))
    for site, conformer, anchor, azimuth, tilt, roll, gap in product(
        records, conformers, anchors, sampling.azimuths, sampling.tilts,
        sampling.rolls, sampling.heights,
    ):
        if cancel_event is not None and cancel_event.is_set():
            stats["status"] = "cancelled"
            break
        coords = orient_coordinates(conformer, anchor, frame, azimuth, tilt, roll)
        coords += site["coordinate"] + gap * normal
        record = {
            "candidate_id": stats["attempted"] + 1, "site_type": site["site_type"],
            "site_index": site["site_index"], "anchor_index": anchor + 1,
            "anchor_element": symbols[anchor],
            "anchor_poscar_index": index_map[len(slab) + anchor],
            "conformer_id": conformer.properties.get("conformer_id", 0),
            "azimuth": azimuth, "tilt": tilt, "roll": roll, "height": gap,
            "isolated_energy_kcal_mol": conformer.properties.get("energy_kcal_mol"),
        }
        reason, metrics = checker.check(coords, symbols, site["coordinate"])
        stats["attempted"] += 1
        record.update(metrics)
        if reason is None and deduplicator.is_duplicate(coords):
            reason = "duplicate"
        if reason is None and similar is not None and similar.is_duplicate(coords):
            reason = "similarity"
            match = similar.last_match
            record.update(
                representative_file=rows[match["index"]]["file"],
                adsorbate_max_displacement=match["max_displacement"],
                substrate_max_displacement=match["slab_displacement"],
            )
        if reason:
            stats[reason] += 1
            rejected.append({**record, "reason": reason})
        else:
            stats["accepted"] += 1
            filename = (f'{label}_{site["site_type"]}{site["site_index"]:03d}'
                        f'_a{anchor+1:02d}_{stats["accepted"]:06d}.vasp')
            structure = slab.copy()
            for symbol, coordinate in zip(symbols, coords, strict=True):
                properties = {"selective_dynamics": [True, True, True]} if (
                    "selective_dynamics" in slab.site_properties) else None
                structure.append(symbol, coordinate, coords_are_cartesian=True,
                                 properties=properties)
            grouped = Structure.from_sites([structure[i] for i in order], to_unit_cell=False)
            Poscar(grouped, comment=f"{formula(molecule)} initial adsorption candidate").write_file(run / filename)
            record.update(analyze(structure, len(conformer), filename, site["site_type"],
                                  site["site_index"], anchor_index=anchor))
            record.update(file=filename, adsorbate_formula=formula(conformer))
            rows.append(record)
            files.append(str(run / filename))
        if progress and (stats["attempted"] % 50 == 0 or stats["attempted"] == estimate):
            progress(stats["attempted"], estimate, dict(stats))
    if stats["status"] == "running":
        stats["status"] = "completed" if files else "no_valid_candidates"
    plot_path = run / "adsorption_sites.png" if make_plot else None
    if plot_path:
        plot_sites(slab, records, plot_path, f"{label}: {len(records)} sites, {len(files)} accepted poses")
    metadata = {
        **meta, "schema_version": "adsorption-enumerator-2.1", "formula": formula(molecule),
        "scientific_defaults_version": "legacy-grid-3.0.0",
        "molecular_charge": meta["identity"]["molecular_charge"],
        "molecular_spin_multiplicity": meta["identity"]["spin_multiplicity"],
        "poscar": str(poscar), "surface_normal": normal.tolist(), "site_types": list(selected),
        "site_counts": counts, "repeat": list(repeat), "seed": seed,
        "sampling": asdict(sampling), "conformers": conformer_meta, "stats": stats,
        "surface_preflight": surface_preflight,
        "slab_atom_count": len(slab), "adsorbate_atom_count": len(molecule),
        "adsorbate_poscar_indices": [index_map[i] for i in range(len(slab), len(all_symbols))],
        "adsorbate_bonds": [
            {"i": index_map[len(slab) + bond["i"]],
             "j": index_map[len(slab) + bond["j"]], "order": bond["order"]}
            for bond in molecule.properties.get("molecular_bonds", [])
        ] if "molecular_bonds" in molecule.properties else None,
        "adsorbate_bond_source": conformer_meta.get("graph_status", "unknown"),
        "substrate_poscar_indices": [index_map[i] for i in range(len(slab))],
        "symmetry_operation_count": len(deduplicator.operations),
        "similarity_operation_count": len(similar.operations) if similar else 0,
        "similarity_max_substrate_displacement": max(similar.operation_residuals) if similar else None,
        "similarity_note": "Direct representative matching, no transitive chaining; approximate surface symmetry, not exact duplicates." if similar else None,
        "surface_optimized": False, "adsorption_energy_calculated": False,
        "sampling_scope": "Finite specified angle/height grids and ETKDG molecular conformers; top face; single-atom anchors.",
        "deduplication": "Fixed slab symmetries preserving surface normal and constraints; in-plane PBC; element permutation; no free alignment.",
        "min_image_distance_note": "Null means no periodic image atom within the maximum clash search radius, not an unbounded distance measurement.",
        "output_files": files, "site_plot": str(plot_path) if plot_path else None,
    }
    report = write_reports(run, rows, rejected, metadata)
    say(f"检查 {stats['attempted']:,}；保留 {len(files):,}；重复 {stats['duplicate']:,}；"
        f"近似归组 {stats['similarity']:,}；"
        f"几何剔除 {stats['attempted'] - len(files) - stats['duplicate'] - stats['similarity']:,}")
    say(f"输出目录：{run}")
    if not report.get("xlsx"):
        say("当前环境未安装 xlsxwriter，已保存 CSV；安装 requirements 中的依赖后可同时输出 XLSX。")
    if progress:
        progress(stats["attempted"], estimate, dict(stats))
    return {**report, "files": files, "plot": str(plot_path) if plot_path else None,
            "output": str(run), "stats": stats}


def generate(poscar: Path, adsorbate: str, output: Path, height: float = DEFAULT_HEIGHT,
             site_types: Iterable[str] = SITE_TYPES, repeat: Iterable[int] = DEFAULT_REPEAT,
             offline: bool = False, seed: int = DEFAULT_SEED, optimize: bool = True,
             make_plot: bool = True, log: Callable[[str], None] | None = None, *,
             options=None, cancel_event=None, progress=None, resolver_callback=None, backend=None) -> dict[str, Any]:
    sampling = SamplingOptions.from_dict(options, height=height)
    if backend is not None:
        from adsorption_support.backend_config import BackendOptions
        backend = BackendOptions.from_dict(backend)
        backend.validate_sampling(asdict(sampling))
        if sampling.pipeline != "periodic_contact_v3":
            raise ValueError("联合科学后端仅适用于周期接触生成流程。")
    if sampling.pipeline == "legacy_grid_v2":
        return _generate_legacy(poscar, adsorbate, output, height, site_types, repeat,
                                offline, seed, optimize, make_plot, log,
                                options=asdict(sampling), cancel_event=cancel_event,
                                progress=progress)
    from adsorption_support.pipeline import generate_periodic
    return generate_periodic(
        poscar, adsorbate, output, sampling=sampling, site_types=site_types,
        repeat=repeat, offline=offline, seed=seed, optimize=optimize,
        make_plot=make_plot, log=log, cancel_event=cancel_event, progress=progress,
        resolver=resolver_callback or resolve, formula=formula, plotter=plot_sites, backend=backend,
    )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="从 POSCAR 和分子输入枚举吸附位点并生成 POSCAR。")
    p.add_argument("adsorbate", nargs="?", help="SMILES、CAS、名称或本地分子文件")
    interface = p.add_mutually_exclusive_group()
    interface.add_argument("--cli", action="store_true", help="命令行模式")
    interface.add_argument("--gui", action="store_true", help="GUI 模式")
    interface.add_argument("--tui", action="store_true", help="离线终端向导（Linux/SSH，无需图形显示）")
    p.add_argument("--json", action="store_true", help="参数 CLI 向 stdout 写一份 JSON 结果，进度写 stderr")
    p.add_argument("--task-store", type=Path, help="终端任务记录路径（默认使用用户配置目录）")
    backend_config = p.add_mutually_exclusive_group()
    backend_config.add_argument("--backend-json", help="联合科学后端的 JSON 配置（离线位点、SOAP与本地模型）")
    backend_config.add_argument("--backend-config", type=Path, help="联合科学后端的 JSON 配置文件")
    p.add_argument("--research-goal", choices=("structure_search", "training_data"),
                   help="科研用途：较优构型搜索或训练数据准备；未提供后端时启用原生位点与 SOAP 选样")
    p.add_argument("--poscar", default="POSCAR")
    p.add_argument("--adsorbate", dest="adsorbate_option")
    p.add_argument("--output-dir", default="adsorption_output")
    p.add_argument("--height", type=float, default=DEFAULT_HEIGHT, help="旧高度网格的锚点高度；v3使用接触距离先验")
    p.add_argument("--site-types", nargs="+", choices=SITE_TYPES, default=list(SITE_TYPES))
    p.add_argument("--repeat", nargs=3, type=int, default=list(DEFAULT_REPEAT), metavar=("NX", "NY", "NZ"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    network = p.add_mutually_exclusive_group()
    network.add_argument("--offline", dest="offline", action="store_true", default=True,
                         help="离线运行（默认），禁止查询 PubChem")
    network.add_argument("--online", dest="offline", action="store_false", help="显式允许查询 PubChem")
    p.add_argument("--no-opt", action="store_true", help="不优化孤立分子的内部构象")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--conformers", type=int, default=12, help="ETKDG 内部构象采样数")
    p.add_argument("--workflow-preset", help="记录交互方案版本；实际参数仍由本次命令指定")
    p.add_argument("--anchors", default="heavy", help="heavy / all / 分子原子索引，例如 1,3")
    p.add_argument("--chemistry-policy", choices=("chon", "geometry"), default="chon",
                   help="chon：离线分析完整 CHON 分子的常规配位；geometry：保留全部几何假设")
    p.add_argument("--required-anchor-indices", nargs="*", type=int, default=[],
                   help="必须同时结合的分子原子编号（1–2 个，独立于允许锚点集合）")
    p.add_argument("--binding-kinds", nargs="+", choices=("single", "chelate_same_center", "cross_center", "pi", "ring", "free", "triple"),
                   default=["single", "chelate_same_center", "cross_center", "pi", "ring", "free"],
                   help="选择单齿、同中心双齿、跨中心双齿、π、环面或自由取向")
    p.add_argument("--surface-region-indices", nargs="*", type=int, default=[],
                   help="搜索区域的输入基底原子编号；扩胞时包含其全部复制")
    p.add_argument("--surface-region-rule", choices=("any", "all"), default="any",
                   help="至少一个(any)或全部(all)实际配位中心位于选区")
    p.add_argument("--azimuths", nargs="+", type=float, default=[0, 90, 180, 270])
    p.add_argument("--tilts", nargs="+", type=float, default=[0, 45, 90, 135, 180])
    p.add_argument("--rolls", nargs="+", type=float, default=[0, 90, 180, 270])
    p.add_argument("--heights", nargs="+", type=float, help="旧高度网格的多个锚点高度 (Å)，覆盖 --height")
    p.add_argument("--conformer-rmsd", type=float, default=.25, help="孤立构象全原子 RMSD 阈值 (Å)")
    p.add_argument("--energy-window", type=float, default=20, help="孤立分子力场能量窗 (kcal/mol)")
    p.add_argument("--dedup-tol", type=float, default=.002, help="完整构型数值去重容差 (Å)")
    p.add_argument("--similarity-tol", type=float, default=0, help="近似归组容差 (Å)；v3保留全部组员，0关闭")
    p.add_argument("--collision-scale", type=float, default=.65, help="共价半径和的碰撞阈值系数")
    p.add_argument("--max-candidates", type=int, default=200000,
                   help="v3原始起点预算；稳定分层不足每层1个时报错，adaptive记录部分覆盖；v2为组合上限")
    p.add_argument("--site-symmetry", action="store_true", help="仅v2预缩减等价位点；v3按完整构型去重")
    p.add_argument("--pipeline", choices=("periodic_contact_v3", "legacy_grid_v2"), default="periodic_contact_v3")
    p.add_argument("--search-strategy", choices=("stratified", "adaptive"), default="stratified",
                   help="stratified 稳定分层采样（默认）；adaptive 渐进自适应采样（实验）")
    p.add_argument("--novelty-policy", choices=("retention", "structural"), default="retention",
                   help="adaptive 实验反馈：保留产出，或固定表面对称/周期/接触拓扑分级新颖性")
    p.add_argument("--local-refinement", action="store_true",
                   help="structural 实验模式：共用原始预算，围绕父候选约束旋转/自由位移")
    p.add_argument("--novelty-archive", choices=("bounded", "stratified"), default="bounded")
    p.add_argument("--local-search-policy", choices=("fixed", "multiscale"), default="fixed")
    p.add_argument("--local-max-depth", type=int, default=3)
    p.add_argument("--distance-scales", nargs="+", type=float, default=[.85, 1., 1.15], help="元素对接触距离先验的短/中/长倍率")
    p.add_argument("--distance-policy", choices=("auto", "legacy"), default="auto",
                   help="auto 按接触机制选择共价/范德华/氢键先验；legacy 重放旧距离规则")
    p.add_argument("--free-orientations", type=int, default=4, help="每局部位点的Haar均匀自由取向数")
    p.add_argument("--off-symmetry", type=int, default=2, help="面片内偏心位置采样预算")
    p.add_argument("--max-denticity", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--joint-torsions", action="store_true", help="联合拟合可转单键与多锚点接触距离")
    p.add_argument("--experimental-multidentate", action="store_true", help="显式启用三锚点实验通道，含2+1分配")
    p.add_argument("--torsion-max-evaluations", type=int, default=80)
    p.add_argument("--conformer-policy", choices=("legacy", "auto_ensemble", "reference_only", "reference_ensemble", "resample"), default="legacy")
    p.add_argument("--site-catalog", help="复用独立基底位点库；核对结构、周期拓扑、参数和算法版本")
    p.add_argument("--site-ids", dest="selected_site_ids", nargs="+", default=(), help="仅使用位点库中选定的位点身份")
    p.add_argument("--site-selection-mode", choices=("reference", "pool", "combination"), default="reference")
    p.add_argument("--site-sampling-policy", choices=("all", "representative_first_v1"), default="all")
    p.add_argument("--site-combinations", type=json.loads, default=(), help="明确的多齿位点组合 JSON 数组")
    p.add_argument("--terminal-hydrogen-rotations", type=int, choices=(0, 2, 3, 4, 6), default=0,
                   help="表面放置后采样末端显式氢朝向；与全局姿态共用起点预算")
    p.add_argument("--chemical-exploration-fraction", type=float, default=0., help="adaptive 中弱接触软规则探索的起点份额上限（0–0.25）")
    p.add_argument("--constrained-internal-samples", type=int, default=0,
                   help="每父候选的锚点约束内部构象提案上限（0–8；0 关闭），共用原始起点和拟合预算")
    p.add_argument("--fit-evaluation-budget", type=int, help="独立的双齿/三齿/柔性拟合残差调用上限；0 禁用拟合")
    p.add_argument("--training-perturbations", action="store_true", help="训练用途：同原始预算内生产可重放的受约束非平衡结构")
    p.add_argument("--perturbation-scales", type=json.loads, help='无量纲扰动比例 JSON：contact、position、rotation、internal')
    p.add_argument("--screening-strategy", choices=("geometry", "geometry_ml", "full_ml"))
    p.add_argument("--model-evaluation-budget", type=int, help="主模型及复核模型共用的单点尝试上限，不含优化步")
    p.add_argument("--training-output", choices=("all", "representative", "custom"))
    p.add_argument("--budget-per-stratum", type=int, default=24, help="每环境×结合模式×内部构象的有限起点预算")
    p.add_argument("--surface-side", choices=("top", "bottom", "both"), default="top")
    p.add_argument("--geometry-mode", choices=("slab", "manual"), default="slab",
                   help="slab 要求法向外部平面真空；manual 显式接收特殊几何并记录预检依据")
    p.add_argument("--resample-reference", action="store_true", help="允许重新采样本地分子参考几何")
    p.add_argument("--energy-prune", action="store_true", help="显式启用孤立分子力场能量窗筛除，默认仅标记")
    p.add_argument("--molecular-charge", type=int, help="独立指定分子电荷；未给出时采用明确来源或标记未知")
    p.add_argument("--molecular-multiplicity", type=int, help="分子自旋多重度；未给出时采用参考来源或标记未知")
    return p


def cli(argv: list[str] | None = None) -> int:
    if any(flag in (sys.argv[1:] if argv is None else argv) for flag in ("--tui", "--cli", "--json")):
        for stream in (sys.stdin, sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")
    args = parser().parse_args(argv)
    if args.json and not args.cli:
        parser().error("--json 仅用于无交互的 --cli 模式。")
    if args.tui:
        if not args.offline:
            parser().error("终端向导仅支持离线运行，请去掉 --online。")
        from adsorption_support.terminal_ui import run_terminal
        return run_terminal(generate, resolve, formula, initial=cli_settings(args), store_path=args.task_store,
                            surface_hint=terminal_surface_argument(args))
    if args.gui:
        arguments = sys.argv[1:] if argv is None else argv
        try:
            if list(arguments) == ["--gui"]:
                gui()
            else:
                from adsorption_support.workflow import recommended_settings
                gui(recommended_settings(cli_settings(args)))
            return 0
        except Exception as error:
            print(f"无法启动可视化工作台：{error}\n请检查 X11 显示连接和当前 Python 的 tkinter；无显示批量任务使用 --cli。", file=sys.stderr)
            return 2
    value = args.adsorbate_option or args.adsorbate
    if not value and args.cli:
        parser().error("参数 CLI 必须提供 --adsorbate 或分子位置参数；不会打开交互提示。")
    value = value or input("请输入吸附物（SMILES/CAS/名称/分子文件）：").strip()
    try:
        settings = {**cli_settings(args), "adsorbate": value}
        if args.json:
            settings["log"] = lambda message: print(message, file=sys.stderr)
        result = generate(**settings)
    except (OSError, ValueError, InputError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        if args.json:
            print(json.dumps({"schema_version": "adsorption-cli-result-1", "exit_code": 2, "error": str(exc)}, ensure_ascii=False))
        return 2
    code = cli_result_code(result)
    if args.json:
        print(json.dumps({"schema_version": "adsorption-cli-result-1", "exit_code": code, "result": result},
                         ensure_ascii=False, allow_nan=False, default=str))
    return code


def cli_result_code(result):
    if result["stats"].get("status") == "no_valid_candidates":
        return 3
    if result["stats"].get("status") == "cancelled":
        return 130
    if result["stats"].get("status") == "fit_budget_exhausted":
        print("内部拟合预算用尽；已生成的有效结构与进度记录保留。", file=sys.stderr)
        return 5
    if result.get("backend", {}).get("status") == "cancelled":
        return 130
    if result.get("backend", {}).get("status") in {"failed", "completed_with_errors", "completed_with_model_skips"}:
        print(f"联合后端未完整完成：{result['backend']['manifest']}", file=sys.stderr)
        return 4
    return 0


def terminal_surface_argument(args):
    """In the interactive entry, `adsorb POSCAR` names the surface."""
    value = args.adsorbate or ""
    if args.tui and Path(value).name.upper().startswith(("POSCAR", "CONTCAR")):
        return value
    return None


def cli_settings(args):
    """One configuration mapping for batch CLI and the terminal editor."""
    settings = {"poscar": str(Path(args.poscar).expanduser().resolve()),
            "adsorbate": args.adsorbate_option or args.adsorbate or "",
            "output": str(Path(args.output_dir).expanduser().resolve()),
            "height": args.height, "site_types": args.site_types, "repeat": args.repeat,
            "offline": args.offline, "seed": args.seed, "optimize": not args.no_opt,
            "make_plot": not args.no_plot,
            "options": {"reference_geometry": not args.resample_reference,
                        **{name: getattr(args, name) for name in (
                            "conformers", "anchors", "chemistry_policy", "azimuths", "tilts", "rolls", "heights",
                            "conformer_rmsd", "energy_window", "dedup_tol", "similarity_tol", "collision_scale",
                            "max_candidates", "site_symmetry", "pipeline", "search_strategy", "novelty_policy", "local_refinement",
                            "novelty_archive", "local_search_policy", "local_max_depth", "distance_scales", "distance_policy", "free_orientations",
                            "off_symmetry", "max_denticity", "budget_per_stratum", "surface_side", "geometry_mode",
                            "energy_prune", "molecular_charge", "molecular_multiplicity", "surface_region_indices",
                            "surface_region_rule", "binding_kinds", "required_anchor_indices", "joint_torsions",
                            "experimental_multidentate", "torsion_max_evaluations", "workflow_preset",
                            "training_perturbations", "fit_evaluation_budget", "conformer_policy", "terminal_hydrogen_rotations", "chemical_exploration_fraction", "constrained_internal_samples", "site_catalog", "selected_site_ids", "site_selection_mode", "site_combinations", "site_sampling_policy")}}}
    if args.perturbation_scales is not None:
        settings["options"]["perturbation_scales"] = args.perturbation_scales
    surface = terminal_surface_argument(args)
    if surface:
        settings["poscar"] = str(Path(surface).expanduser().resolve())
        settings["adsorbate"] = args.adsorbate_option or ""
    if args.backend_json:
        settings["backend"] = json.loads(args.backend_json)
    elif args.backend_config:
        from adsorption_support.backend_config import load_backend_config
        settings["backend"] = load_backend_config(args.backend_config).as_dict()
    if args.research_goal:
        from adsorption_support.backend_config import BackendOptions
        backend = settings.get("backend") or {"site_backends": ["native"]}
        settings["backend"] = BackendOptions.from_dict({**backend, "research_goal": args.research_goal}).as_dict()
    overrides = {key: getattr(args, key) for key in ("screening_strategy", "model_evaluation_budget", "training_output") if getattr(args, key) is not None}
    if overrides:
        from adsorption_support.backend_config import BackendOptions
        settings["backend"] = BackendOptions.from_dict({**(settings.get("backend") or {"site_backends": ["native"]}), **overrides}).as_dict()
    return settings


def gui(defaults=None) -> None:
    from adsorption_support.gui import run_gui
    run_gui(generate, defaults, resolver_callback=resolve)


def main() -> int:
    arguments = sys.argv[1:]
    if arguments[:1] == ["sites"]:
        from adsorption_support.site_catalog import main as site_main
        try:
            return site_main(arguments[1:])
        except (OSError, ValueError, ImportError) as error:
            print(f"位点分析未完成：{error}", file=sys.stderr)
            return 2
    if arguments[:1] == ["--tui"]:
        arguments = arguments[1:]
    if arguments[:1] == ["view"]:
        from adsorption_support.native_launcher import view_command
        try:
            return view_command(arguments[1:])
        except (OSError, ValueError, ImportError) as error:
            print(f"无法打开三维勾选：{error}", file=sys.stderr)
            return 2
    if len(sys.argv) == 1:
        try:
            gui()
            return 0
        except Exception as exc:
            print(f"无法启动 GUI：{exc}\\n请使用 --cli 运行。", file=sys.stderr)
            return 2
    return cli()


if __name__ == "__main__":
    raise SystemExit(main())
