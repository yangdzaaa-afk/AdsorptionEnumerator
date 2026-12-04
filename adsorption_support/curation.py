"""Select direct representatives from an existing adsorption run.

This operation preserves the source run and copies unchanged representative
POSCAR bytes into a new directory. Approximate slab mappings are explicitly
labelled as similarity grouping, never as exact structural duplicates.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
from pymatgen.core import Lattice, Molecule, Structure

from adsorption_support.geometry import SurfaceDeduplicator
from adsorption_support.equivalence import ContactEquivalence
from adsorption_support.cell_representation import source_frame
from adsorption_support.reporting import write_reports


def _read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _contained_file(source, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 1:
        raise ValueError(f"源 manifest 文件名必须位于本次结果目录：{name}")
    candidate = (source / relative).resolve()
    try:
        candidate.relative_to(source)
    except ValueError as error:
        raise ValueError(f"源文件超出结果目录：{name}") from error
    if not candidate.is_file():
        raise ValueError(f"找不到源构型文件：{candidate}")
    return candidate


def _role_indices(metadata, count):
    def parse(field):
        values = metadata.get(field)
        if not isinstance(values, list) or not values:
            raise ValueError(f"源 metadata 缺少有效的 {field}。")
        try:
            indices = [int(value) - 1 for value in values]
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(f"{field} 必须是从 1 开始的原子索引列表。") from error
        if any(isinstance(value, bool) or float(value) != int(value) for value in values):
            raise ValueError(f"{field} 必须是整数索引。")
        if len(indices) != len(set(indices)):
            raise ValueError(f"{field} 包含重复索引。")
        return indices
    substrate = parse("substrate_poscar_indices")
    adsorbate = parse("adsorbate_poscar_indices")
    if sorted(substrate + adsorbate) != list(range(count)):
        raise ValueError("源 metadata 的基底/吸附物原子映射必须不重叠并覆盖整个 POSCAR。")
    return substrate, adsorbate


def _same_substrate(reference, structure, substrate_indices, lattice):
    if len(reference) != len(structure):
        raise ValueError("源构型的原子数不同，不能作为同一固定基底的构型归组。")
    if [str(site.specie) for site in reference] != [str(site.specie) for site in structure]:
        raise ValueError("源构型的元素顺序不同，原子映射不再一致。")
    if not np.allclose(reference.lattice.matrix, structure.lattice.matrix, atol=1e-8, rtol=0):
        raise ValueError("源构型的晶胞不同，不能使用同一固定基底归组。")
    for index in substrate_indices:
        first_properties, second_properties = reference[index].properties, structure[index].properties
        if first_properties.keys() != second_properties.keys() or any(
            not np.array_equal(first_properties[key], second_properties[key]) for key in first_properties
        ):
            raise ValueError("源构型的基底原子属性或 Selective dynamics 已改变。")
        distance = lattice.get_distance_and_image(
            reference[index].frac_coords, structure[index].frac_coords
        )[0]
        if distance > 1e-6:
            raise ValueError("源构型的基底位置已改变，不能作为同一固定基底归组。")


def curate_run(source, tolerance=.2, output=None, log=None,
               cancel_event=None, progress=None):
    """Group existing configurations against retained direct representatives.

    Both the maximum slab mapping displacement and the adsorbate maximum
    mapped-atom displacement use the explicitly chosen tolerance (Å).
    Memberships always point directly to copied representatives; grouping does
    not form a chain of near neighbours or modify original structure bytes.
    """
    say = log or print
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("相似构型容差必须是正的有限数（Å）。")
    source = Path(source).expanduser().resolve()
    metadata_path = source / "metadata.json"
    manifest_path = source / "manifest.csv"
    if not metadata_path.is_file() or not manifest_path.is_file():
        raise ValueError("请选择包含 metadata.json 和 manifest.csv 的生成结果目录。")
    source_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(source_metadata, dict):
        raise ValueError("源 metadata.json 必须是 JSON 对象。")
    source_rows = _read_csv(manifest_path)
    if not source_rows:
        raise ValueError("源 manifest 中没有可归组的构型。")
    sources = [_contained_file(source, row.get("file", "")) for row in source_rows]
    if len(sources) != len(set(sources)):
        raise ValueError("源 manifest 包含重复文件条目。")
    reference = Structure.from_file(sources[0])
    reference, _ = source_frame(reference, source_rows[0], source_metadata)
    substrate_indices, adsorbate_indices = _role_indices(source_metadata, len(reference))
    slab = Structure.from_sites([reference[index] for index in substrate_indices],
                                to_unit_cell=False)
    species = [reference[index].specie.symbol for index in adsorbate_indices]
    lattice = Lattice(reference.lattice.matrix, pbc=(True, True, False))
    contact_aware = (source_metadata.get("schema_version", "").startswith("adsorption-enumerator-3")
                     or bool(source_metadata.get("curation", {}).get("contact_aware")))
    if contact_aware:
        molecule = Molecule(species, [reference[index].coords for index in adsorbate_indices],
                            properties={"source_molblock": source_metadata.get("molecular_graph_molblock")})
        selector = ContactEquivalence(slab, molecule, tolerance=tolerance, approximate=True)
    else:
        selector = SurfaceDeduplicator(
            slab, species, tolerance=tolerance, slab_tolerance=tolerance
        )
    if output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        destination = source.with_name(source.name + f"_representatives_{stamp}")
    else:
        destination = Path(output).expanduser().resolve()
    if destination.exists():
        raise ValueError(f"代表构型输出目录已存在，请选择新目录：{destination}")
    try:
        destination.relative_to(source)
    except ValueError:
        pass
    else:
        raise ValueError("代表构型输出目录不能放在源结果目录内部。")
    destination.mkdir(parents=True, exist_ok=False)
    say(f"近似相似归组：基底与吸附物最大原子映射容差均为 {tolerance:.3f} Å。")
    say("源构型保持不变；每个成员直接匹配到保留代表，不使用传递归组。")
    stats = dict.fromkeys((
        "attempted", "accepted", "similarity", "duplicate", "collision",
        "periodic_collision", "below_surface", "outside_cell", "invalid",
    ), 0)
    stats.update(estimated_total=len(source_rows), status="running", unresolved_contact_frame=0)
    representatives, rejections, memberships, files = [], [], [], []
    # Unresolved records are copied independently and never enter the selector.
    # Its indices therefore refer only to this explicit subset of representatives.
    selector_representatives = []
    if progress:
        progress(0, len(source_rows), dict(stats))
    for row, source_file in zip(source_rows, sources, strict=True):
        if cancel_event is not None and cancel_event.is_set():
            stats["status"] = "cancelled"
            break
        structure = Structure.from_file(source_file)
        structure, matching_row = source_frame(structure, row, source_metadata)
        _same_substrate(reference, structure, substrate_indices, lattice)
        coordinates = np.array([structure[index].coords for index in adsorbate_indices])
        restoration = matching_row.get("source_frame_restoration") or {}
        restoration = json.loads(restoration) if isinstance(restoration, str) else restoration
        independent = restoration.get("status") == "partial"
        curation_reason = "unresolved_contact_frame" if independent else ""
        curation_note = "接触记录的坐标系无法完整恢复，独立保留，不参与近似归组。" if independent else ""
        if independent:
            similar = False
            stats["unresolved_contact_frame"] += 1
        elif contact_aware:
            contacts = matching_row.get("expected_contacts") or []
            contacts = json.loads(contacts) if isinstance(contacts, str) else contacts
            similar = selector.is_duplicate(coordinates, contacts,
                                            side=row.get("surface_side", "top"))
        else:
            similar = selector.is_duplicate(coordinates)
        stats["attempted"] += 1
        if similar:
            match = selector.last_match
            representative = selector_representatives[int(match["index"])]
            target_file = representative["file"]
            adsorbate_displacement = float(match["max_displacement"])
            substrate_displacement = float(match["slab_displacement"])
            stats["similarity"] += 1
            representative["group_size"] += 1
            rejections.append({
                **row, "status": "similarity", "reason": "similarity",
                "source_file": source_file.name, "representative_file": target_file,
                "adsorbate_max_displacement": adsorbate_displacement,
                "substrate_max_displacement": substrate_displacement,
            })
        else:
            target_file = source_file.name
            target = destination / target_file
            shutil.copy2(source_file, target)
            stats["accepted"] += 1
            representative = {
                **row, "file": target_file, "status": "accepted",
                "source_file": source_file.name, "group_size": 1,
            }
            if independent:
                representative.update(curation_reason=curation_reason, curation_note=curation_note,
                                      source_frame_restoration=restoration)
            else:
                selector_representatives.append(representative)
            representatives.append(representative)
            files.append(str(target))
            adsorbate_displacement = substrate_displacement = 0.0
        memberships.append({
            "source_file": source_file.name, "representative_file": target_file,
            "is_representative": not similar,
            "adsorbate_max_displacement": adsorbate_displacement,
            "substrate_max_displacement": substrate_displacement,
            "curation_reason": curation_reason, "curation_note": curation_note,
        })
        if progress and (stats["attempted"] % 25 == 0 or stats["attempted"] == len(source_rows)):
            progress(stats["attempted"], len(source_rows), dict(stats))
    if stats["status"] == "running":
        stats["status"] = "completed"
    sizes = {row["file"]: row["group_size"] for row in representatives}
    for member in memberships:
        member["group_size"] = sizes[member["representative_file"]]
    membership_path = destination / "membership.csv"
    with membership_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "source_file", "representative_file", "is_representative", "group_size",
            "adsorbate_max_displacement", "substrate_max_displacement",
            "curation_reason", "curation_note",
        ])
        writer.writeheader()
        writer.writerows(memberships)
    metadata = deepcopy(source_metadata)
    metadata.pop("reports", None)
    metadata.pop("report_note", None)
    metadata.update({
        "schema_version": "adsorption-representatives-1.0",
        "stats": stats,
        "source_stats": deepcopy(source_metadata.get("stats", {})),
        "source_run": str(source),
        "source_metadata": str(metadata_path),
        "output_files": files,
        "site_plot": None,
        "symmetry_operation_count": len(selector.operations),
        "curation": {
            "method": "direct_representative_similarity",
            "contact_aware": contact_aware,
            "exact_duplicate_claim": False,
            "source_count": len(source_rows),
            "processed_count": stats["attempted"],
            "substrate_tolerance_angstrom": tolerance,
            "adsorbate_tolerance_angstrom": tolerance,
            "membership_csv": str(membership_path),
            "source_unchanged": True,
            "poscar_bytes_unchanged": True,
            "transitive_clustering": False,
            "unresolved_contact_frame_count": stats["unresolved_contact_frame"],
            "unresolved_contact_frame_policy": "preserve_as_independent_representative",
            "description": (
                "Approximate fixed-slab similarity representatives, preserving element, "
                "selective-dynamics subspaces and top surface; direct in-plane periodic "
                "mapped-atom matching. These are not exact structural duplicates."
            ),
        },
    })
    reports = write_reports(destination, representatives, rejections, metadata)
    say(f"已检查 {stats['attempted']}，保留 {stats['accepted']} 个代表，近似归组 {stats['similarity']}。")
    if stats["unresolved_contact_frame"]:
        say(f"其中 {stats['unresolved_contact_frame']} 个接触记录的坐标系无法完整恢复，已独立保留；原因见代表清单。")
    say(f"新目录：{destination}")
    if progress:
        progress(stats["attempted"], len(source_rows), dict(stats))
    return {
        **reports, "files": files, "plot": None, "output": str(destination),
        "stats": stats, "membership": str(membership_path),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="保留原结果，生成近似相似吸附构型的代表集合。")
    parser.add_argument("source", type=Path, help="已有结果目录")
    parser.add_argument("--tolerance", type=float, default=.2, help="基底/吸附物映射最大位移容差 Å")
    parser.add_argument("--output", type=Path, help="新输出目录（必须不存在）")
    args = parser.parse_args(argv)
    curate_run(args.source, args.tolerance, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
