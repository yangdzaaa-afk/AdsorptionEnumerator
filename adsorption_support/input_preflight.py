"""Prepare GUI surface checks and previews without importing or owning Tk."""

from pathlib import Path
import json


def surface_request_key(path, repeat, mode):
    """Include file identity so a prior check cannot authorize changed input."""
    try:
        file = Path(path).expanduser().resolve()
        stat = file.stat()
        identity = (str(file), stat.st_size, stat.st_mtime_ns)
    except (OSError, ValueError):
        identity = (str(path), None, None)
    return (*identity, str(repeat), str(mode))


def prepare_surface_preview(path, counts, mode, side, output, revision):
    """Return a viewable slab even when the requested applicability check fails."""
    from pymatgen.io.vasp.inputs import Poscar
    from .surface_input import inspect_surface, preflight_text, read_surface_structure

    slab = read_surface_structure(path)
    count = len(slab)
    diagnostic = inspect_surface(slab, mode="manual")
    issue = None
    try:
        diagnostic = inspect_surface(slab, mode=mode)
    except ValueError as error:
        issue = str(error)
        diagnostic = {**diagnostic, "mode": mode, "user_override": False}
    constraints = slab.site_properties.get("selective_dynamics", [[True] * 3] * count)
    fixed = sum(not any(flags) for flags in constraints)
    slab.add_site_property("adsorption_input_index", list(range(1, count + 1)))
    slab.make_supercell(counts)
    mapping = tuple(int(index) for index in slab.site_properties["adsorption_input_index"])
    slab.remove_site_property("adsorption_input_index")
    output = Path(output)
    preview = output / f"surface-{revision}.vasp"
    Poscar(slab, sort_structure=False).write_file(preview)
    metadata = output / f"surface-{revision}.json"
    metadata.write_text(json.dumps({
        "substrate_poscar_indices": list(range(1, len(slab) + 1)),
        "adsorbate_poscar_indices": [], "surface_side": side,
        "adsorbate_bonds": [], "adsorbate_bond_source": "none",
        "surface_input_indices": mapping,
    }, ensure_ascii=False), encoding="utf-8")
    clearance = diagnostic["largest_covalent_clearance_angstrom"]
    if issue:
        summary = "未确认外部平面真空；请检查表面模型或查看检查依据。"
    elif mode == "manual":
        summary = f"已选择手动模式 · {len(slab)} 原子；检查依据已保留。"
    else:
        summary = f"预检通过 · {len(slab)} 原子 · 包络外净空 {clearance:.2f} Å。"
    details = preflight_text(diagnostic)
    if issue:
        details += "\n\n" + issue
    return {
        "path": str(preview), "metadata": str(metadata),
        "input_count": count, "copies": counts[0] * counts[1],
        "context": {"kind": "surface", "input_indices": mapping},
        "check": {"ok": issue is None, "summary": summary,
                  "details": details, "diagnostic": diagnostic},
        "status": f"{len(slab)} 原子 · 原胞固定 {fixed}/{count} · "
                  + {"top": "上表面", "bottom": "下表面", "both": "双面"}.get(side, side),
    }
