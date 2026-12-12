"""Prepare GUI surface checks and previews without importing or owning Tk."""

from hashlib import sha256
from pathlib import Path
import json
import tempfile


class SurfaceFileChanged(ValueError):
    """The substrate no longer matches its preview."""


def read_surface_snapshot(path, mode, confirmed=None):
    """Hash and parse one immutable byte sequence, off the Tk thread."""
    from .surface_input import read_surface_structure
    path = Path(path).expanduser().resolve()
    try:
        data = path.read_bytes()
    except OSError as error:
        if confirmed is not None:
            raise SurfaceFileChanged(f"已确认的基底无法读取，请重新选择。{error}") from error
        raise
    fingerprint = {"path": str(path), "sha256": sha256(data).hexdigest(), "size_bytes": len(data)}
    if confirmed is not None and fingerprint != confirmed:
        raise SurfaceFileChanged("基底文件内容已变化，已停止生成。请重新核对元素、约束和位点范围。")
    with tempfile.TemporaryDirectory(prefix="adsorption-surface-") as directory:
        snapshot = Path(directory) / path.name
        snapshot.write_bytes(data)
        try:
            return read_surface_structure(snapshot, mode=mode), fingerprint
        except ValueError as error:
            raise ValueError(str(error).replace(str(snapshot), str(path))) from error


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
    from .surface_input import inspect_surface, preflight_text

    slab, fingerprint = read_surface_snapshot(path, mode)
    count = len(slab)
    formula = slab.composition.formula
    if mode == "particle" and tuple(counts) != (1, 1, 1):
        raise ValueError("独立颗粒不进行周期扩胞，请使用 repeat=1,1,1。")
    issue = None
    try:
        diagnostic = inspect_surface(slab, mode=mode)
    except ValueError as error:
        if mode != "slab":
            raise
        issue = str(error)
        diagnostic = {**inspect_surface(slab, mode="manual"), "mode": mode, "user_override": False}
    constraints = slab.site_properties.get("selective_dynamics", [[True] * 3] * count)
    fixed = sum(not any(flags) for flags in constraints)
    partial = sum(any(flags) and not all(flags) for flags in constraints)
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
    if issue:
        summary = "未确认外部平面真空；请检查表面模型或查看检查依据。"
    elif mode == "manual":
        summary = f"已选择手动模式 · {len(slab)} 原子；检查依据已保留。"
    elif mode == "particle":
        summary = f"预检通过 · {len(slab)} 原子 · 独立颗粒，非周期搜索。"
    else:
        clearance = diagnostic["largest_covalent_clearance_angstrom"]
        summary = f"预检通过 · {len(slab)} 原子 · 包络外净空 {clearance:.2f} Å。"
    details = (preflight_text(diagnostic) + f"\n原胞 {formula} · {count} 原子 · "
               f"全固定 {fixed} · 部分约束 {partial} · 全可动 {count-fixed-partial}。")
    if issue:
        details += "\n\n" + issue
    return {
        "path": str(preview), "metadata": str(metadata),
        "input_count": count, "copies": counts[0] * counts[1],
        "context": {"kind": "surface", "input_indices": mapping},
        "check": {"ok": issue is None, "summary": summary, "source_file_identity": fingerprint,
                  "details": details, "diagnostic": diagnostic},
        "status": f"{slab.composition.formula} · 原胞固定 {fixed}/{count} · 部分约束 {partial} · "
                  + ("颗粒" if mode == "particle" else {"top": "上表面", "bottom": "下表面", "both": "双面"}.get(side, side)),
    }
