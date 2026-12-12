"""Content-based POSCAR loading and explicit planar-vacuum diagnostics.

The preflight is a geometric applicability check for the slab generator. A
free plane outside covalent-radius envelopes is evidence of planar external
vacuum, not a pore-accessibility or adsorption-energy calculation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from monty.io import zopen
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import BadPoscarWarning, Poscar

from adsorption_support.geometry import surface_frame, boundary_conditions


PREFLIGHT_VERSION = "planar-vacuum-1.0"
_NARROW_GAP_ANGSTROM = 2.0
_REQUIRED_GAP_RATIO = 2.5
_MINIMUM_EXTERNAL_GAP_ANGSTROM = 4.0


def apply_geometry_mode(slab, mode):
    """POSCAR has no nonperiodic flag; a particle choice is explicit and recorded."""
    if mode != "particle":
        return slab
    from .geometry import GeometryLattice
    return Structure(GeometryLattice(slab.lattice.matrix, pbc=(False, False, False)), slab.species,
        slab.cart_coords, coords_are_cartesian=True, site_properties=slab.site_properties,
        labels=slab.labels, properties=slab.properties)


def read_surface_structure(path, *, mode=None):
    """Accept POSCAR content independently of its filename or extension."""
    path = Path(path).expanduser().resolve()
    try:
        # The file picker represents a POSCAR choice. Let its contents, not
        # names such as POSCAR/CONTCAR/表面结构, determine whether it is valid.
        with zopen(path, "rt", encoding="utf-8") as stream:
            text = stream.read()
        poscar = Poscar.from_str(text)
    except (ValueError, IndexError, KeyError, TypeError, BadPoscarWarning) as poscar_error:
        if path.name.upper().startswith(("POSCAR", "CONTCAR")) and path.suffix.lower() not in {".cif", ".json"}:
            raise ValueError(f"无法读取基底结构；请提供有效 POSCAR 内容：{path}；{poscar_error}") from poscar_error
        try:
            # Retain the existing ability to load another recognized format.
            return apply_geometry_mode(Structure.from_file(path), mode)
        except (ValueError, IndexError, KeyError, TypeError) as error:
            raise ValueError(f"无法读取基底结构；请提供有效 POSCAR 内容：{path}；{poscar_error}") from error
    if not poscar.true_names:
        raise ValueError("无法确认 POSCAR 元素。请在原子数前补充元素行，或在每行坐标末尾标明元素。")
    # pymatgen discards all-true flags (even truncated rows) and turns an
    # unrecognized symbol into False. Inspect the original tokens before use.
    lines = text.splitlines()
    for i in range(6, len(lines)):
        tokens = lines[i-1].split("#", 1)[0].split()
        if tokens and all(t.isdigit() for t in tokens) and lines[i].strip().lower().startswith("s"):
            for n in range(i + 2, i + 2 + len(poscar.structure)):
                flags = lines[n].split()[3:6] if n < len(lines) else []
                if len(flags) != 3 or not set(flags) <= {"T", "F"}:
                    raise ValueError(f"POSCAR 第 {n+1} 行的 Selective dynamics 约束需要三个大写 T 或 F。")
            break
    return apply_geometry_mode(poscar.structure, mode)


def _largest_free_gap(heights, radii, period):
    """Largest uncovered interval on a periodic projected coordinate axis."""
    intervals = []
    for height, radius in zip(heights, radii, strict=True):
        if 2 * radius >= period:
            return 0.0
        for shift in (-period, 0., period):
            lower = max(0., float(height - radius + shift))
            upper = min(period, float(height + radius + shift))
            if upper > lower:
                intervals.append((lower, upper))
    merged = []
    for lower, upper in sorted(intervals):
        if merged and lower <= merged[-1][1] + 1e-12:
            merged[-1][1] = max(merged[-1][1], upper)
        else:
            merged.append([lower, upper])
    gaps = [right[0] - left[1] for left, right in zip(merged, merged[1:])]
    gaps.append(merged[0][0] + period - merged[-1][1])
    return max(0., float(max(gaps)))


def _layer_centers(heights, period, tolerance=.35):
    """Cluster corrugated atomic planes across the periodic boundary."""
    ordered = np.sort(np.mod(heights, period))
    cyclic_gaps = np.diff(np.r_[ordered, ordered[0] + period])
    cut = (int(np.argmax(cyclic_gaps)) + 1) % len(ordered)
    sequence = np.r_[ordered[cut:], ordered[:cut] + period]
    groups = [[float(sequence[0])]]
    for value in sequence[1:]:
        if value - groups[-1][-1] <= tolerance:
            groups[-1].append(float(value))
        else:
            groups.append([float(value)])
    return np.sort(np.mod([np.mean(group) for group in groups], period))


def inspect_surface(slab, *, mode="slab"):
    """Diagnose the a×b normal and require external planar vacuum by default.

    ``manual`` explicitly permits a narrow/ambiguous/no-planar-vacuum input;
    it does not add a bulk-surface cutter or general pore-search algorithm.
    The unwrapped atom-centre span and covalent-envelope clearance are both
    reported, so an interlayer separation is not mislabeled as vacuum.
    """
    if mode not in {"slab", "manual", "particle"}:
        raise ValueError("geometry_mode 必须为 slab / manual / particle。")
    boundaries = boundary_conditions(slab)
    if mode != "particle" and not boundaries["periodic_generation_supported"]:
        raise ValueError("slab 模式需要 a、b 周期基底；独立非周期颗粒请显式选择 geometry_mode=particle，一维基底尚未支持。")
    matrix = np.asarray(slab.lattice.matrix, dtype=float)
    if (not len(slab) or not slab.is_ordered or not np.isfinite(matrix).all()
            or abs(np.linalg.det(matrix)) < 1e-10 or not np.isfinite(slab.cart_coords).all()):
        raise ValueError("基底预检需要非空、有序、有限坐标与有效晶胞。")
    from .screening import check_substrate_distances
    check_substrate_distances(slab)
    if mode == "particle":
        return {"version": "finite-particle-preflight-1", "mode": mode, "status": "nonperiodic_particle",
                "effective_pbc": [False, False, False], "input_pbc": list(slab.lattice.pbc),
                "external_accessibility": "finite_straight_probe_paths;not_complete_pore_connectivity",
                "warnings": [], "vasp_export_pbc": [True, True, True]}
    normal, _ = surface_frame(slab)
    period = abs(float(matrix[2] @ normal))
    heights = np.mod(slab.cart_coords @ normal, period)
    layers = _layer_centers(heights, period)
    layer_gaps = np.diff(np.r_[layers, layers[0] + period])
    largest_gap = float(np.max(layer_gaps))
    characteristic_gap = (float(np.median(np.delete(layer_gaps, int(np.argmax(layer_gaps)))))
                          if len(layer_gaps) > 1 else None)
    gap_ratio = (largest_gap / characteristic_gap
                 if characteristic_gap is not None and characteristic_gap > 1e-8 else None)
    radii = np.array([covalent_radii[atomic_numbers[site.specie.symbol]] for site in slab])
    free_gap = _largest_free_gap(heights, radii, period)
    has_open_clearance = free_gap > 1e-6
    dominant = (gap_ratio is None and largest_gap >= _MINIMUM_EXTERNAL_GAP_ANGSTROM)
    if gap_ratio is not None:
        dominant = gap_ratio >= _REQUIRED_GAP_RATIO
    has_external_plane = (has_open_clearance and dominant
                          and largest_gap >= _MINIMUM_EXTERNAL_GAP_ANGSTROM)
    if not has_open_clearance:
        status = "no_planar_vacuum"
    elif not dominant:
        status = "periodic_layer_gap_ambiguous"
    elif free_gap < _NARROW_GAP_ANGSTROM:
        status = "narrow_planar_vacuum"
    else:
        status = "planar_vacuum_found"
    report = {
        "version": PREFLIGHT_VERSION, "mode": mode, "status": status,
        "normal": normal.tolist(), "normal_definition": "a_cross_b_oriented_toward_c",
        "projected_cell_height_angstrom": period,
        "largest_periodic_center_gap_angstrom": largest_gap,
        "slab_center_span_angstrom": max(0., period - largest_gap),
        "plane_count": int(len(layers)),
        "characteristic_interplane_spacing_angstrom": characteristic_gap,
        "largest_to_characteristic_gap_ratio": gap_ratio,
        "largest_covalent_clearance_angstrom": free_gap,
        "radius_source": "ASE covalent_radii", "radius_multiplier": 1.0,
        "vacuum_heuristic": {"minimum_external_gap_angstrom": _MINIMUM_EXTERNAL_GAP_ANGSTROM,
                             "minimum_dominance_ratio": _REQUIRED_GAP_RATIO,
                             "plane_grouping_tolerance_angstrom": .35},
        "narrow_gap_label_threshold_angstrom": _NARROW_GAP_ANGSTROM,
        "external_accessibility": "planar_free_gap_only; pore connectivity and probe passage not evaluated",
        "user_override": mode == "manual", "warnings": [],
    }
    if not has_open_clearance:
        report["warnings"].append("no_external_plane_outside_covalent_envelopes")
    elif not dominant:
        report["warnings"].append("largest_gap_not_distinguished_from_periodic_layer_spacing")
    elif status == "narrow_planar_vacuum":
        report["warnings"].append("narrow_vacuum_check_periodic_adsorbate_contacts")
    if mode == "slab" and not has_external_plane:
        raise ValueError(
            "基底预检无法确认沿 a×b 法向存在外部平面真空："
            f"投影周期高度 {period:.4f} Å，最大原子中心空隙 {largest_gap:.4f} Å，"
            f"特征层间距 {characteristic_gap if characteristic_gap is not None else '未知'} Å，"
            f"最大空隙/特征层间距比 {gap_ratio if gap_ratio is not None else '单层'}，"
            f"共价半径包络外净空 {free_gap:.4f} Å。"
            "该结构可能是无真空体相，请先切面并构造真空层；"
            "若已核实为窄真空、层状或其他特殊几何，可显式选择 geometry_mode=manual"
            "（CLI: --geometry-mode manual）继续，并保留本预检依据。"
        )
    return report


def preflight_text(report):
    if report["mode"] == "particle":
        return "基底预检：独立颗粒；三维非周期搜索，候选导出时另行检查周期副本碰撞。"
    return (f"基底预检：{report['status']}；法向周期高度="
            f"{report['projected_cell_height_angstrom']:.4f} Å；最大中心空隙="
            f"{report['largest_periodic_center_gap_angstrom']:.4f} Å；原子中心厚度="
            f"{report['slab_center_span_angstrom']:.4f} Å；特征层间距="
            f"{report['characteristic_interplane_spacing_angstrom'] if report['characteristic_interplane_spacing_angstrom'] is not None else '未知'} Å；"
            f"间隙比={report['largest_to_characteristic_gap_ratio'] if report['largest_to_characteristic_gap_ratio'] is not None else '单层'}；"
            f"共价包络外净空="
            f"{report['largest_covalent_clearance_angstrom']:.4f} Å；模式={report['mode']}。")
