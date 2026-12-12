"""Finite adsorption pose sampling and fixed-surface geometry checks."""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from pymatgen.core import Lattice
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.optimize import linear_sum_assignment
from .contact_distances import resolve_distance_policy

EXACT_SUBSTRATE_TOLERANCE = 1e-5
APPROXIMATE_SUBSTRATE_TOLERANCE = .06


class GeometryLattice(Lattice):
    """Distance/image kernels honoring the declared axes on every pymatgen build.

    Some installed pymatgen shortest-vector kernels assume three periodic axes
    despite Lattice.pbc. Use ASE's reduced-cell MIC for partial/no periodicity;
    sphere queries pass the mask explicitly to the compiled neighbor kernel.
    """
    def get_all_distances(self, frac_coords1, frac_coords2):
        if all(self.pbc):
            return super().get_all_distances(frac_coords1, frac_coords2)
        from ase.geometry import find_mic
        first, second = np.atleast_2d(frac_coords1), np.atleast_2d(frac_coords2)
        delta = (second[None, :, :]-first[:, None, :]) @ self.matrix
        _, lengths = find_mic(delta.reshape(-1, 3), self.matrix, pbc=self.pbc)
        return lengths.reshape(len(first), len(second))

    def get_distance_and_image(self, frac_coords1, frac_coords2, jimage=None):
        if all(self.pbc) or jimage is not None:
            return super().get_distance_and_image(frac_coords1, frac_coords2, jimage)
        from ase.geometry import find_mic
        delta = np.asarray(frac_coords2)-frac_coords1
        vector, length = find_mic(delta @ self.matrix, self.matrix, pbc=self.pbc)
        image = np.rint(self.get_fractional_coords(vector)-delta).astype(int)
        return float(length), image

    def get_points_in_sphere(self, frac_points, center, r, zip_results=True):
        from pymatgen.optimization.neighbors import find_points_in_spheres
        fractions = np.asarray(frac_points, dtype=float)
        _, indices, images, distances = find_points_in_spheres(
            all_coords=np.ascontiguousarray(fractions @ self.matrix),
            center_coords=np.ascontiguousarray(np.asarray(center, dtype=float).reshape(1, 3)),
            r=float(r), pbc=np.ascontiguousarray(self.pbc, dtype=np.int64),
            lattice=np.ascontiguousarray(self.matrix), tol=1e-8)
        values = (fractions[indices]+images, distances, indices, images.astype(int))
        return list(zip(*values, strict=True)) if zip_results else values

CONFORMER_POLICIES = {"auto_ensemble": "按柔性分配（保留参考）", "reference_only": "仅参考结构",
                      "reference_ensemble": "参考结构＋构象集合", "resample": "重新生成构象集合"}

SEARCH_STRATEGIES = {"stratified": "稳定分层采样", "adaptive": "渐进自适应采样（实验）"}
NOVELTY_POLICIES = {"retention": "保留产出", "structural": "结构分级（实验）"}
NOVELTY_ARCHIVES = {"bounded": "原固定档案", "stratified": "接触分层替换（实验）"}
LOCAL_SEARCH_POLICIES = {"fixed": "固定尺度邻域", "multiscale": "多尺度与子候选递进（实验）"}
DIRECTION_BUDGET_POLICIES = {"individual": "逐方向预算", "regions_v1": "方向区域共享预算（实验）"}


def normalize_experiment_choices(values):
    result = {}
    for field, choices in (("novelty_policy", NOVELTY_POLICIES), ("novelty_archive", NOVELTY_ARCHIVES),
                           ("local_search_policy", LOCAL_SEARCH_POLICIES),
                           ("direction_budget_policy", DIRECTION_BUDGET_POLICIES)):
        if field not in values:
            continue
        value = values[field]
        if not isinstance(value, str):
            raise ValueError(f"{field} 必须为明确的选项名称。")
        value = {label: key for key, label in choices.items()}.get(value, value)
        if value not in choices:
            raise ValueError(f"{field} 参数不支持。")
        result[field] = value
    return result


def resolve_search_strategy(values=None):
    """Resolve the current sampling algorithm independently of the interface."""
    values = dict(values or {})
    values.update(values.get("options") or {})
    value = values.get("search_strategy", "stratified")
    if not isinstance(value, str):
        raise ValueError("search_strategy 必须为 stratified 或 adaptive。")
    value = {label: key for key, label in SEARCH_STRATEGIES.items()}.get(value, value)
    if value not in SEARCH_STRATEGIES:
        raise ValueError("search_strategy 必须为 stratified 或 adaptive。")
    return value


@dataclass
class SamplingOptions:
    pipeline: str = "periodic_contact_v3"
    conformers: int = 64
    conformer_rmsd: float = 0.25
    energy_window: float = 20.0
    anchors: str = "heavy"
    azimuths: tuple = (0.0, 90.0, 180.0, 270.0)
    tilts: tuple = (0.0, 45.0, 90.0, 135.0, 180.0)
    rolls: tuple = (0.0, 90.0, 180.0, 270.0)
    dedup_tol: float = 0.002
    similarity_tol: float = 0.0
    collision_scale: float = 0.65
    max_candidates: int = 200000
    distance_scales: tuple = (0.85, 1.0, 1.15)
    distance_policy: str = "auto"
    free_orientations: int = 4
    off_symmetry: int = 2
    max_denticity: int = 2
    budget_per_stratum: int = 24
    energy_prune: bool = False
    surface_side: str = "top"
    geometry_mode: str = "slab"
    molecular_charge: int | None = None
    molecular_multiplicity: int | None = None
    surface_region_indices: tuple = ()
    surface_region_rule: str = "any"
    binding_kinds: tuple = ("single", "chelate_same_center", "cross_center", "pi", "ring", "free")
    required_anchor_indices: tuple = ()
    chemistry_policy: str = "chon"
    joint_torsions: bool = False
    experimental_multidentate: bool = False
    torsion_max_evaluations: int = 80
    workflow_preset: str | None = None
    search_strategy: str = "stratified"
    novelty_policy: str = "retention"
    local_refinement: bool = False
    novelty_archive: str = "bounded"
    local_search_policy: str = "fixed"
    local_max_depth: int = 3
    training_perturbations: bool = False
    perturbation_scales: dict = dataclass_field(default_factory=lambda: {
        "contact": .08, "position": .06, "rotation": .10, "internal": .025})
    fit_evaluation_budget: int | None = None
    conformer_policy: str = "auto_ensemble"
    terminal_hydrogen_rotations: int = 0
    chemical_exploration_fraction: float = 0.
    constrained_internal_samples: int = 0
    site_catalog: str | None = None
    selected_site_ids: tuple = ()
    site_selection_mode: str = "pool"
    site_image_policy: str = "catalog"
    site_combinations: tuple = ()
    site_sampling_policy: str = "all"
    direction_budget_policy: str = "individual"

    @classmethod
    def from_dict(cls, data=None):
        values = dict(data or {})
        unsupported = set(values) - set(cls.__dataclass_fields__)
        if unsupported:
            raise ValueError("不支持的采样参数：" + ", ".join(sorted(unsupported)))
        value = values.get("conformer_policy", cls().conformer_policy)
        if not isinstance(value, str):
            raise ValueError("conformer_policy 必须为明确的参考构象策略。")
        values["conformer_policy"] = {title: key for key, title in CONFORMER_POLICIES.items()}.get(value, value)
        values["distance_policy"] = resolve_distance_policy(values)
        values["search_strategy"] = resolve_search_strategy(values)
        values.update(normalize_experiment_choices(values))
        result = cls(**values)
        if result.direction_budget_policy not in DIRECTION_BUDGET_POLICIES:
            raise ValueError("direction_budget_policy 必须为 individual 或 regions_v1。")
        if result.site_catalog is not None and (not isinstance(result.site_catalog, str) or not result.site_catalog.strip()):
            raise ValueError("site_catalog 必须为位点库路径或留空。")
        if result.site_catalog and result.pipeline != "periodic_contact_v3":
            raise ValueError("位点库复用需要 periodic_contact_v3。")
        if isinstance(result.selected_site_ids, str) or not isinstance(result.selected_site_ids, (tuple, list)) or any(not isinstance(v, str) or not v for v in result.selected_site_ids):
            raise ValueError("selected_site_ids 必须为位点身份列表。")
        result.selected_site_ids = tuple(dict.fromkeys(result.selected_site_ids))
        if result.selected_site_ids and not result.site_catalog:
            raise ValueError("选择位点需要匹配的 site_catalog。")
        if result.site_selection_mode not in {"reference", "pool", "combination"}:
            raise ValueError("site_selection_mode 必须为 reference / pool / combination。")
        if result.site_image_policy not in ("catalog", "nearest"):
            raise ValueError("site_image_policy 必须为 catalog 或 nearest。")
        if result.site_image_policy == "nearest":
            if result.site_selection_mode == "reference" or not 2 <= len(result.selected_site_ids) <= 3:
                raise ValueError("最近像需要在限定结合中心池或指定多齿组合中选择 2–3 个位点。")
            if result.geometry_mode == "particle":
                raise ValueError("独立颗粒没有周期最近像，请使用位点库原像。")
        if isinstance(result.site_combinations, str) or not isinstance(result.site_combinations, (tuple, list)):
            raise ValueError("site_combinations 必须为位点组合列表。")
        if any(not isinstance(group, (tuple, list)) or not 2 <= len(group) <= 3
               or any(not isinstance(v, str) or not v for v in group)
               or len(set(group)) != len(group) for group in result.site_combinations):
            raise ValueError("site_combinations 需要 2–3 个不同位点身份组成的列表。")
        result.site_combinations = tuple(tuple(group) for group in result.site_combinations)
        if result.site_selection_mode == "combination" and (not result.selected_site_ids or not result.site_combinations):
            raise ValueError("指定组合需要位点库、已选位点和明确的多齿组合。")
        if result.site_combinations and result.site_selection_mode != "combination":
            raise ValueError("指定多齿组合需要 site_selection_mode=combination，请核对位点库设置。")
        if any(not set(group).issubset(result.selected_site_ids) for group in result.site_combinations):
            raise ValueError("指定多齿组合中有位点不属于已选位点，请核对位点库设置。")
        if result.site_sampling_policy not in {"all", "representative_first_v1", "depth_v1"}:
            raise ValueError("site_sampling_policy 必须为 all、representative_first_v1 或 depth_v1。")
        if (isinstance(result.constrained_internal_samples, bool) or not isinstance(result.constrained_internal_samples, int)
                or not 0 <= result.constrained_internal_samples <= 8):
            raise ValueError("constrained_internal_samples 必须为 0–8 的整数。")
        fraction = result.chemical_exploration_fraction
        if isinstance(fraction, bool) or not isinstance(fraction, (float, int)) or not np.isfinite(fraction) or not 0 <= fraction <= .25:
            raise ValueError("chemical_exploration_fraction 必须为 0–0.25 的比例。")
        if fraction and result.search_strategy != "adaptive":
            raise ValueError("有限化学规则探索需要 search_strategy=adaptive。")
        if result.conformer_policy not in CONFORMER_POLICIES:
            raise ValueError("conformer_policy 必须为有效的参考构象策略。")
        if (isinstance(result.terminal_hydrogen_rotations, bool) or not isinstance(result.terminal_hydrogen_rotations, int)
                or result.terminal_hydrogen_rotations not in {0, 2, 3, 4, 6}):
            raise ValueError("terminal_hydrogen_rotations 必须为 0、2、3、4 或 6。")
        if not isinstance(result.training_perturbations, bool):
            raise ValueError("training_perturbations 必须为布尔值。")
        scales = cls().perturbation_scales
        if not isinstance(result.perturbation_scales, dict) or set(result.perturbation_scales) - set(scales):
            raise ValueError("未知的非平衡扰动幅度。")
        result.perturbation_scales = {**scales, **result.perturbation_scales}
        for key, value in result.perturbation_scales.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= .25:
                raise ValueError(f"扰动 {key} 必须为 0–0.25 的有限比例。")
        limit = result.fit_evaluation_budget
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise ValueError("fit_evaluation_budget 必须为非负整数或留空。")
        if not isinstance(result.novelty_policy, str) or result.novelty_policy not in {"retention", "structural"}:
            raise ValueError("novelty_policy 必须为 retention 或 structural。")
        if not isinstance(result.local_refinement, bool):
            raise ValueError("local_refinement 必须为布尔值。")
        if (result.novelty_policy != "retention" or result.local_refinement) and result.search_strategy != "adaptive":
            raise ValueError("结构新颖性和局部采样需要 search_strategy=adaptive。")
        if result.local_refinement and result.novelty_policy != "structural":
            raise ValueError("局部采样需要 novelty_policy=structural。")
        for name, choices in (("novelty_archive", NOVELTY_ARCHIVES), ("local_search_policy", LOCAL_SEARCH_POLICIES)):
            if not isinstance(getattr(result, name), str) or getattr(result, name) not in choices:
                raise ValueError(f"{name} 参数不支持。")
        if result.novelty_archive != "bounded" and result.novelty_policy != "structural":
            raise ValueError("分层档案需要 novelty_policy=structural。")
        if result.local_search_policy != "fixed" and not result.local_refinement:
            raise ValueError("多尺度局部搜索需要启用 local_refinement。")
        if (isinstance(result.local_max_depth, bool) or not isinstance(result.local_max_depth, int)
                or not 1 <= result.local_max_depth <= 4):
            raise ValueError("local_max_depth 必须为 1–4 的整数。")
        if result.distance_policy != "auto":
            raise ValueError("distance_policy 必须为 auto。")
        if result.workflow_preset is not None and (not isinstance(result.workflow_preset, str) or not result.workflow_preset.strip()):
            raise ValueError("workflow_preset 必须为非空版本名称，或留空。")
        for name in ("joint_torsions", "experimental_multidentate"):
            if not isinstance(getattr(result, name), bool):
                raise ValueError(f"{name} 必须为布尔值。")
        if result.chemistry_policy not in {"chon", "geometry"}:
            raise ValueError("chemistry_policy 必须为 chon 或 geometry。")
        for name in ("surface_region_indices", "required_anchor_indices"):
            value = getattr(result, name)
            if value is None or value == "":
                value = ()
            if isinstance(value, str):
                value = value.replace("，", ",").replace(";", ",").replace(" ", ",")
                value = [item for item in value.split(",") if item]
            try:
                integers = tuple(int(item) for item in value)
                valid = all(not isinstance(item, bool) and float(item) == integer and integer >= 1
                            for item, integer in zip(value, integers, strict=True))
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{name} 需要从 1 开始的原子整数编号。") from error
            if not valid or len(integers) != len(set(integers)):
                raise ValueError(f"{name} 需要不重复的正整数原子编号。")
            setattr(result, name, integers)
        if result.surface_region_rule not in {"any", "all"}:
            raise ValueError("表面选区规则必须为 any 或 all。")
        kinds = result.binding_kinds
        if isinstance(kinds, str):
            kinds = kinds.replace("，", ",").replace(";", ",").replace(" ", ",")
            kinds = [item for item in kinds.split(",") if item]
        kinds = tuple(dict.fromkeys(kinds))
        known = {"single", "chelate_same_center", "cross_center", "pi", "ring", "free"}
        if result.experimental_multidentate:
            known.add("triple")
        if not kinds or set(kinds) - known:
            raise ValueError("结合方式需要至少选择一种 single / chelate_same_center / cross_center / pi / ring / free。")
        result.binding_kinds = kinds
        for name in ("molecular_charge", "molecular_multiplicity"):
            value = getattr(result, name)
            if value is not None:
                if isinstance(value, bool) or not np.isfinite(float(value)) or int(value) != float(value):
                    raise ValueError(f"{name} 必须是整数或留空。")
                if name == "molecular_multiplicity" and int(value) < 1:
                    raise ValueError("分子多重度必须为正整数。")
                setattr(result, name, int(value))
        for field in ("azimuths", "tilts", "rolls", "distance_scales"):
            value = getattr(result, field)
            if isinstance(value, str):
                value = value.replace("，", ",").replace(";", ",").replace(" ", ",")
                value = [x for x in value.split(",") if x]
            numbers = tuple(float(x) for x in value)
            if not numbers or not np.all(np.isfinite(numbers)):
                raise ValueError(f"{field} 需要至少一个有限数值。")
            if field == "distance_scales" and min(numbers) <= 0:
                raise ValueError(f"{field} 必须全部大于 0。")
            if field == "tilts" and (min(numbers) < 0 or max(numbers) > 180):
                raise ValueError("倾角范围为 0–180°。")
            if field != "distance_scales":
                numbers = tuple(x % 360 for x in numbers)
            setattr(result, field, tuple(dict.fromkeys(numbers)))
        for name in ("conformers", "max_candidates", "budget_per_stratum", "max_denticity", "torsion_max_evaluations"):
            value = getattr(result, name)
            if not np.isfinite(float(value)) or int(value) != float(value) or int(value) < 1:
                raise ValueError(f"{name} 必须是正整数。")
            setattr(result, name, int(value))
        for name in ("free_orientations", "off_symmetry"):
            value = getattr(result, name)
            if not np.isfinite(float(value)) or int(value) != float(value) or int(value) < 0:
                raise ValueError(f"{name} 必须是非负整数。")
            setattr(result, name, int(value))
        if result.max_denticity > (3 if result.experimental_multidentate else 2):
            raise ValueError("当前多齿约束摆放支持 1–2 个锚点；环面/π 模式单独采样。")
        if result.torsion_max_evaluations > 500:
            raise ValueError("torsion_max_evaluations 不得超过 500。")
        if len(result.required_anchor_indices) > result.max_denticity:
            raise ValueError("必需同时结合的锚点数超过当前最大结合齿数。")
        if result.pipeline != "periodic_contact_v3":
            raise ValueError("未知候选生成算法。")
        if result.surface_side not in ("top", "bottom", "both"):
            raise ValueError("吸附面必须为 top / bottom / both。")
        if result.geometry_mode not in ("slab", "manual", "particle"):
            raise ValueError("基底适用模式必须为 slab / manual / particle。")
        for name in ("conformer_rmsd", "dedup_tol", "collision_scale", "energy_window", "similarity_tol"):
            value = float(getattr(result, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} 必须是非负有限数。")
            if name in ("conformer_rmsd", "dedup_tol", "collision_scale") and value == 0:
                raise ValueError(f"{name} 必须大于 0。")
            setattr(result, name, value)
        if result.collision_scale > 1:
            raise ValueError("碰撞半径系数范围为 (0, 1]。")
        return result


def boundary_conditions(slab):
    """Explicitly separate geometric a/b search from calculator/image checks."""
    actual = tuple(bool(value) for value in slab.lattice.pbc)
    search = (actual[0], actual[1], False)
    return {"version": "substrate-boundaries-1", "input_pbc": list(actual),
            "geometry_search_pbc": list(search), "equivalence_pbc": list(search),
            "collision_pbc": list(actual), "calculator_pbc": list(actual),
            "vasp_export_pbc": [True, True, True],
            "periodic_generation_supported": actual[0] and actual[1],
            "particle_generation_supported": not any(actual),
            "scope": "a_b_periodic_slab" if any(actual) else "finite_nonperiodic_particle"}


def surface_frame(slab):
    a, b, c = slab.lattice.matrix
    normal = np.cross(a, b)
    norm = np.linalg.norm(normal)
    if norm < 1e-10:
        raise ValueError("基底晶胞 a、b 向量不能共线。")
    normal = normal / norm
    if np.dot(normal, c) < 0:
        normal = -normal
    tangent = a / np.linalg.norm(a)
    return normal, np.column_stack((tangent, np.cross(normal, tangent), normal))


def unwrap_slab(slab):
    """Put a slab split across c into one contiguous slab, retaining properties."""
    if not slab.is_ordered or len(slab) < 1:
        raise ValueError("POSCAR 必须是包含有序原子的基底。")
    if not slab.lattice.pbc[2]:
        return slab.copy()
    z = np.mod(slab.frac_coords[:, 2], 1.0)
    ordered = np.sort(z)
    gaps = np.diff(np.r_[ordered, ordered[0] + 1])
    cut = ordered[(int(np.argmax(gaps)) + 1) % len(ordered)]
    new_z = np.where(z < cut - 1e-9, z + 1, z)
    result = slab.copy()
    delta = new_z - slab.frac_coords[:, 2]
    for index, amount in enumerate(delta):
        if abs(amount) > 1e-9:
            result.translate_sites([index], [0, 0, amount], frac_coords=True, to_unit_cell=False)
    return result


def select_anchors(molecule, selection):
    symbols = [site.specie.symbol for site in molecule]
    if selection == "heavy":
        result = [i for i, symbol in enumerate(symbols) if symbol != "H"]
        return result or list(range(len(molecule)))
    if selection == "all":
        return list(range(len(molecule)))
    try:
        if isinstance(selection, str):
            selection = selection.replace("，", ",").replace(" ", ",").split(",")
        result = list(dict.fromkeys(int(value) - 1 for value in selection if str(value)))
    except (ValueError, TypeError) as exc:
        raise ValueError("结合原子请填 heavy、all 或从 1 开始的索引（如 1,3）。") from exc
    if not result or min(result) < 0 or max(result) >= len(molecule):
        raise ValueError(f"结合原子索引必须介于 1 和 {len(molecule)}。")
    return result


def _rz(angle):
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def orient_coordinates(molecule, anchor, frame, azimuth, tilt, roll):
    """Orient an anchor-to-molecular-centroid axis at a specified surface angle.

    For symmetric centroids the farthest atom defines the axis. The full
    azimuth/tilt/roll grid rotates all three degrees of freedom, including H.
    """
    centered = molecule.cart_coords - molecule[anchor].coords
    heavy = [i for i, s in enumerate(molecule) if s.specie.symbol != "H" and i != anchor]
    indices = heavy or [i for i in range(len(molecule)) if i != anchor]
    if not indices:
        return centered
    axis = centered[indices].mean(axis=0)
    if np.linalg.norm(axis) < 1e-7:
        axis = centered[np.argmax(np.linalg.norm(centered, axis=1))]
    if np.linalg.norm(axis) < 1e-7:
        raise ValueError("分子坐标塌缩，无法定义朝向。")
    z = axis / np.linalg.norm(axis)
    reference = np.eye(3)[np.argmin(np.abs(z))]
    x = reference - np.dot(reference, z) * z
    x = x / np.linalg.norm(x)
    source_frame = np.column_stack((x, np.cross(z, x), z))
    theta = np.deg2rad(tilt)
    ry = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0],
                   [-np.sin(theta), 0, np.cos(theta)]])
    rotation = frame @ _rz(azimuth) @ ry @ _rz(roll)
    return (centered @ source_frame) @ rotation.T


def _radii(species):
    return np.array([covalent_radii[atomic_numbers[str(symbol)]] for symbol in species])


def _assignment_displacement(lattice, first, second, groups, tolerance):
    maximum = 0.0
    for indices in groups:
        costs = lattice.get_all_distances(lattice.get_fractional_coords(first[indices]),
                                          lattice.get_fractional_coords(second[indices]))
        # Prefer feasible assignments, then minimize distance among them.
        penalty = (costs > tolerance + 1e-8).astype(float) * (len(indices) + 1)
        rows, cols = linear_sum_assignment(penalty + costs / (costs.max() + 1))
        value = float(np.max(costs[rows, cols]))
        if value > tolerance + 1e-8:
            return None
        maximum = max(maximum, value)
    return maximum


def _constraint_projectors(slab):
    """Cartesian projectors onto free fractional-coordinate directions.

    VASP's selective-dynamics flags refer to lattice directions, even when the
    POSCAR coordinates are Cartesian. Identical flags on matched sites are
    insufficient if a symmetry rotates their free subspace into a frozen one.
    """
    projectors = []
    masks = slab.site_properties.get("selective_dynamics", [])
    for flags in masks:
        if flags is None:
            flags = [True, True, True]
        mask = np.asarray(flags, dtype=bool)
        if mask.shape != (3,):
            raise ValueError("Selective dynamics 必须为每个原子的三个方向标志。")
        axes = slab.lattice.matrix[mask]
        if not len(axes):
            projector = np.zeros((3, 3))
        else:
            basis, _ = np.linalg.qr(axes.T, mode="reduced")
            projector = basis @ basis.T
        if not any(np.allclose(projector, other, atol=1e-8) for other in projectors):
            projectors.append(projector)
    return projectors


class SubstrateSymmetry:
    """Verified fixed-substrate operations with explicit atom/image mappings."""
    def __init__(self, slab, *, slab_tolerance=None, proposal_tolerance=None):
        self.slab = slab
        self.slab_tolerance = EXACT_SUBSTRATE_TOLERANCE if slab_tolerance is None else float(slab_tolerance)
        if not np.isfinite(self.slab_tolerance) or self.slab_tolerance <= 0:
            raise ValueError("表面近似对称容差必须大于0且有限。")
        self.normal, _ = surface_frame(slab)
        self.boundaries = boundary_conditions(slab)
        self.lattice = GeometryLattice(slab.lattice.matrix, pbc=tuple(self.boundaries["equivalence_pbc"]))
        constraint_projectors = _constraint_projectors(slab)
        labels = []
        for site in slab:
            props = {k: v for k, v in site.properties.items() if k != "surface_properties"}
            labels.append((str(site.specie), repr(sorted(props.items()))))
        slab_groups = [[i for i, label in enumerate(labels) if label == value]
                       for value in sorted(set(labels))]
        try:
            if not any(self.lattice.pbc):
                from pymatgen.core import Molecule
                from pymatgen.symmetry.analyzer import PointGroupAnalyzer
                from pymatgen.core.operations import SymmOp
                center = slab.cart_coords.mean(axis=0)
                molecule = Molecule(slab.species, slab.cart_coords-center)
                point_operations = PointGroupAnalyzer(molecule, tolerance=self.slab_tolerance).get_symmetry_operations()
                operations = [SymmOp.from_rotation_and_translation(op.rotation_matrix, center-center @ op.rotation_matrix.T)
                              for op in point_operations]
            else:
                operations = SpacegroupAnalyzer(
                    slab, symprec=proposal_tolerance if proposal_tolerance is not None else
                    self.slab_tolerance
                ).get_symmetry_operations(cartesian=True)
        except (ValueError, TypeError, RuntimeError):
            operations = []
        self.operations = [(np.eye(3), np.zeros(3))]
        self.operation_residuals = [0.0]
        self.atom_mappings = [{"indices": list(range(len(slab))), "images": [[0, 0, 0] for _ in slab]}]
        for operation in operations:
            rotation, translation = operation.rotation_matrix, operation.translation_vector
            if any(self.lattice.pbc) and not np.allclose(rotation @ self.normal, self.normal, atol=1e-5):
                continue
            if any(not np.allclose(rotation @ projector @ rotation.T, projector, atol=1e-5)
                   for projector in constraint_projectors):
                continue
            transformed = slab.cart_coords @ rotation.T + translation
            displacement = _assignment_displacement(
                self.lattice, transformed, slab.cart_coords, slab_groups, self.slab_tolerance
            )
            if displacement is not None:
                if not any(np.allclose(rotation, r) and np.allclose(translation, t)
                           for r, t in self.operations):
                    self.operations.append((rotation, translation))
                    self.operation_residuals.append(displacement)
                    indices, images = np.empty(len(slab), dtype=int), np.zeros((len(slab), 3), dtype=int)
                    for group in slab_groups:
                        costs = self.lattice.get_all_distances(
                            self.lattice.get_fractional_coords(transformed[group]), slab.frac_coords[group])
                        penalty = (costs > self.slab_tolerance + 1e-8).astype(float) * (len(group) + 1)
                        rows, columns = linear_sum_assignment(penalty + costs / (costs.max() + 1))
                        for row, column in zip(rows, columns, strict=True):
                            source, target = group[row], group[column]
                            indices[source] = target
                            _, images[source] = self.lattice.get_distance_and_image(
                                slab.frac_coords[target], self.lattice.get_fractional_coords(transformed[source]))
                    self.atom_mappings.append({"indices": indices.tolist(), "images": images.tolist()})

    def as_dict(self):
        return {"version": "verified-substrate-operations-1", "tolerance_A": self.slab_tolerance,
                "operations": [{"rotation": rotation.tolist(), "translation_A": translation.tolist(),
                                "mapping": mapping}
                               for (rotation, translation), mapping in zip(self.operations, self.atom_mappings, strict=True)]}

    @classmethod
    def from_dict(cls, slab, record):
        """Verify persisted operations against actual atoms, without proposing new ones."""
        if record.get("version") != "verified-substrate-operations-1":
            raise ValueError("基底对称操作缓存版本不支持。")
        obj = cls.__new__(cls)
        obj.slab, obj.slab_tolerance = slab, float(record["tolerance_A"])
        if not np.isfinite(obj.slab_tolerance) or obj.slab_tolerance <= 0:
            raise ValueError("基底对称操作容差无效。")
        obj.normal, _ = surface_frame(slab)
        obj.boundaries = boundary_conditions(slab)
        obj.lattice = GeometryLattice(slab.lattice.matrix, pbc=tuple(obj.boundaries["equivalence_pbc"]))
        projectors = _constraint_projectors(slab)
        labels = [(str(site.specie), repr(sorted((k, v) for k, v in site.properties.items()
                                               if k != "surface_properties"))) for site in slab]
        obj.operations, obj.operation_residuals, obj.atom_mappings = [], [], []
        for operation in record["operations"]:
            rotation = np.asarray(operation["rotation"], dtype=float)
            translation = np.asarray(operation["translation_A"], dtype=float)
            mapping = operation["mapping"]
            indices, images = np.asarray(mapping["indices"]), np.asarray(mapping["images"])
            if (rotation.shape != (3, 3) or translation.shape != (3,) or not np.isfinite(rotation).all()
                    or not np.isfinite(translation).all() or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
                    or (any(obj.lattice.pbc) and not np.allclose(rotation @ obj.normal, obj.normal, atol=1e-5))
                    or indices.shape != (len(slab),) or indices.dtype.kind not in "iu"
                    or sorted(indices.tolist()) != list(range(len(slab)))
                    or images.shape != (len(slab), 3) or images.dtype.kind not in "iu"
                    or np.any(images[:, np.logical_not(obj.lattice.pbc)])):
                raise ValueError("基底对称操作或周期映射无效。")
            lattice_rotation = slab.lattice.matrix @ rotation.T @ np.linalg.inv(slab.lattice.matrix)
            if ((any(obj.lattice.pbc) and not np.allclose(lattice_rotation, np.rint(lattice_rotation), atol=1e-5))
                    or any(labels[i] != labels[j] for i, j in enumerate(indices))
                    or any(not np.allclose(rotation @ p @ rotation.T, p, atol=1e-5) for p in projectors)):
                raise ValueError("基底对称操作不保持晶格、元素、属性或固定约束。")
            delta = slab.cart_coords @ rotation.T + translation + images @ slab.lattice.matrix - slab.cart_coords[indices]
            residual = float(np.linalg.norm(delta, axis=1).max())
            if residual > obj.slab_tolerance + 1e-8:
                raise ValueError("基底对称操作残差超出当前容差。")
            obj.operations.append((rotation, translation))
            obj.operation_residuals.append(residual)
            obj.atom_mappings.append({"indices": indices.tolist(), "images": images.tolist()})
        if not obj.operations or not any(np.allclose(r, np.eye(3)) and np.allclose(t, 0) for r, t in obj.operations):
            raise ValueError("基底对称操作缓存缺少恒等操作。")
        return obj


class SurfaceDeduplicator:
    """Match adsorbates only under verified, top-preserving slab symmetries."""
    def __init__(self, slab, species, tolerance=.15, *, slab_tolerance=None, substrate_symmetry=None):
        symmetry = substrate_symmetry or SubstrateSymmetry(slab, slab_tolerance=slab_tolerance)
        self.slab, self.tolerance = slab, float(tolerance)
        self.substrate_symmetry = symmetry
        self.slab_tolerance = symmetry.slab_tolerance
        self.normal, self.lattice = symmetry.normal, symmetry.lattice
        self.operations, self.operation_residuals = symmetry.operations, symmetry.operation_residuals
        self.groups = [np.flatnonzero(np.array(species) == symbol) for symbol in sorted(set(species))]
        self.last_match = None
        self.coords, self.fingerprints = [], []

    def _fingerprint(self, coords):
        # Distances are invariant for exact slab symmetries; permitted slab
        # mapping residuals require an extra margin in the prefilter below.
        distances = self.lattice.get_all_distances(
            self.lattice.get_fractional_coords(coords), self.slab.frac_coords)
        parts = []
        for indices in self.groups:
            parts.append(np.sort(coords[indices] @ self.normal) if any(self.lattice.pbc) else
                         np.sort(np.linalg.norm(coords[indices]-self.slab.cart_coords.mean(axis=0), axis=1)))
            parts.append(np.sort(distances[indices].ravel()))
        return np.concatenate(parts)

    def is_duplicate(self, coords):
        coords = np.asarray(coords, dtype=float)
        self.last_match = None
        fingerprint = self._fingerprint(coords)
        if self.fingerprints:
            near = np.flatnonzero(np.max(np.abs(np.array(self.fingerprints) - fingerprint), axis=1)
                                  <= self.tolerance + self.slab_tolerance + 1e-7)
            for index in near:
                other = self.coords[index]
                for operation_index, (rotation, translation) in enumerate(self.operations):
                    transformed = coords @ rotation.T + translation
                    displacement = _assignment_displacement(
                        self.lattice, transformed, other, self.groups, self.tolerance)
                    if displacement is not None:
                        self.last_match = {
                            "index": int(index), "max_displacement": displacement,
                            "slab_displacement": self.operation_residuals[operation_index],
                            "operation_index": operation_index,
                        }
                        return True
        self.coords.append(coords.copy())
        self.fingerprints.append(fingerprint)
        return False
