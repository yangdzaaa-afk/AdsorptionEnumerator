"""Versioned periodic-contact geometry pipeline, independent of any LLM."""

from __future__ import annotations

from collections import Counter, deque, OrderedDict
from contextlib import ExitStack
import csv
import heapq
from dataclasses import asdict
from datetime import datetime, timezone
import json
import time
from pathlib import Path

import numpy as np
from pymatgen.core import Structure, Lattice

from adsorption_support.adaptive_sampling import AdaptiveSampler
from adsorption_support.binding import _graph, enumerate_binding_modes, local_contact_poses, LocalSearchFrontier, pose_streams
from adsorption_support.binding import training_contact_poses, surface_internal_poses, TRAINING_PRODUCTION_VERSION
from adsorption_support.contact_distances import policy_metadata
from adsorption_support.chemistry import annotate_surface_sites, apply_chemistry_policy
from adsorption_support.matching import add_surface_donor_modes, add_weak_contact_modes, match_contacts, JOINT_RULES_VERSION
from adsorption_support.conformers import build_conformers
from adsorption_support.coverage_assessment import assess_search, coverage_text, DirectionVisits
from adsorption_support.equivalence import ContactEquivalence, StructuralNovelty, StratifiedStructuralNovelty
from adsorption_support.geometry import surface_frame, unwrap_slab, boundary_conditions
from adsorption_support.reporting import write_reports
from adsorption_support.screening import ContactScreen, EXTREME_OVERLAP_RADIUS_FRACTION, periodic_export_screen
from adsorption_support.identity import MoleculeFileChanged, identity_text, with_identity
from adsorption_support.poscar_writer import CandidatePoscarWriter
from adsorption_support.provenance import file_identity, generation_provenance
from adsorption_support.runtime_budget import current_budget, resource_limited, peak_rss_bytes, FitBudgetExceeded
from adsorption_support.surface_input import inspect_surface, preflight_text
from adsorption_support.input_preflight import read_surface_snapshot
from adsorption_support.workflow import PRESET_VERSION as SCIENTIFIC_DEFAULTS_VERSION


ADAPTIVE_SEARCH_VERSION = "periodic-adaptive-search-1.1"
STRUCTURAL_SEARCH_VERSION = "periodic-adaptive-structural-search-1.0"


def _adaptive_version(sampling):
    if sampling.novelty_archive == "stratified" or sampling.local_search_policy == "multiscale":
        return "periodic-adaptive-structural-search-1.1"
    return STRUCTURAL_SEARCH_VERSION if sampling.novelty_policy == "structural" else ADAPTIVE_SEARCH_VERSION


def _json(value):
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(type(item).__name__)
    return json.dumps(value, ensure_ascii=False, default=convert, allow_nan=False)


def _balance_site_budget(streams, allocations, weights, cap):
    """Trade depth only from environments already funded for a full first pass.

    One grant per stratum remains protected. A site available through multiple
    modes/directions counts once. This is a planning target, not a visit.
    """
    environments = [s.get("environment") for s in streams]
    pools = {}
    balance = Counter()
    for env, stream, n in zip(environments, streams, allocations, strict=True):
        directions = stream.get("physical_directions")
        if not directions:
            return allocations
        pools.setdefault(env, set()).update(site for site, _ in directions)
        balance[env] += n
    balance.subtract({env: len(pool) for env, pool in pools.items()})
    donors = [(-n/weights[i], -i) for i, n in enumerate(allocations)
              if n > 1 and balance[environments[i]] > 0]
    receivers = [(n/weights[i], i) for i, n in enumerate(allocations)
                 if n < cap and balance[environments[i]] < 0]
    heapq.heapify(donors)
    heapq.heapify(receivers)
    while donors and receivers:
        i, j = -donors[0][1], receivers[0][1]
        if balance[environments[i]] <= 0:
            heapq.heappop(donors)
            continue
        if balance[environments[j]] >= 0:
            heapq.heappop(receivers)
            continue
        heapq.heappop(donors)
        heapq.heappop(receivers)
        balance[environments[i]] -= 1
        balance[environments[j]] += 1
        allocations[i] -= 1
        allocations[j] += 1
        if allocations[i] > 1:
            heapq.heappush(donors, (-allocations[i]/weights[i], -i))
        if allocations[j] < cap:
            heapq.heappush(receivers, (allocations[j]/weights[j], j))
    return allocations


def _plan(streams, sampling, *, seed=61453):
    total = min(len(streams) * sampling.budget_per_stratum, sampling.max_candidates)
    if len(streams) > total:
        # Reuse the same chemical/environment hierarchy as adaptive coverage,
        # without its feedback scheduling or opening any pose generators.
        order = AdaptiveSampler(streams, total, sampling.budget_per_stratum, seed=seed)._coverage_order()
        selected = set(order[:total])
        return total, [int(index in selected) for index in range(len(streams))]
    weights = np.asarray([stream.get("budget_weight", 1.) for stream in streams], dtype=float)
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("分层优先级权重必须为有限正数。")
    if len(streams) and not np.all(weights == weights[0]):
        allocations = np.ones(len(streams), dtype=int)
        remaining = total - len(streams)
        while remaining:
            capacity = sampling.budget_per_stratum - allocations
            active = capacity > 0
            fractions = remaining * (weights * active) / np.sum(weights[active])
            grants = np.minimum(capacity, np.floor(fractions).astype(int))
            if not grants.any():
                order = sorted(np.flatnonzero(active), key=lambda i: (-fractions[i], int(i)))
                grants[order[:remaining]] = 1
            allocations += grants
            remaining -= int(grants.sum())
        allocations = allocations.tolist()
    else:
        allocations = [total // len(streams) + (i < total % len(streams))
                       for i in range(len(streams))]
    return total, _balance_site_budget(streams, allocations, weights, sampling.budget_per_stratum)


def prepare_contact_modes(molecule, slab, sites, sampling):
    """Common chemical hypotheses and context for production and bounded audits."""
    surface = annotate_surface_sites(slab, sites)
    modes = enumerate_binding_modes(molecule, sampling.anchors, max_denticity=sampling.max_denticity,
        binding_kinds=sampling.binding_kinds, required_anchor_indices=sampling.required_anchor_indices,
        include_donor_hydrogens=sampling.chemistry_policy == "chon" and sampling.anchors == "heavy")
    modes, chemistry = apply_chemistry_policy(molecule, _graph(molecule), modes, sampling.chemistry_policy,
        exploration_fraction=sampling.chemical_exploration_fraction)
    if sampling.chemistry_policy == "chon":
        modes = add_surface_donor_modes(add_weak_contact_modes(modes, chemistry), chemistry)
        sampling._molecular_analysis, sampling._surface_analysis = chemistry, surface
        sampling._surface_cell = slab.lattice.matrix
    return modes, chemistry, surface


def _redistribute_budget(streams, coverage, per_stratum_cap):
    """Return exhausted streams' unused quota to live streams, without overspend."""
    total = sum(item["allocation"] for item in coverage)
    before = [item["allocation"] for item in coverage]
    for item in coverage:
        if item["generator_exhausted"]:
            item["allocation"] = item["sampled"]
    remaining = total - sum(item["allocation"] for item in coverage)
    while remaining:
        indices = [i for i, item in enumerate(coverage)
                   if not item["generator_exhausted"] and item["allocation"] < per_stratum_cap]
        if not indices:
            break
        weights = np.array([streams[i].get("budget_weight", 1.) for i in indices])
        fractions = remaining * weights / weights.sum()
        grants = np.minimum([per_stratum_cap - coverage[i]["allocation"] for i in indices],
                            np.floor(fractions).astype(int))
        if not grants.any():
            order = sorted(range(len(indices)), key=lambda i: (-fractions[i], indices[i]))
            grants[order[:remaining]] = 1
        for i, grant in zip(indices, grants, strict=True):
            coverage[i]["allocation"] += int(grant)
        remaining -= int(grants.sum())
    return [i for i, item in enumerate(coverage) if item["allocation"] > before[i]]


def _mapped_metrics(metrics, index_map, slab_count):
    """Keep both internal roles and the actual element-grouped POSCAR ids."""
    def mapped(pair):
        if pair is None:
            return None
        return {**pair,
                "molecule_poscar_index": index_map[slab_count + int(pair["molecule_index"])],
                "surface_poscar_index": index_map[int(pair["surface_index"])]}
    result = dict(metrics)
    if pair := metrics.get("closest_self_image"):
        result["closest_self_image"] = {**pair, "poscar_pair": [
            index_map[slab_count + int(i) - 1] for i in pair["atom_pair"]]}
    for key in ("nearest_pair", "nearest_unexpected_pair"):
        if key in result:
            result[key] = mapped(result[key])
    if "additional_close_contacts" in result:
        result["additional_close_contacts"] = [mapped(pair) for pair in result["additional_close_contacts"]]
    return result


def _quaternion_key(orientation):
    value = np.asarray(orientation["quaternion_xyzw"], dtype=float)
    value = value / np.linalg.norm(value)
    # q and -q encode the same proper rotation. Use a stable hemisphere even
    # at w=0, where checking only the scalar component would be ambiguous.
    last_nonzero = next((item for item in value[::-1] if abs(item) > 1e-12), 1.)
    if last_nonzero < 0:
        value = -value
    return tuple(np.round(value, 12))


def _cancelled_preparation(output, source, sampling):
    return _stopped_preparation(output, source, sampling, status="cancelled", reason="cancelled")


def _fit_budget_stopped_preparation(output, source, sampling):
    return _stopped_preparation(output, source, sampling, status="fit_budget_exhausted",
                                reason="fit_evaluation_budget")


def _stopped_preparation(output, source, sampling, *, status, reason):
    run = output / f"stopped_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}"
    run.mkdir(exist_ok=False)
    stats = {"attempted": 0, "sampled": 0, "accepted": 0, "duplicate": 0,
             "similarity": 0, "estimated_total": 0, "status": status}
    report = write_reports(run, [], [], {**source, "stats": stats,
                           "schema_version": "adsorption-enumerator-3.2",
                           "scientific_defaults_version": SCIENTIFIC_DEFAULTS_VERSION,
                           "contact_distance_policy": policy_metadata(sampling.distance_policy),
                           "generation_work": getattr(sampling, "_generation_work", None),
                           "sampling": asdict(sampling), "surface_optimized": False,
                           "adsorption_energy_calculated": False,
                           "stopped_during": "preparation", "stop_reason": reason,
                           "cancelled_during": "preparation" if status == "cancelled" else None,
                           "output_files": []})
    return {**report, "files": [], "plot": None, "output": str(run), "stats": stats}


@resource_limited
def generate_periodic(poscar, adsorbate, output, *, sampling, site_types, repeat,
                      offline, seed, optimize, make_plot, log, cancel_event,
                      progress, resolver, formula, plotter, backend=None, confirmed_molecule_file=None,
                      confirmed_surface_file=None):
    say = log or print
    stage = "读取结构"
    scientific_version = SCIENTIFIC_DEFAULTS_VERSION
    adaptive = sampling.search_strategy == "adaptive"
    training_production = bool(backend is not None and backend.research_goal == "training_data"
                               and sampling.training_perturbations)
    if backend is not None and backend.research_goal == "training_data" and sampling.energy_prune:
        raise ValueError("训练构型生产不使用未经验证的孤立分子能量剪枝；请关闭 energy_prune。")

    def report_stage(name, *, done=0, total=None, counts=None):
        nonlocal stage
        stage = name
        if progress:
            snapshot = dict(counts or {})
            snapshot["stage"] = stage
            if stage == "写出结构":
                snapshot["stage_detail"] = "候选按流式流程筛选、查重并写出；未保留全部候选到内存。"
            progress(done, total, snapshot)

    selected = tuple(dict.fromkeys(site_types))
    if not selected or set(selected) - {"ontop", "bridge", "hollow"}:
        raise ValueError("至少选择一种 ontop / bridge / hollow 位点。")
    repeat = tuple(repeat)
    if len(repeat) != 3 or any(not np.isfinite(float(x)) or int(x) != x or x < 1 for x in repeat):
        raise ValueError("Repeat 需要三个正整数。")
    if repeat[2] != 1:
        raise ValueError("表面仅沿 a、b 扩胞，Repeat 第三个数必须为 1。")
    poscar, output = Path(poscar).resolve(), Path(output).resolve()
    report_stage("读取结构")
    if sampling.geometry_mode == "particle" and repeat != (1, 1, 1):
        raise ValueError("独立颗粒不进行周期扩胞，请使用 repeat=1,1,1。")
    slab, surface_identity = read_surface_snapshot(poscar, sampling.geometry_mode, confirmed_surface_file)
    input_slab_atom_count = len(slab)
    if sampling.surface_region_indices and max(sampling.surface_region_indices) > input_slab_atom_count:
        raise ValueError(f"表面选区编号必须介于 1 和输入基底原子数 {input_slab_atom_count}。")
    slab.add_site_property("adsorption_input_index", list(range(1, input_slab_atom_count + 1)))
    input_basis_transform = np.eye(3, dtype=int)
    if np.linalg.det(slab.lattice.matrix) < 0:
        # Normalize before assigning any image labels. Flipping only a keeps
        # Cartesian coordinates, c-facing side and constraint axes intact.
        # A later writer-only cell flip would invalidate every contact image.
        input_basis_transform[0, 0] = -1
        slab = Structure(
            Lattice(input_basis_transform @ slab.lattice.matrix, pbc=slab.lattice.pbc), slab.species,
            slab.cart_coords, coords_are_cartesian=True,
            site_properties=slab.site_properties, labels=slab.labels,
            properties=slab.properties,
        )
    surface_preflight = inspect_surface(slab, mode=sampling.geometry_mode)
    say(preflight_text(surface_preflight))
    slab = unwrap_slab(slab)
    slab.make_supercell(tuple(int(x) for x in repeat))
    expanded_input_indices = tuple(int(index) for index in slab.site_properties["adsorption_input_index"])
    slab.remove_site_property("adsorption_input_index")
    sampling._surface_input_indices = expanded_input_indices
    normal, _ = surface_frame(slab)
    screen = ContactScreen(slab, sampling)
    export_screen = periodic_export_screen(slab, sampling)
    output.mkdir(parents=True, exist_ok=True)
    if confirmed_molecule_file is not None:
        try:
            # A CIF input may also carry a ::component=<n> selector.
            current = file_identity(confirmed_molecule_file["path"])
        except OSError as error:
            raise MoleculeFileChanged(f"分子文件已无法读取，已停止生成。请重新选择文件。{error}") from error
        if current != confirmed_molecule_file:
            raise MoleculeFileChanged("分子文件已变化，已停止生成。请重新核对物种、锚点和电子态。")
    molecule, source = resolver(adsorbate, output / "molecule_cache.json", offline, seed, False)
    if confirmed_molecule_file is not None and source.get("source_file_identity") != confirmed_molecule_file:
        raise MoleculeFileChanged("解析时分子文件发生变化，已停止生成。请重新核对物种、锚点和电子态。")
    molecule, source = with_identity(molecule, source, charge=sampling.molecular_charge,
                                     multiplicity=sampling.molecular_multiplicity)
    if anchors := source["identity"].get("sdf_anchors"):
        from .geometry import select_anchors
        if sampling.anchors != "heavy" and set(select_anchors(molecule, sampling.anchors)) != {i-1 for i in anchors}:
            raise ValueError(f"允许锚点与 SDF 声明 {anchors} 冲突，请核对文件或使用声明的锚点。")
        sampling.anchors = ",".join(map(str, anchors))
    # Persist the exact public inputs and normalized dataclass options used by
    # this run.  ``task_store.cli_argv`` can turn this record back into safe
    # argv tokens later; it never executes the command.
    effective_config = {
        "poscar": str(poscar),
        "adsorbate": str(adsorbate),
        "output": str(output),
        "site_types": list(selected),
        "repeat": list(repeat),
        "offline": bool(offline),
        "seed": int(seed),
        "optimize": bool(optimize),
        "make_plot": bool(make_plot),
        "options": asdict(sampling),
    }
    if backend is not None:
        effective_config["backend"] = backend.as_dict()
    source = {**source, "surface_preflight": surface_preflight,
              **generation_provenance(poscar, source, effective_config=effective_config,
                                      surface_identity=surface_identity)}
    if cancel_event is not None and cancel_event.is_set():
        return _cancelled_preparation(output, source, sampling)
    say(f"算法 {scientific_version}：周期几何候选＋按结合方式分层采样。")
    say(f"距离策略：{policy_metadata(sampling.distance_policy)['label']}；初始接触先验，不是平衡距离。")
    say(identity_text(molecule, source, formula(molecule)))
    say(f"分子：{formula(molecule)}，{len(molecule)} 个原子；正在准备内部构象和分子图。")
    conformers, conformer_info = build_conformers(
        molecule, source.get("smiles"), count=sampling.conformers, seed=seed,
        optimize=optimize, rmsd_threshold=sampling.conformer_rmsd,
        energy_window=sampling.energy_window,
        prune_energy=sampling.energy_prune, reference_policy=sampling.conformer_policy)
    molecule = conformers[0]
    uncertain_graph = conformer_info.get("graph_status") == "inference_failed"
    if uncertain_graph:
        say("无法从坐标核实分子连接，保留输入几何并标为待复核。请检查断连、键长、电荷或提供带键的 SDF。")
    symbols = [site.specie.symbol for site in molecule]
    allocation = conformer_info.get("budget_allocation")
    if allocation:
        say(f"内部构象预算：上限 {allocation['cap']}，按柔性分配 {allocation['allocated']}；"
            f"可旋转键 {allocation['rotatable_bonds']}，柔性环 {allocation['flexible_rings']}。")
    elif len(conformers) == 1 and sampling.conformers > 1 and conformer_info.get("reference_geometry_preserved"):
        say("本次参考策略只保留输入结构 1 个；若需扩展，请选择参考结构＋构象集合或按柔性分配。")
    say(f"保留 {len(conformers)} 个内部构象；开始识别周期位点及局部接近方向。")
    report_stage("识别位点")
    symmetry_cache = {}
    try:
        site_backend_info = None
        if sampling.site_catalog:
            from .site_catalog import load_catalog
            sites, site_backend_info = load_catalog(sampling.site_catalog, slab,
                site_types=selected, side=sampling.surface_side,
                off_symmetry=sampling.off_symmetry, seed=seed, symmetry_cache=symmetry_cache)
            say(f"复用已核验基底位点库：{len(sites)} 个完整位点。")
        else:
            from .backend_config import BackendOptions
            site_options = backend or BackendOptions()
            from .site_backends import enumerate_joint_sites
            sites, site_backend_info = enumerate_joint_sites(
                slab, selected, off_symmetry=sampling.off_symmetry, seed=seed,
                side=sampling.surface_side, cancel_event=cancel_event,
                backends=site_options.site_backends, catkit_python=site_options.catkit_python,
                catkit_path=site_options.catkit_path, max_image_extent=site_options.max_image_extent)
    except InterruptedError:
        return _cancelled_preparation(output, source, sampling)
    if not sites:
        raise ValueError("指定表面没有生成可接近的位点。")
    from .geometry import SubstrateSymmetry
    if 1e-5 not in symmetry_cache:
        symmetry_cache[1e-5] = SubstrateSymmetry(slab, slab_tolerance=1e-5)
    if sampling.similarity_tol > 0 and .06 not in symmetry_cache:
        symmetry_cache[.06] = SubstrateSymmetry(slab, slab_tolerance=.06, proposal_tolerance=.18)
    site_backend_info = {**(site_backend_info or {}),
                         "substrate_equivalence_policy": "unified-substrate-symmetry-2"}
    from .site_catalog import _site_id
    from .site_symmetry import classify_sites
    for site in sites:
        site.setdefault("site_id", _site_id(site))
    try:
        equivalence_info = (site_backend_info["symmetry"] if sampling.site_catalog else
            classify_sites(slab, sites, cancel_event=cancel_event, symmetry_cache=symmetry_cache))
    except InterruptedError:
        return _cancelled_preparation(output, source, sampling)
    site_backend_info.update(equivalence=equivalence_info, sampling_policy=sampling.site_sampling_policy)
    if sampling.site_sampling_policy == "representative_first_v1":
        sampling._site_representative_approximate = not (backend is not None and backend.research_goal == "training_data")
        sampling._substrate_symmetry = symmetry_cache.get(1e-5)
        sampling._combination_registry = {}
        sampling._orientation_reduction_work = {"version": "strict-target-stabilizer-1", "proposed": 0, "omitted": 0,
            "scope": "single_anchor;strict_substrate_and_contact_stabilizer;graph_automorphisms;1e-7_A",
            "approximate_symmetry_deletes_poses": False}
        sampling._prefit_registry = {"archives": {}, "count": 0, "work": {"version": "strict-multidentate-prefit-2",
            "proposed": 0, "omitted": 0, "archive_limit_retained": 0,
            "scope": "per_edge_contract_and_coherent_images;flexible_duplicates_verified_after_actual_fit",
            "pose_tolerance_A": 1e-7, "endpoint_tolerance_A": 1e-7,
            "substrate_mapping_tolerance_A": sampling._substrate_symmetry.slab_tolerance,
            "distance_contract": "exact_per_edge_values", "normal_vector_tolerance": 1e-7,
            "max_entries": 512, "max_contracts": 64, "approximate_symmetry_deletes_poses": False}}
    selected_images = {}
    if sampling.selected_site_ids:
        from .site_constraints import image_summary, relative_site_images, restrict_sites, target_groups
        complete_count = len(sites)
        if sampling.site_selection_mode != "reference" and 2 <= len(sampling.selected_site_ids) <= 3:
            chosen = [s for s in sites if s["site_id"] in sampling.selected_site_ids]
            if len(chosen) != len(sampling.selected_site_ids):
                raise ValueError("所选位点身份不属于当前基底位点库。")
            selected_images = relative_site_images(chosen, slab.lattice.matrix, slab.lattice.pbc,
                                                   sampling.site_image_policy)
            say("所选伙伴及镜像 (a,b) 和中心间距\n" + image_summary(selected_images))
        sites, pool, combinations = restrict_sites(sites, sampling.selected_site_ids,
            sampling.site_selection_mode, sampling.site_combinations, images=selected_images)
        sampling._selected_endpoint_pool = pool
        sampling._selected_site_combinations = combinations
        sampling._selected_site_groups = list(target_groups(sites, selected_images).values())
        site_backend_info = {**(site_backend_info or {}), "selected_site_ids": list(sampling.selected_site_ids),
                             "complete_catalog_count": complete_count, "selected_count": len(sites),
                             "selection_mode": sampling.site_selection_mode, "combinations": sampling.site_combinations}
    counts = dict(Counter(site["site_type"] for site in sites))
    modes, chemistry, surface_chemistry = prepare_contact_modes(molecule, slab, sites, sampling)
    screen.surface_analysis = surface_chemistry
    screen.molecular_analysis = chemistry
    say(f"离线化学分析 {chemistry['version']}：{chemistry['status']}；"
        f"排除 {chemistry['excluded_mode_count']} 个不适用的完整分子配位假设（未计入姿态尝试数）。")
    if not modes:
        raise ValueError("所选结合方式与必需锚点未产生可用模式；请检查化学锚点、最大齿数及结合方式。"
                         "需要探索非常规配位时可显式使用 chemistry_policy=geometry。")
    report_stage("枚举候选")
    distance_search_diagnostics = {"version": "free-clearance-search-1",
        "scope": "evaluated_free_proposals_before_geometric_screening",
        "evaluated": 0, "verified": 0, "total_iterations": 0, "skipped_by_reason": {}}
    sampling._distance_search_diagnostics = distance_search_diagnostics
    sampling._cancel_event = cancel_event
    work = {"version": "generation-work-counters-3" if sampling.constrained_internal_samples else "generation-work-counters-2", "fit_evaluation_budget": sampling.fit_evaluation_budget,
            "fit_evaluations": 0, "status": "running",
            "scope": "pair_triple_torsion_fits_and_free_clearance_cancellation;not_all_single_contact_solves" +
                     (";includes_constrained_embedding_attempts_and_molecular_energy_gradient_evaluations" if sampling.constrained_internal_samples else "")}
    sampling._generation_work = work
    direction_visits = DirectionVisits(sites, distinguish_patterns=sampling.site_sampling_policy == "depth_v1")
    sampling._direction_visits = direction_visits
    preparation_start, preparation_cpu = time.perf_counter(), time.process_time()
    preparation_peak_before = peak_rss_bytes()
    streams = []
    try:
        for ci, conformer in enumerate(conformers):
            if cancel_event is not None and cancel_event.is_set():
                work["status"] = "cancelled"
                work["stream_preparation"] = {"wall_seconds": time.perf_counter() - preparation_start,
                    "cpu_seconds": time.process_time() - preparation_cpu, "fit_evaluations": work["fit_evaluations"],
                    "peak_rss_before_bytes": preparation_peak_before, "peak_rss_after_bytes": peak_rss_bytes(),
                    "rss_scope": "process_lifetime_high_water_not_stage_increment"}
                return _cancelled_preparation(output, source, sampling)
            for stream in pose_streams(conformer, sites, modes, sampling, seed + ci * 104729,
                                       max_streams=None, slab=slab):
                stream["conformer"] = conformer
                streams.append(stream)
    except InterruptedError:
        for stream in streams:
            stream.get("close", lambda: None)()
        work["status"] = "cancelled"
        work["stream_preparation"] = {"wall_seconds": time.perf_counter() - preparation_start,
            "cpu_seconds": time.process_time() - preparation_cpu, "fit_evaluations": work["fit_evaluations"],
            "peak_rss_before_bytes": preparation_peak_before, "peak_rss_after_bytes": peak_rss_bytes()}
        return _cancelled_preparation(output, source, sampling)
    except FitBudgetExceeded:
        for stream in streams:
            stream.get("close", lambda: None)()
        work["status"] = "fit_budget_exhausted"
        work["stream_preparation"] = {"wall_seconds": time.perf_counter() - preparation_start,
            "cpu_seconds": time.process_time() - preparation_cpu, "fit_evaluations": work["fit_evaluations"],
            "peak_rss_before_bytes": preparation_peak_before, "peak_rss_after_bytes": peak_rss_bytes(),
            "rss_scope": "process_lifetime_high_water_not_stage_increment"}
        return _fit_budget_stopped_preparation(output, source, sampling)
    work["stream_preparation"] = {"wall_seconds": time.perf_counter() - preparation_start,
        "cpu_seconds": time.process_time() - preparation_cpu, "peak_rss_before_bytes": preparation_peak_before,
        "peak_rss_after_bytes": peak_rss_bytes(), "rss_scope": "process_lifetime_high_water_not_stage_increment",
        "fit_evaluations": work["fit_evaluations"],
        "constructed_site_generators": sum(s.get("preparation", {}).get("constructed", 0) for s in streams)}
    direction_visits.plan(streams)
    if not streams:
        raise ValueError("未生成可用结合方式分层；请检查表面选区是否可接近、选区 any/all 规则及分子锚点/结合方式。")
    adaptive_sampler = None
    if adaptive:
        planned = min(len(streams) * sampling.budget_per_stratum, sampling.max_candidates)
        adaptive_sampler = AdaptiveSampler(streams, planned, sampling.budget_per_stratum,
            seed=seed, novelty_policy=sampling.novelty_policy,
            chemical_exploration_limit=int(planned*sampling.chemical_exploration_fraction) if sampling.chemical_exploration_fraction else None)
        allocations = adaptive_sampler.initial_allocations
    else:
        planned, allocations = _plan(streams, sampling, seed=seed)
    say(f"周期位点 {len(sites)}；结合模式 {len(modes)}；分层 {len(streams)}。")
    if adaptive:
        say(f"渐进自适应采样（实验）：原始起点最多 {planned:,}，每层最多 {sampling.budget_per_stratum}；"
            "少量粗探后交错覆盖、几何产出反馈和欠采样探索；修复变体不另占起点预算。")
    else:
        say(f"计划最多采样 {planned:,} 个起点；每层最多 {sampling.budget_per_stratum}，"
            "各层轮转采样，修复版本另行计数。")
    label = formula(molecule).lower()
    run = output / f"{label}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}"
    run.mkdir(exist_ok=False)
    strict = ContactEquivalence(slab, molecule, sampling.dedup_tol,
                               substrate_symmetry=symmetry_cache.get(1e-5))
    archive_class = StratifiedStructuralNovelty if sampling.novelty_archive == "stratified" else StructuralNovelty
    novelty = archive_class(slab, molecule) if adaptive and sampling.novelty_policy == "structural" else None
    frontier = LocalSearchFrontier(max_depth=sampling.local_max_depth) if sampling.local_refinement and sampling.local_search_policy == "multiscale" else None
    local_queues, yield_visits = {}, Counter()
    local_draws = 0
    training_queues = OrderedDict()
    training_draws = 0
    internal_queues = OrderedDict()
    internal_draws = 0
    approximate = (ContactEquivalence(slab, molecule, sampling.similarity_tol, approximate=True,
                   substrate_symmetry=symmetry_cache.get(.06))
                   if sampling.similarity_tol > 0 else None)
    elements = list(dict.fromkeys([site.specie.symbol for site in slab] + symbols))
    all_symbols = [site.specie.symbol for site in slab] + symbols
    order = sorted(range(len(all_symbols)), key=lambda i: elements.index(all_symbols[i]))
    index_map = {old: new + 1 for new, old in enumerate(order)}
    poscar_writer = CandidatePoscarWriter(
        slab, symbols, order,
        comment=f"{formula(molecule)} geometric initial candidate; no surface relaxation",
    )
    stats = dict.fromkeys(("attempted", "sampled", "accepted", "duplicate", "similarity",
                           "flagged", "repaired", "repair_attempted", "repair_failed", "collision", "periodic_collision",
                           "invalid", "nuclear_coincidence", "below_surface", "outside_cell"), 0)
    stats.update(estimated_total=planned, status="running")
    rows, rejections, files, memberships = [], [], [], []
    coverage = [{"key": repr(stream["key"]), "allocation": allocation, "initial_allocation": allocation, "sampled": 0,
                 "chemistry_weight": stream.get("budget_weight", 1.),
                 "joint_match": stream.get("joint_match"),
                 "direction_budget_policy": sampling.direction_budget_policy,
                 "available_direction_count": stream.get("direction_count"),
                 "site_count": stream.get("site_count"), "observed_sites": set(),
                 "observed_approaches": set(), "observed_scales": set(),
                 "observed_contact_patterns": set(),
                 "observed_orientations": set(),
                 "observed_free_quaternions_xyzw": set(),
                 "rejection_counts": {}, "accepted_variants": 0,
                 "generator_exhausted": False} for stream, allocation in zip(streams, allocations, strict=True)]
    active = deque(range(len(streams)))
    report_stage("筛选查重", total=planned, counts=stats)
    ledger_path = run / "candidate_ledger.jsonl"
    with ExitStack() as cleanup, ledger_path.open("w", encoding="utf-8") as ledger:
        if frontier is not None:
            cleanup.callback(frontier.close)
        cleanup.callback(lambda: [generator.close() for generator in training_queues.values()])
        cleanup.callback(lambda: [generator.close() for generator in internal_queues.values()])
        for stream in streams:
            cleanup.callback(stream.get("close", lambda: None))
        while adaptive_sampler is not None or active:
            if adaptive and stats["sampled"] >= planned:
                break
            if cancel_event is not None and cancel_event.is_set():
                stats["status"] = "cancelled"
                break
            if current_budget() is not None:
                try:
                    current_budget().wait_for_room()
                except InterruptedError:
                    stats["status"] = "cancelled"
                    break
            si = adaptive_sampler.next_stream() if adaptive_sampler is not None else active.popleft()
            if si is None:
                break
            current = coverage[si]
            if not adaptive and current["sampled"] >= current["allocation"]:
                continue
            try:
                pose = None
                if (sampling.terminal_hydrogen_rotations or sampling.constrained_internal_samples) and current["sampled"] % 3 == 1 and si in internal_queues:
                    pose = next(internal_queues[si], None)
                    if pose is None:
                        internal_queues.pop(si).close()
                    else:
                        internal_draws += 1
                if pose is None and training_production and current["sampled"] % 2 == 1 and si in training_queues:
                    pose = next(training_queues[si], None)
                    if pose is None:
                        training_queues.pop(si).close()
                    else:
                        training_draws += 1
                if pose is None and sampling.local_refinement and adaptive_sampler.last_phase == "yield":
                    yield_visits[si] += 1
                    if yield_visits[si] % 2 == 1:
                        if frontier is not None:
                            pose = frontier.next(si)
                        elif si in local_queues:
                            pose = next(local_queues[si], None)
                            if pose is None:
                                del local_queues[si]
                if pose is None:
                    pose = next(streams[si]["generator"])
                local_draws += bool(pose.get("local_proposal"))
            except FitBudgetExceeded:
                stats["status"] = "fit_budget_exhausted"
                break
            except InterruptedError:
                stats["status"] = "cancelled"
                if adaptive_sampler is not None:
                    adaptive_sampler.cancel()
                break
            except StopIteration:
                current["generator_exhausted"] = True
                if adaptive_sampler is not None:
                    adaptive_sampler.exhausted(si)
                    continue
                queued = set(active)
                for recipient in _redistribute_budget(streams, coverage, sampling.budget_per_stratum):
                    if recipient not in queued:
                        active.append(recipient)
                        queued.add(recipient)
                continue
            if not adaptive:
                active.append(si)
            current["sampled"] += 1
            stats["sampled"] += 1
            sampled_id = stats["sampled"]
            conformer = streams[si]["conformer"]
            site = pose["site"]
            direction_visits.observe(pose, conformer.properties.get("conformer_id", 0))
            current["observed_sites"].add((site["site_type"], site["site_index"], site.get("side", "top")))
            current["observed_approaches"].add(pose.get("approach_label", repr(pose["normal"])))
            current["observed_scales"].add(pose.get("distance_scale"))
            current["observed_contact_patterns"].add(pose["mode"].get("contact_pattern", pose["mode"]["kind"]))
            if pose.get("orientation") is not None:
                current["observed_free_quaternions_xyzw"].add(_quaternion_key(pose["orientation"]))
            else:
                angles = tuple(pose.get(key) for key in ("azimuth", "tilt", "roll"))
                if any(value is not None for value in angles):
                    current["observed_orientations"].add(angles)
            raw_accepted_before, raw_duplicate_before = stats["accepted"], stats["duplicate"]
            raw_novelty_credit = 0.
            for variant in screen.final_variants(pose, symbols, molecule=conformer, export_screen=export_screen):
                direction_visits.screen(site, variant)
                stats["attempted"] += 1
                stats["repair_attempted"] += bool(variant.get("repair"))
                stats["repair_failed"] += bool(variant.get("repair") and not variant["repair"].get("success", False))
                cid = stats["attempted"]
                coords = variant["coords"]
                contacts = [{**edge,
                             "molecule_poscar_index": index_map[len(slab) + int(edge["molecule_index"])],
                             "surface_poscar_index": index_map[int(edge["surface_index"])]}
                            for edge in variant.get("contacts", [])]
                anchors = tuple(variant["mode"].get("anchors", ()))
                contact_atoms = {}
                for edge in contacts:
                    sj, image = int(edge["surface_index"]), tuple(int(x) for x in edge["image"])
                    contact_atoms[(sj, image)] = {
                        "index": sj, "image": list(image), "element": slab[sj].specie.symbol,
                        "coordinate": slab[sj].coords + np.asarray(image) @ slab.lattice.matrix,
                        "poscar_index": index_map[sj],
                    }
                binding_mode = variant.get("binding_mode", variant["mode"]["kind"])
                if contacts and len(anchors) == 2:
                    centers = {(edge["surface_index"], tuple(edge["image"])) for edge in contacts}
                    binding_mode += "_chelate" if len(centers) == 1 else "_cross_center"
                flags = sorted(set(variant.get("flags", []) + site.get("flags", [])))
                if uncertain_graph:
                    flags.append("molecular_graph_unverified")
                # Only a diatomic has an unambiguous directed axis in input order.
                # Measure the final coordinates even for a repair or a free rotation.
                axis_tilt = None
                if len(coords) == 2:
                    axis = np.subtract(coords[1], coords[0])
                    length = np.linalg.norm(axis)
                    if length > 1e-10:
                        cosine = np.dot(axis, variant["normal"]) / length
                        axis_tilt = float(np.degrees(np.arccos(np.clip(cosine, -1., 1.))))
                record = {
                    "candidate_id": cid, "sampled_id": sampled_id,
                    "site_type": site["site_type"], "site_index": site["site_index"],
                    "site_sources": site.get("sources", ["native"]),
                    "surface_side": site.get("side", sampling.surface_side),
                    "binding_mode": binding_mode,
                    "contact_pattern": variant["mode"].get("contact_pattern", variant["mode"]["kind"]),
                    "anchor_indices": [i + 1 for i in anchors],
                    "anchor_index": anchors[0] + 1 if anchors else None,
                    "anchor_element": "+".join(symbols[i] for i in anchors) if anchors else "whole_molecule",
                    "anchor_poscar_index": index_map[len(slab) + anchors[0]] if anchors else None,
                    "anchor_poscar_indices": [index_map[len(slab) + anchor] for anchor in anchors],
                    "conformer_id": conformer.properties.get("conformer_id", 0),
                    "azimuth": variant.get("azimuth"), "tilt": variant.get("tilt"),
                    "axis_tilt_degrees": axis_tilt,
                    "axis_atoms": [1, 2] if axis_tilt is not None else None,
                    "axis_elements": symbols[:2] if axis_tilt is not None else None,
                    "roll": variant.get("roll"),
                    "orientation": variant.get("orientation"),
                    "torsion_fit": variant.get("torsion_fit"),
                    "height": float(np.dot(np.asarray(coords)[list(anchors) if anchors else np.arange(len(coords))].mean(axis=0)
                                             - np.asarray(site["coordinate"]), variant["normal"])),
                    "distance_scale": variant.get("distance_scale"),
                    "distance_plan": ({"provenance_scope": ("initial_placement_prior_not_recomputed_after_local_proposal_or_repair"
                                       if variant.get("local_proposal") else "initial_placement_prior_not_recomputed_after_repair"),
                                       **variant["distance_plan"]} if variant.get("distance_plan") is not None else None),
                    "expected_contacts": contacts,
                    "surface_atoms": list(contact_atoms.values()),
                    "reference_site_atoms": site["surface_atoms"],
                    "reference_site_id": site.get("site_id"),
                    "reference_direction_index": site.get("reference_direction_index"),
                    "reference_position": site["coordinate"],
                    "actual_anchor_positions": [np.asarray(coords)[i] for i in anchors],
                    "approach_direction": variant["normal"],
                    "approach_label": variant.get("approach_label"),
                    "local_environment": str(site.get("environment", "unknown")),
                    "budget_group": site.get("budget_group", site.get("environment", "unknown")),
                    "placement_score": variant.get("placement_score"),
                    "binding_mode_semantics": "target_hypothesis;see_contact_status_for_achieved_geometry",
                    "repair_success": variant["repair"].get("success", False) if variant.get("repair") else None,
                    "combination_equivalence_id": variant["mode"].get("combination_equivalence_id"),
                    "flags": flags, "flag_count": len(flags),
                    "chemical_roles": variant["mode"].get("chemical_roles"),
                    "chemical_exploration": bool(variant["mode"].get("chemical_exploration")),
                    "soft_rule_reasons": variant["mode"].get("soft_rule_reasons"),
                    "chemistry_weight": streams[si].get("budget_weight", 1.),
                    "surface_chemical_environment": site.get("chemical_environment"),
                    "joint_match": match_contacts(variant["mode"], contacts, chemistry, surface_chemistry),
                    "repair_of": sampled_id if variant.get("repair") else None,
                    "repair": variant.get("repair"), "stratum": repr(streams[si]["key"]),
                    "isolated_energy_kcal_mol": conformer.properties.get("energy_kcal_mol"),
                    "isolated_energy_comparable": bool(conformer.properties.get("energy_comparable", False)),
                    **_mapped_metrics(variant["metrics"], index_map, len(slab)),
                }
                if adaptive_sampler is not None:
                    record["sampling_decision"] = adaptive_sampler.last_selection
                if variant.get("local_proposal") is not None:
                    record["local_proposal"] = variant["local_proposal"]
                if variant.get("training_proposal") is not None:
                    record["training_proposal"] = variant["training_proposal"]
                    record["internal_deformation"] = variant["internal_deformation"]
                if variant.get("internal_proposal") is not None:
                    record["internal_proposal"] = variant["internal_proposal"]
                    record["internal_deformation"] = variant["internal_deformation"]
                reason = variant["reason"]
                filename = f"{label}_{site['site_type']}{site['site_index']:03d}_{cid:07d}.vasp"
                match = None
                approximate_match = None
                if reason is None:
                    match = strict.match_or_add(coords, contacts, side=record["surface_side"], file=filename)
                    if match:
                        reason = "duplicate"
                        if not match["target_partners_match"]:
                            # Preserve the other hypothesis without spending another
                            # POSCAR or recommendation slot on identical coordinates.
                            representative = rows[match["index"]]
                            representative.setdefault("alternate_target_ids", []).append(cid)
                        record.update(representative_file=match["file"],
                                      target_partners_match=match["target_partners_match"],
                                      match_permutation=match["permutation"],
                                      adsorbate_max_displacement=match["max_displacement"],
                                      adsorbate_rmsd=match["rmsd"],
                                      match_operation_index=match["operation_index"],
                                      coherent_image_shift=match["coherent_image_shift"])
                if reason is None and approximate:
                    approximate_match = approximate.match_or_add(
                        coords, contacts, side=record["surface_side"], file=filename)
                    if approximate_match:
                        stats["similarity"] += 1
                        record.update(approximate_representative=approximate_match["file"],
                                      approximate_rmsd=approximate_match["rmsd"],
                                      approximate_max_displacement=approximate_match["max_displacement"],
                                      approximate_substrate_displacement=approximate_match["slab_displacement"],
                                      approximate_operation_index=approximate_match["operation_index"],
                                      approximate_image_shift=approximate_match["coherent_image_shift"])
                if reason:
                    current["rejection_counts"][reason] = current["rejection_counts"].get(reason, 0) + 1
                    stats[reason] = stats.get(reason, 0) + 1
                    rejections.append(dict(record, reason=reason))
                else:
                    if novelty is not None:
                        observed = novelty.observe(coords, contacts, side=record["surface_side"], candidate_id=cid)
                        record["structural_novelty"] = observed
                        raw_novelty_credit = max(raw_novelty_credit, observed["credit"])
                        if sampling.local_refinement and observed["credit"] > 0:
                            if frontier is not None:
                                frontier.add(si, variant, cid)
                            elif not variant.get("local_proposal") and si not in local_queues:
                                local_queues[si] = local_contact_poses(variant, cid)
                    if stage != "写出结构":
                        report_stage("写出结构", done=stats["sampled"], total=planned, counts=stats)
                    record["source_file_sha256"] = poscar_writer.write(run / filename, coords)
                    record.update(file=filename, adsorbate_formula=formula(molecule),
                                  status="flagged" if flags else "accepted")
                    rows.append(record)
                    files.append(str(run / filename))
                    stats["accepted"] += 1
                    current["accepted_variants"] += 1
                    stats["flagged"] += bool(flags)
                    stats["repaired"] += bool(variant.get("repair") and variant["repair"].get("success", False))
                    if (training_production and not variant.get("training_proposal")
                            and si not in training_queues and len(training_queues) < 32):
                        training_queues[si] = training_contact_poses(variant, cid, conformer, sampling.perturbation_scales)
                    if ((sampling.terminal_hydrogen_rotations or sampling.constrained_internal_samples) and not variant.get("internal_proposal")
                            and not variant.get("training_proposal") and si not in internal_queues and len(internal_queues) < 32):
                        internal_queues[si] = surface_internal_poses(variant, cid, conformer, sampling, seed,
                            cancel_event=cancel_event, diagnostics=work)
                memberships.append({"candidate_id": cid, "sampled_id": sampled_id,
                                    "file": filename if reason is None else "",
                                    "representative_file": match["file"] if match else (filename if reason is None else ""),
                                    "level": "strict" if match else ("approximate_member_retained" if approximate_match else ("retained" if reason is None else "rejected")),
                                    "approximate_representative": approximate_match["file"] if approximate_match else "",
                                    "approximate_rmsd": approximate_match["rmsd"] if approximate_match else "",
                                    "approximate_max_displacement": approximate_match["max_displacement"] if approximate_match else "",
                                    "reason": reason or "", "repair_of": record["repair_of"] or ""})
                ledger.write(_json({**record, "coords": coords, "reason": reason,
                                    "file": filename if reason is None else None}) + "\n")
            if adaptive_sampler is not None:
                adaptive_sampler.feedback(si, accepted=stats["accepted"] > raw_accepted_before,
                                          duplicate=stats["duplicate"] > raw_duplicate_before,
                                          novelty_credit=raw_novelty_credit)
            if screen.repair_stop_reason:
                stats["status"] = screen.repair_stop_reason
                if adaptive_sampler is not None and stats["status"] == "cancelled":
                    adaptive_sampler.cancel()
                break
            if progress and (stats["sampled"] % 10 == 0 or stats["sampled"] == planned):
                progress(stats["sampled"], planned, {**stats, "stage": stage})
    if stats["status"] == "running":
        stats["status"] = "completed" if files else "no_valid_candidates"
    if work["status"] == "running":
        work["status"] = "completed" if stats["status"] != "cancelled" else "cancelled"
    if distance_search_diagnostics["skipped_by_reason"]:
        skipped = sum(distance_search_diagnostics["skipped_by_reason"].values())
        say(f"初始距离检查：跳过 {skipped} 个无接触约束或未在搜索预算内通过净空复核的自由姿态；原因已记录。")
    report_stage("整理报告", counts=stats)
    adaptive_summary = None
    if adaptive_sampler is not None:
        adaptive_summary = adaptive_sampler.summary()
        adaptive_summary["run_status"] = stats["status"]
        if stats["status"] == "cancelled":
            adaptive_summary["stop_reason"] = "cancelled"
        for item, state in zip(coverage, adaptive_sampler.per_stream(), strict=True):
            if item["sampled"] != state["sampled"]:
                raise RuntimeError("自适应起点预算与候选台账计数不一致。")
            item.update(allocation=state["allocation"], adaptive_budget=state)
        say(f"渐进采样完成：有起点的分层 {adaptive_summary['visited_streams']}/{len(streams)}；"
            f"未覆盖 {adaptive_summary['unvisited_streams']}；未覆盖与枯竭原因已记录，不代表低能搜索收敛。")
    chemical_budget = adaptive_summary.get("chemical_exploration", {}) if adaptive_summary else {}
    assessment = assess_search(sites, streams, coverage, stats, conformer_info, chemistry,
        chemical_limit=chemical_budget.get("limit"), chemical_draws=chemical_budget.get("sampled", 0),
        direction_visits=direction_visits, strict_reductions={
            "orientations": getattr(sampling, "_orientation_reduction_work", None),
            "contact_seeds": getattr(sampling, "_prefit_registry", {}).get("work"),
            "scope": "proven_seed_equivalence;never_expanded_to_unvisited_physical_directions"})
    if sampling.selected_site_ids and sampling.site_selection_mode != "reference":
        from .site_constraints import scope_diagnostics
        scope = scope_diagnostics(selected_images, work, stats)
        assessment["site_constraints"] = scope
        if scope.get("guidance"):
            say(scope["guidance"])
    (run / "coverage.json").write_text(_json(assessment) + "\n", encoding="utf-8")
    say(coverage_text(assessment))
    for item in coverage:
        item["observed_site_count"] = len(item.pop("observed_sites"))
        item["observed_free_orientation_count"] = len(item["observed_free_quaternions_xyzw"])
        item["observed_euler_orientation_count"] = len(item["observed_orientations"])
        for key in ("observed_approaches", "observed_scales", "observed_contact_patterns", "observed_orientations",
                    "observed_free_quaternions_xyzw"):
            item[key] = sorted(item[key], key=str)
        item["budget_reached"] = item["sampled"] >= (sampling.budget_per_stratum if adaptive else item["allocation"])
    membership_path = run / "membership.csv"
    with membership_path.open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["candidate_id", "sampled_id", "file", "representative_file", "level", "reason", "repair_of",
                  "approximate_representative", "approximate_rmsd", "approximate_max_displacement"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(memberships)
    plot_path = run / "adsorption_sites.png" if make_plot else None
    if plot_path:
        plotter(slab, sites, plot_path, f"{label}: {len(sites)} sites; {len(files)} initial poses")
    metadata = {
        **source, "schema_version": "adsorption-enumerator-3.2",
        "scientific_defaults_version": scientific_version,
        "search_algorithm_version": _adaptive_version(sampling) if adaptive else "stratified-contact-budget-4",
        "boundary_conditions": boundary_conditions(slab),
        "molecular_freedoms": conformer_info.get("molecular_freedoms"),
        "force_field_qualification": conformer_info.get("force_field_qualification"),
        "contact_distance_policy": policy_metadata(sampling.distance_policy),
        "coverage_assessment": assessment,
        "distance_search_diagnostics": distance_search_diagnostics,
        "generation_work": work,
        "screening_work": screen.diagnostics,
        "export_screening_work": export_screen.diagnostics if export_screen is not None else None,
        "surface_internal_sampling": {"version": "surface-internal-search-2" if sampling.constrained_internal_samples else "surface-hydrogen-rotations-1", "rotations": sampling.terminal_hydrogen_rotations,
            "constrained_internal_version": "anchor-constrained-internal-1" if sampling.constrained_internal_samples else None,
            "constrained_internal_samples_per_parent": sampling.constrained_internal_samples,
            "repair_policy": "fixed-internal-atoms-preserved-1",
            "sampled": internal_draws, "shares_raw_and_stratum_budget": True,
            "parent_queue_limit": 32, "scope": ("finite_fixed_anchor_ring_and_backbone_proposals;not_complete_joint_flexibility" if sampling.constrained_internal_samples else
                                                "explicit_terminal_H_rotations;not_ring_or_complete_joint_flexibility")},
        "training_production": {"version": TRAINING_PRODUCTION_VERSION, "enabled": training_production,
            "sampled": training_draws, "scales": sampling.perturbation_scales,
            "shares_raw_and_stratum_budget": True, "parent_queue_limit": 32,
            "schedule": "alternate_global_and_nonrecursive_parent_children",
            "scale_basis": "actual_contact_distance_or_covalent_radius;actual_bond_length;lever_arm"},
        "search_preparation": {"policy": "lazy-site-generators-1",
            "scope": "site_generators_lazy;stream_descriptors_and_site_metadata_eager;internal_fit_work_not_raw_budgeted",
            "site_generators_constructed": sum(s.get("preparation", {}).get("constructed", 0) for s in streams),
            "per_stream": [s.get("preparation", {}) for s in streams]},
        **({"structural_novelty": novelty.summary(), "local_refinement": {
            "policy": "multiscale-contact-neighbourhood-1" if frontier is not None else "local-contact-neighbourhood-1",
            "frontier": frontier.summary() if frontier is not None else None, "enabled": sampling.local_refinement,
            "sampled": local_draws, "shares_raw_and_stratum_budget": True,
            "schedule": "alternating_local_and_global_yield_visits;coverage_and_exploration_remain_global",
            "eligible_modes": ["single", "free"], "internal_torsions_sampled": False}}
           if novelty is not None else {}),
        **({"adaptive_search": {**adaptive_summary,
                "budget_scope": "constraint_filtered_stream_poses_before_repair;internal_generation_work_not_counted"},
            "orientation_sampling_policy": {"schema_version": "progressive-orientation-1",
                "channels": ["single", "free"],
                "policy": "contact_references_then_sobol-1",
                "constrained_channels_unchanged": ["surface_donor_hydrogen_bond", "pair", "triple", "pi", "ring"],
                "scope": "geometry_reference_prefix_then_scrambled_Sobol;linear_S2;atomic_identity;not_energy_or_full_reachability"}}
           if adaptive else {}),
        "runtime_resources": current_budget().summary() if current_budget() is not None else None,
        "formula": formula(molecule), "poscar": str(poscar), "seed": seed,
        "molecular_charge": source["identity"]["molecular_charge"],
        "molecular_spin_multiplicity": source["identity"]["spin_multiplicity"],
        "molecular_input_provenance": molecule.properties.get("molecular_cif"),
        "sampling": asdict(sampling), "conformers": conformer_info, "stats": stats,
        "orientation_reduction": getattr(sampling, "_orientation_reduction_work", None),
        "multidentate_prefit_reduction": getattr(sampling, "_prefit_registry", {}).get("work"),
        "surface_normal": normal.tolist(), "repeat": repeat, "site_types": selected,
        "input_slab_atom_count": input_slab_atom_count,
        "input_surface_index_by_slab_index": expanded_input_indices,
        "input_surface_index_by_poscar_index": {str(index_map[index]): original
                                                for index, original in enumerate(expanded_input_indices)},
        "surface_region": {"input_indices": sampling.surface_region_indices,
                           "rule": sampling.surface_region_rule,
                           "free_mode_basis": "reference_site_endpoints_when_no_expected_contacts"},
        "input_cell_basis_transform": input_basis_transform.tolist(),
        "site_counts": counts,
        "site_backends": site_backend_info,
        "sites": [{key: value for key, value in site.items() if key != "exposed_surface_indices"} for site in sites],
        "exposed_surface_indices": {side: sorted({index for site in sites if site.get("side") == side
                                                  for index in site.get("exposed_surface_indices", [])})
                                    for side in sorted({site.get("side", "top") for site in sites})},
        "budget_group_count": len({site.get("budget_group", site.get("environment")) for site in sites}),
        "binding_modes": modes,
        "molecular_chemistry": chemistry,
        "surface_chemistry": surface_chemistry,
        "joint_matching": {"version": JOINT_RULES_VERSION,
                           "budget_effect": "hierarchical_coverage_then_geometric_yield_and_exploration" if adaptive
                                            else "positive_joint_weights_with_one_start_per_retained_stratum",
                           "surface_state_basis": "geometric_candidates_not_electronic_states",
                           "energy_prediction": False},
        "sampling_coverage": coverage,
        "sampling_scope": ("Finite geometry proposals; local exposed slab patches; atomic/pair/pi/ring/whole-molecule modes; no exhaustive continuous search. "
                           + ("Experimental three-anchor mappings enabled, including 2+1. " if sampling.experimental_multidentate else "")
                           + ("Bounded rigid/torsion joint contact fitting. " if sampling.joint_torsions else "Rigid contact placement. ")),
        "coverage_note": ("Adaptive budget counts constraint-filtered raw poses before repair; reference poses precede an unskipped Sobol suffix; unvisited strata and exhausted generators remain recorded. No energy convergence or complete-search claim."
                          if adaptive else "Per-stratum budget limits sampled poses; observed site counts and generator exhaustion are recorded. No claim that all orientations or conformations were enumerated."),
        "screening_policy": "contact-integrity-repair-2;internal and periodic overlap checks;geometry validity separate from target contact status;bounded contact-constrained refit;geometry-only variants retained as exploration;all fits share work budget",
        "self_image_warning": "below sum of ASE van der Waals radii, fallback 1.45 times covalent sum; missing means outside query or not measured",
        "extreme_overlap_radius_fraction": EXTREME_OVERLAP_RADIUS_FRACTION,
        "slab_atom_count": len(slab), "adsorbate_atom_count": len(molecule),
        "substrate_poscar_indices": [index_map[i] for i in range(len(slab))],
        "adsorbate_poscar_indices": [index_map[len(slab) + i] for i in range(len(molecule))],
        "adsorbate_bonds": [{"i": index_map[len(slab) + edge["i"]],
                             "j": index_map[len(slab) + edge["j"]], "order": edge["order"]}
                            for edge in molecule.properties.get("molecular_bonds", [])]
                           if "molecular_bonds" in molecule.properties else None,
        "adsorbate_bond_source": conformer_info.get("graph_status"),
        "molecular_graph_molblock": molecule.properties.get("source_molblock"),
        "symmetry_operation_count": len(strict.base.operations),
        "deduplication": {"strict": "verified fixed-slab symmetry; graph automorphisms; RMSD AND maximum displacement; side and constraints preserved", "tolerance_angstrom": sampling.dedup_tol,
                          "slab_tolerance_angstrom": strict.base.slab_tolerance,
                          "approximate_slab_tolerance_angstrom": approximate.base.slab_tolerance if approximate else None,
                          "approximate_operation_count": len(approximate.operations) if approximate else 0,
                          "approximate_max_substrate_displacement": max(approximate.operation_residuals) if approximate else None,
                          "graph": strict.graph_info,
                          "index": strict.index_stats,
                          "approximate": "group membership only; all non-strict members retain POSCAR; expected contacts must match",
                          "motif": "environment label including subsurface; grouping and budget only"},
        "surface_optimized": False, "adsorption_energy_calculated": False,
        "energy_model": None, "scientific_validation": "geometric regression tests only; DFT basin recall not yet measured",
        "candidate_ledger": str(ledger_path), "membership": str(membership_path),
        "output_files": files, "site_plot": str(plot_path) if plot_path else None,
    }
    report = write_reports(run, rows, rejections, metadata)
    say(f"采样 {stats['sampled']:,}；含修复检查 {stats['attempted']:,}；保留 {stats['accepted']:,}；"
        f"严格重复 {stats['duplicate']:,}；保留且带标记 {stats['flagged']:,}。")
    say(f"输出：{run}")
    if progress:
        progress(stats["sampled"], planned, {**stats, "stage": stage})
    result = {**report, "files": files, "plot": str(plot_path) if plot_path else None,
              "coverage_assessment": assessment,
              "output": str(run), "stats": stats, "membership": str(membership_path)}
    if backend is not None and backend.postprocess and stats["status"] not in {"cancelled", "no_valid_candidates"}:
        # Postprocessing reopens the durable ledger. Do not retain the full
        # generation bookkeeping and equivalence index beside the ML model.
        del rows, rejections, memberships, streams, strict, approximate, coverage, metadata
        report_stage("SOAP与模型选样", counts=stats)
        try:
            from .refinement import refine_result

            result["backend"] = refine_result(run, backend, cancel_event=cancel_event, log=say)
        except Exception as error:
            status = "cancelled" if isinstance(error, InterruptedError) else "failed"
            failure = {"status": status, "error": f"{type(error).__name__}: {error}"}
            result["backend"] = failure
            say(f"后处理未完成。几何候选已保存。{failure['error']}")
            try:
                from .task_store import atomic_json

                path = Path(result["metadata"])
                saved = json.loads(path.read_text(encoding="utf-8"))
                if not (saved.get("backend_refinement") or {}).get("manifest"):
                    saved["backend_refinement"] = failure
                    atomic_json(path, saved)
            except (OSError, ValueError) as write_error:
                say(f"后处理状态未写入元数据：{write_error}")
    return result
