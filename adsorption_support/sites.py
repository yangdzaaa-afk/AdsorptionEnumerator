"""Finite periodic surface sites with real atom-image endpoints and local normals.

These are geometric initial proposals, not chemically exhaustive binding
states. No obtuse-face or energy filter is used. Distinct terrace and edge
directions remain separate; subsurface information distinguishes stackings.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product, combinations
import json

import numpy as np
from ase.geometry import minkowski_reduce
from scipy.spatial import ConvexHull, Delaunay, QhullError, cKDTree

from adsorption_support.geometry import surface_frame, unwrap_slab
from adsorption_support.site_identity import physical_site_key, VERSION as IDENTITY_VERSION


def _unit(vector):
    length = np.linalg.norm(vector)
    if length < 1e-10:
        raise ValueError("无法从退化表面片定义局部方向。")
    return np.asarray(vector, dtype=float) / length


def _nearest_scale(cloud, centers):
    distances, _ = cKDTree(cloud).query(centers, k=min(8, len(cloud)))
    if distances.ndim == 1:
        distances = distances[:, None]
    positives = np.where(distances > 1e-5, distances, np.inf).min(axis=1)
    finite = positives[np.isfinite(positives)]
    if not len(finite):
        raise ValueError("无法识别周期基底的有限原子间距。")
    return np.where(np.isfinite(positives), positives, np.median(finite))


def _ray_open(vectors, direction, scale):
    """Finite outward-ray clearance; used only to propose accessible patches."""
    vectors = vectors[np.linalg.norm(vectors, axis=1) > 1e-5]
    if not len(vectors):
        return True
    projection = vectors @ direction
    relevant = (projection > .15 * scale) & (projection < 1.75 * scale)
    perpendicular = np.linalg.norm(vectors - projection[:, None] * direction, axis=1)
    return not np.any(relevant & (perpendicular < .72 * scale))


def _lateral_directions(vectors, frame, scale):
    # Lateral clearance follows the in-plane neighbour spacing. A shorter
    # interlayer spacing must not create fictitious diagonal side access on a
    # complete square terrace.
    in_plane = vectors[np.abs(vectors @ frame[:, 2]) < .35 * scale]
    lengths = np.linalg.norm(in_plane, axis=1)
    lengths = lengths[lengths > 1e-5]
    if len(lengths):
        scale = float(lengths.min())
    angles = np.arange(24) * 2 * np.pi / 24
    directions = [np.cos(angle) * frame[:, 0] + np.sin(angle) * frame[:, 1]
                  for angle in angles]
    available = [_ray_open(vectors, direction, scale) for direction in directions]
    if not any(available) or all(available):
        return []
    start = next(index for index, flag in enumerate(available) if not flag)
    groups, current = [], []
    for offset in range(1, 25):
        index = (start + offset) % 24
        if available[index]:
            current.append(directions[index])
        elif current:
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    # Even a narrow open sector can be a vacancy-edge approach direction.
    # Keep the proposal; later contact-aware placement judges the actual pose.
    return [_unit(np.sum(group, axis=0)) for group in groups]


def _circumcircle(points):
    first, second, third = points
    matrix = 2 * np.array([second - first, third - first])
    if abs(np.linalg.det(matrix)) < 1e-12:
        return None
    rhs = np.array([second @ second - first @ first, third @ third - first @ first])
    center = np.linalg.solve(matrix, rhs)
    return center, float(np.linalg.norm(center - first))


def _regular_hole(points, scale):
    try:
        hull = ConvexHull(points)
    except QhullError:
        return False
    if len(hull.vertices) != len(points) or len(points) < 4:
        return False
    polygon = points[hull.vertices]
    edges = np.roll(polygon, -1, axis=0) - polygon
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() < .15 * scale or lengths.max() / lengths.min() > 1.35:
        return False
    if len(points) == 4:
        cosines = np.sum(edges * np.roll(edges, -1, axis=0), axis=1) / (lengths * np.roll(lengths, -1))
        return bool(np.all(np.abs(cosines) < .42))
    center = polygon.mean(axis=0)
    radii = np.linalg.norm(polygon - center, axis=1)
    return bool((radii.max() - radii.min()) < .06 * scale)


def _planar_mesh(points, scale, heights=None):
    """Merge co-circular triangle fans into real polygonal surface holes.

    A hexagonal graphene ring is one six-atom hole, not four phantom triangle
    holes connected by artificial diagonal bridges. Slight coordinate noise
    is allowed in proposing topology; this is never an equivalence criterion.
    """
    if len(points) < 3:
        return [], [], []
    try:
        mesh = Delaunay(points)
    except QhullError:
        return [], [], []
    triangles = []
    for simplex in mesh.simplices:
        first, second, third = points[simplex]
        determinant = np.linalg.det(np.array([second - first, third - first]))
        if abs(determinant) > 1e-9 * scale * scale:
            triangles.append(tuple(int(index) for index in simplex))
    edges = defaultdict(list)
    for index, triangle in enumerate(triangles):
        for first, second in ((0, 1), (1, 2), (0, 2)):
            edges[tuple(sorted((triangle[first], triangle[second])))].append(index)
    polygons, removed, artificial = [], set(), set()
    circles = [_circumcircle(points[list(triangle)]) for triangle in triangles]
    parents = list(range(len(triangles)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for edge, neighbors in edges.items():
        if len(neighbors) != 2:
            continue
        first, second = neighbors
        left, right = circles[first], circles[second]
        if left is None or right is None:
            continue
        indices = tuple(set(triangles[first]) | set(triangles[second]))
        if (
            np.linalg.norm(left[0] - right[0]) < .025 * scale
            and abs(left[1] - right[1]) < .025 * scale
            and (heights is None or np.ptp(heights[list(indices)]) < .20 * scale)
        ):
            parents[root(first)] = root(second)
    components = defaultdict(list)
    for index in range(len(triangles)):
        components[root(index)].append(index)
    for members in components.values():
        if len(members) < 2:
            continue
        indices = tuple(sorted(set().union(*(triangles[index] for index in members))))
        if not _regular_hole(points[list(indices)], scale):
            continue
        polygons.append(indices)
        removed.update(members)
        component = set(members)
        local_edges = {
            tuple(sorted((triangle[first], triangle[second])))
            for index in members for triangle in (triangles[index],)
            for first, second in ((0, 1), (1, 2), (0, 2))
        }
        artificial.update(edge for edge in local_edges
                          if len(edges[edge]) == 2 and set(edges[edge]).issubset(component))
    return (
        [triangle for index, triangle in enumerate(triangles) if index not in removed],
        list(dict.fromkeys(polygons)),
        [edge for edge in edges if edge not in artificial],
    )


def _subsurface_layers(coordinate, normal, scale, cloud, cloud_atoms, tree):
    height = float(coordinate @ normal)
    candidates = []
    for cloud_index in tree.query_ball_point(coordinate, 3.5 * scale):
        point = cloud[cloud_index]
        depth = height - float(point @ normal)
        if depth <= .25 * scale:
            continue
        offset = point - coordinate
        lateral = float(np.linalg.norm(offset - np.dot(offset, normal) * normal))
        candidates.append((depth, lateral, cloud_atoms[cloud_index]["element"]))
    candidates.sort(key=lambda item: (item[0], item[1]))
    layers = []
    for depth, lateral, symbol in candidates:
        layer = next((value for value in layers if abs(value["depth"] - depth) < .20 * scale), None)
        if layer is None:
            layer = {"depth": depth, "atoms": []}
            layers.append(layer)
        layer["atoms"].append((lateral, symbol))
    return layers[:3]


def _stacking_environment(coordinate, atoms, normal, scale, cloud, cloud_atoms, tree):
    layers = _subsurface_layers(coordinate, normal, scale, cloud, cloud_atoms, tree)
    descriptions = []
    for layer in layers[:3]:
        nearest = sorted(layer["atoms"])[:3]
        descriptions.append(
            f"depth={layer['depth']:.3f}:"
            + ",".join(f"{symbol}@r{lateral:.3f}" for lateral, symbol in nearest)
        )
    composition = Counter(atom["element"] for atom in atoms)
    return (
        "surface=" + ",".join(f"{symbol}{count}" for symbol, count in sorted(composition.items()))
        + ";subsurface=" + ("|".join(descriptions) if descriptions else "none")
    )


def _budget_features(coordinate, atoms, normal, scale, cloud, cloud_atoms, tree, *,
                     kind, face, hollow_kind, flags, coordination):
    """Coarse topology for sampling allocation, separate from measurements.

    Nearest-shell counts and quarter-spacing stacking bins tolerate small
    relaxations. Exact distances remain in environment and never create a new
    budget stratum by themselves. Off-symmetry samples inherit their parent
    patch topology through its centre rather than their random coordinates.
    """
    layers = _subsurface_layers(coordinate, normal, scale, cloud, cloud_atoms, tree)
    stacking = []
    for layer in layers:
        values = sorted(layer["atoms"])
        nearest = values[0][0]
        near_shell = [symbol for radius, symbol in values if radius <= nearest + .15 * scale]
        stacking.append({
            "offset_bin": int(np.floor(nearest / scale * 4 + .5)),
            "nearest_types": sorted(Counter(near_shell).items()),
        })
    return {
        "version": "coarse-surface-budget-1",
        "side": face, "site_type": kind, "hollow_kind": hollow_kind,
        "surface_coordination": len(atoms),
        "surface_elements": sorted(Counter(atom["element"] for atom in atoms).items()),
        "local_coordination": sorted(Counter(
            (atom["element"], int(coordination[atom["index"]])) for atom in atoms
        ).items()),
        "subsurface_topology": stacking,
        "morphology": sorted(set(flags or ()) - {"area_sample"}),
    }


def _hollow_kind(count):
    return {3: "threefold", 4: "fourfold", 6: "sixfold"}.get(count, f"{count}fold")


def _common_probe_center(positions, radii, direction):
    """Exact equal-shell intersection; a free ray alone is not multi-contact."""
    positions, direction = np.asarray(positions), np.asarray(direction)
    if len(positions) == 1:
        return positions[0]+radii[0]*direction, direction
    differences = positions[1:]-positions[0]
    if np.linalg.matrix_rank(differences, tol=1e-8) != len(positions)-1:
        return None
    rhs = radii[0]**2-radii[1:]**2+np.sum(differences**2, axis=1)
    offset = np.linalg.lstsq(2*differences, rhs, rcond=None)[0]
    height2 = radii[0]**2-np.dot(offset, offset)
    if height2 < -1e-8:
        return None
    _, _, basis = np.linalg.svd(differences, full_matrices=True)
    nullspace = basis[len(positions)-1:]
    approach = (direction @ nullspace.T) @ nullspace
    if np.linalg.norm(approach) < 1e-8:
        return None
    approach = _unit(approach)
    return positions[0]+offset+np.sqrt(max(0., height2))*approach, approach


def _probe_path(context, start, direction, radii, probe, *, query_budget=20000):
    """Verify a whole finite-particle ray or an exact periodic vacuum-exit segment.

    Near-horizontal paths that exceed the neighbor-work budget stay finite-range
    observations. Missing periodic images can never certify global accessibility.
    """
    vectors = context.cloud-start
    closest = vectors-np.maximum(0., vectors @ direction)[:, None]*direction
    if np.min(np.linalg.norm(closest, axis=1)-(radii+probe)) < -.03:
        return None
    evidence = {"method": "straight_rolling_probe-2", "probe_radius_A": probe,
                "clearance_tolerance_A": .03, "complete_pore_connectivity": False,
                "neighbor_query_budget": query_budget, "path": "continuous_outward_ray"}
    if context.particle:
        return {**evidence, "status": "verified_accessible", "obstacle_scope": "all_finite_atoms",
                "periodic_image_extent": 0}
    normal = context.normal if direction @ context.normal >= 0 else -context.normal
    projection = float(direction @ normal)
    envelope = float(np.max(context.cloud @ normal+radii+probe))
    distance = max(0., envelope-float(start @ normal))/projection if projection > 1e-8 else np.inf
    radius = distance/2+float(radii.max())+probe
    extents = np.ceil(2*radius*np.linalg.norm(np.linalg.inv(context.cell), axis=0))+3 if np.isfinite(radius) else None
    estimate = np.prod(extents[context.pbc])*len(context.slab) if extents is not None else np.inf
    if estimate > query_budget:
        return {**evidence, "status": "finite_range_accessible", "obstacle_scope": "finite_periodic_cloud",
                "periodic_image_extent": 2, "global_verification": "neighbor_work_budget_or_no_planar_exit"}
    from .geometry import GeometryLattice, _radii
    lattice = GeometryLattice(context.cell, pbc=context.pbc)
    fractions, _, indices, _ = lattice.get_points_in_sphere(
        context.original.frac_coords, start+distance/2*direction, radius, zip_results=False)
    vectors = fractions @ context.cell-start
    closest = vectors-np.clip(vectors @ direction, 0., distance)[:, None]*direction
    atom_radii = _radii([s.specie.symbol for s in context.original])
    if np.min(np.linalg.norm(closest, axis=1)-(atom_radii[indices]+probe), initial=np.inf) < -.03:
        return None
    return {**evidence, "status": "verified_accessible", "obstacle_scope": "all_images_intersecting_vacuum_exit_segment",
            "vacuum_exit_distance_A": distance, "neighbor_images_checked": len(indices)}


def enumerate_spatial_sites(slab, site_types=("ontop", "bridge", "hollow"), *, side="top", cancel_event=None):
    """Finite local 3D patches with an explicit straight rolling-probe path.

    Uses original atom/image endpoints, not a convex envelope or highest layer.
    A clear straight path is sufficient access evidence, never proof of complete
    pore connectivity. Periodic a/b clouds and nonperiodic particles share this
    proposal algorithm and the downstream contact engine.
    """
    from .site_backends import _Context, merge_sites
    from .geometry import _radii
    context = _Context(slab, [], sides=("top", "bottom") if side == "both" else (side,))
    cloud, atoms = context.cloud, context.cloud_atoms
    radii = _radii([a["element"] for a in atoms])
    probe = 1.2
    candidates = {(i,) for i, a in enumerate(atoms) if context.central(a["coordinate"])}
    try:
        centered = cloud-cloud.mean(axis=0)
        _, singular, basis = np.linalg.svd(centered, full_matrices=False)
        rank = int(np.count_nonzero(singular > 1e-6))
        if rank >= 2 and len(cloud) > rank:
            mesh = Delaunay(centered @ basis[:rank].T)
            for simplex in mesh.simplices:
                for count in (2, 3):
                    for patch in combinations(sorted(simplex), count):
                        if context.central(cloud[list(patch)].mean(axis=0)):
                            candidates.add(patch)
    except QhullError:
        pass
    # Edges also cover isolated dimers and patches absent from Delaunay.
    for first, second in context.tree.query_pairs(1.4 * 2 * radii.max()):
        if context.central((cloud[first]+cloud[second])/2):
            candidates.add((first, second))
    _, frame = surface_frame(slab)
    grid = [np.array(v, dtype=float) @ frame.T for v in product((-1, 0, 1), repeat=3) if any(v)]
    result = []
    for number, patch in enumerate(sorted(candidates, key=lambda p: (len(p), p))):
        if number % 32 == 0 and cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("三维位点枚举已取消。")
        kind = "ontop" if len(patch) == 1 else "bridge" if len(patch) == 2 else "hollow"
        if kind not in site_types:
            continue
        ids = list(patch)
        positions = cloud[ids]
        if len(ids) == 3 and np.linalg.matrix_rank(positions-positions.mean(axis=0), tol=1e-8) < 2:
            continue
        if any(np.linalg.norm(cloud[i]-cloud[j]) > 1.45 * (radii[i]+radii[j]) for i, j in combinations(ids, 2)):
            continue
        center = positions.mean(axis=0)
        nearby = cloud[context.tree.query_ball_point(center, 3 * context.scale)]-center
        nearby = nearby[np.linalg.norm(nearby, axis=1) > 1e-6]
        directions = list(grid) if len(patch) < 3 else []
        if len(nearby):
            directions.append(-np.sum(nearby/np.linalg.norm(nearby, axis=1)[:, None], axis=0))
        if len(patch) == 3:
            normal = np.cross(positions[1]-positions[0], positions[2]-positions[0])
            directions.extend((normal, -normal))
        unique, evidence, partial = [], [], []
        for direction in directions:
            if np.linalg.norm(direction) < 1e-8:
                continue
            direction = _unit(direction)
            if any(np.dot(direction, prior) > .999 for prior in unique):
                continue
            if not context.particle:
                if side == "top" and direction @ context.normal < -1e-8:
                    continue
                if side == "bottom" and direction @ context.normal > 1e-8:
                    continue
            relative = positions-center
            along = relative @ direction
            lateral2 = np.sum(relative**2, axis=1)-along**2
            shell2 = (radii[ids]+probe)**2-lateral2
            if np.any(shell2 < 0):
                continue
            height = float(np.max(along+np.sqrt(shell2)))
            start = center+height*direction
            partial_start = start.copy()
            path = _probe_path(context, start, direction, radii, probe)
            joint = _common_probe_center(positions, radii[ids]+probe, direction)
            if joint is not None:
                start, approach = joint
                wrong_side = not context.particle and ((side == "top" and approach @ context.normal < -1e-8)
                    or (side == "bottom" and approach @ context.normal > 1e-8))
                joint_path = None if wrong_side else _probe_path(context, start, approach, radii, probe)
            else:
                joint_path = None
            if joint_path is None:
                if path is None:
                    continue
                gaps = np.linalg.norm(partial_start-positions, axis=1)-(radii[ids]+probe)
                partial.append((direction, path, {"topology": "valid_local_patch", "common_contact": "not_verified",
                    "reason": "no_shared_probe_sphere" if joint is None else "shared_probe_path_blocked_or_wrong_side",
                    "basis": "one_sphere_must_touch_all_targets;probe_is_not_adsorbate", "endpoint_gaps_A": gaps.tolist()}))
                continue
            if any(np.dot(approach, prior) > .999 for prior in unique):
                continue
            residual = np.abs(np.linalg.norm(start-positions, axis=1)-(radii[ids]+probe))
            unique.append(approach)
            evidence.append({"sources": ["spatial"], "normal": approach.tolist(), "label": "spatial_probe",
                "accessibility": joint_path, "quality": {"topology": "valid_local_patch", "common_contact": "verified_for_probe",
                    "contact_residual_max_A": float(residual.max()), "probe_center_A": start.tolist(),
                    "basis": "exact_shared_sphere;not_adsorbate_or_energy_validation"}, "flags": []})
        if not unique and partial:
            # Retain explicitly unverified proposals for adsorbate-specific
            # exploration, without promoting shielded endpoints to exposed atoms.
            for direction, path, quality in partial:
                if any(np.dot(direction, prior) > .999 for prior in unique):
                    continue
                unique.append(direction)
                evidence.append({"sources": ["spatial"], "normal": direction.tolist(), "label": "spatial_probe_partial",
                    "accessibility": path, "quality": quality, "flags": ["multi_endpoint_contact_unverified"]})
        if not unique:
            continue
        face = "bottom" if not context.particle and np.mean(unique, axis=0) @ context.normal < 0 else "top"
        record = context.record(center, [atoms[i] for i in ids], face, "spatial", direction=unique[0])
        for observation in evidence:
            if "probe_center_A" in observation["quality"]:
                observation["quality"]["probe_center_A"] = (np.asarray(observation["quality"]["probe_center_A"])
                    +record["coordinate"]-center).tolist()
        verified = any(e["quality"]["common_contact"] == "verified_for_probe" for e in evidence)
        record.update(normals=unique, normal_labels=[e["label"] for e in evidence],
            direction_evidence=[{"normal": list(n), "observations": [e]} for n, e in zip(unique, evidence, strict=True)],
            quality={"topology": "valid_local_patch", "common_contact": "verified_for_probe" if verified else "not_verified"},
            coverage="finite_local_3D_patches;not_exhaustive",
            flags=sorted(set(record.get("flags", [])+["spatial_probe_accessible"]
                             +([] if verified else ["multi_endpoint_contact_unverified"]))))
        result.append(record)
    exposed = sorted({a["index"] for s in result if s["quality"]["common_contact"] == "verified_for_probe" for a in s["surface_atoms"]})
    for site in result:
        site["exposed_surface_indices"] = exposed
    return merge_sites(slab, result)


def enumerate_periodic_sites(
    slab, site_types=("ontop", "bridge", "hollow"), *,
    off_symmetry=2, seed=61453, side="top", cancel_event=None,
):
    """Propose periodic sites; preserve separate top/side directions.

    off_symmetry is the mean extra samples per local patch (zero disables).
    Periodic images are lattice a/b only. Enclosed pores, arbitrary overhangs
    and complex channels require a specified search region or a dedicated
    surface mesh beyond this finite heuristic.
    """
    if side not in {"top", "bottom", "both"}:
        raise ValueError("surface side 必须是 top、bottom 或 both。")
    if isinstance(off_symmetry, bool) or int(off_symmetry) != off_symmetry or off_symmetry < 0:
        raise ValueError("off_symmetry 必须是非负整数。")
    selected = tuple(dict.fromkeys(site_types))
    if not selected or any(value not in {"ontop", "bridge", "hollow", "off_symmetry"} for value in selected):
        raise ValueError("位点类型必须是 ontop、bridge、hollow 或 off_symmetry。")
    def check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("表面位点枚举已取消。")

    check_cancel()
    if not any(slab.lattice.pbc):
        return enumerate_spatial_sites(slab, site_types, side=side, cancel_event=cancel_event)
    original = slab
    slab = unwrap_slab(slab)
    global_normal, frame = surface_frame(slab)
    if not np.isfinite(slab.cart_coords).all():
        raise ValueError("基底坐标必须是有限数。")
    # Tile a reduced in-plane primitive lattice, not a fixed range of the
    # original basis: a highly sheared input may need images such as (-100,1).
    reduced, reduction = minkowski_reduce(slab.lattice.matrix, pbc=(True, True, False))
    reduced = np.asarray(reduced)
    reduced_inverse = np.linalg.inv(reduced)
    reduction = np.asarray(reduction, dtype=int)
    reduced_fractional = slab.cart_coords @ reduced_inverse
    base_shifts = np.zeros((len(slab), 3), dtype=int)
    base_shifts[:, :2] = -np.floor(reduced_fractional[:, :2] + 1e-8).astype(int)
    base_images = base_shifts @ reduction
    centers = slab.cart_coords + base_images @ slab.lattice.matrix
    cloud_coords, cloud_atoms, center_atoms = [], [], {}
    unwrapped_images = np.rint(slab.frac_coords - original.frac_coords).astype(int)
    for ix, iy in product(range(-2, 3), range(-2, 3)):
        shift = np.array([ix, iy, 0]) @ reduction
        for index, site in enumerate(slab):
            image = unwrapped_images[index] + base_images[index] + shift
            coordinate = original[index].coords + image @ slab.lattice.matrix
            cloud_coords.append(coordinate)
            atom = {
                "index": index, "image": image.tolist(), "coordinate": coordinate,
                "element": site.specie.symbol,
            }
            cloud_atoms.append(atom)
            if ix == iy == 0:
                center_atoms[index] = atom
    cloud = np.array(cloud_coords)
    tree = cKDTree(cloud)
    scales = _nearest_scale(cloud, centers)
    scale = float(np.median(scales))
    coordination = []
    for index, center in enumerate(centers):
        distances = np.linalg.norm(cloud[tree.query_ball_point(center, 1.25 * scales[index])] - center, axis=1)
        coordination.append(int(np.count_nonzero(distances > 1e-5)))
    sides = ("top", "bottom") if side == "both" else (side,)
    random = np.random.default_rng(seed)
    result, keys = [], {}
    exposed_indices_by_side = {}

    def add(kind, coordinate, atoms, normals, labels, face, *, area=0.0, hollow_kind=None, flags=None):
        coordinate = np.asarray(coordinate, dtype=float)
        fractional = slab.lattice.get_fractional_coords(coordinate)
        image_shift = np.array([int(np.floor(fractional[0] + 1e-8)),
                                int(np.floor(fractional[1] + 1e-8)), 0])
        coordinate = coordinate - image_shift @ slab.lattice.matrix
        actual_atoms = []
        for atom in atoms:
            image = np.asarray(atom["image"], dtype=int) - image_shift
            actual_atoms.append({
                "index": atom["index"], "image": image.tolist(),
                "coordinate": original[atom["index"]].coords + image @ slab.lattice.matrix,
                "element": atom["element"],
            })
        identity = physical_site_key({"side": face, "site_type": kind,
                                      "surface_atoms": actual_atoms, "coordinate": coordinate})
        pairs = []
        for vector, label in zip(normals, labels, strict=True):
            vector = _unit(vector)
            if not any(np.dot(vector, prior[0]) > .999 for prior in pairs):
                pairs.append((vector, label))
        if identity in keys:
            prior = result[keys[identity]]
            for vector, label in pairs:
                if not any(np.dot(vector, previous) > .999 for previous in prior["normals"]):
                    prior["normals"].append(vector)
                    prior["normal_labels"].append(label)
            return
        if not pairs:
            return
        normal = global_normal if face == "top" else -global_normal
        descriptor_fractional = coordinate @ reduced_inverse
        descriptor_shift = np.array([int(np.floor(descriptor_fractional[0] + 1e-8)),
                                     int(np.floor(descriptor_fractional[1] + 1e-8)), 0])
        descriptor_coordinate = coordinate - descriptor_shift @ reduced
        patch_center = np.mean([atom["coordinate"] for atom in actual_atoms], axis=0)
        patch_fractional = patch_center @ reduced_inverse
        patch_shift = np.array([int(np.floor(patch_fractional[0] + 1e-8)),
                                int(np.floor(patch_fractional[1] + 1e-8)), 0])
        budget_coordinate = patch_center - patch_shift @ reduced
        budget_features = _budget_features(
            budget_coordinate, actual_atoms, normal, scale, cloud, cloud_atoms, tree,
            kind=kind, face=face, hollow_kind=hollow_kind, flags=flags, coordination=coordination,
        )
        record = {
            "site_type": kind, "site_index": 0, "coordinate": coordinate,
            "normals": [value[0] for value in pairs],
            "normal_labels": [value[1] for value in pairs],
            "side": face, "surface_atoms": actual_atoms,
            "environment": f"side={face};" + _stacking_environment(
                descriptor_coordinate, actual_atoms, normal, scale, cloud, cloud_atoms, tree
            ),
            "budget_group": json.dumps(budget_features, ensure_ascii=False, sort_keys=True,
                                       separators=(",", ":")),
            "budget_features": budget_features,
            "area": float(area), "coverage": "finite_periodic_geometric_heuristic",
            "flags": list(flags or []), "identity_version": IDENTITY_VERSION,
        }
        if hollow_kind is not None:
            record["hollow_kind"] = hollow_kind
        keys[identity] = len(result)
        result.append(record)

    for face in sides:
        outward = global_normal if face == "top" else -global_normal
        height = slab.cart_coords @ outward
        middle = (height.max() + height.min()) / 2
        exposed, side_normals = [], {}
        for index, center in enumerate(centers):
            if index % 128 == 0:
                check_cancel()
            local = cloud[tree.query_ball_point(center, 2.8 * scales[index])] - center
            upward = _ray_open(local, outward, scales[index])
            lateral = _lateral_directions(local, frame, scales[index]) if height[index] >= middle - .1 * scale else []
            if upward:
                exposed.append(index)
            if upward or lateral:
                side_normals[index] = lateral
                if "ontop" in selected:
                    atom = center_atoms[index]
                    add("ontop", center, [atom], ([outward] if upward else []) + lateral,
                        ([face] if upward else []) + ["side"] * len(lateral),
                        face, flags=["edge_exposed"] if lateral else [])
        check_cancel()
        exposed_indices_by_side[face] = set(side_normals)
        exposed = set(exposed)
        mesh_indices = [index for index, atom in enumerate(cloud_atoms) if atom["index"] in exposed]
        if not mesh_indices:
            continue
        mesh_coords = cloud[mesh_indices]
        projected = mesh_coords @ frame[:, :2]
        order = np.argsort(-(mesh_coords @ outward), kind="stable")
        unique, chosen = set(), []
        for position in order:
            identity = tuple(np.round(projected[position], 6))
            if identity not in unique:
                chosen.append(position)
                unique.add(identity)
        mesh_indices = [mesh_indices[position] for position in chosen]
        mesh_coords = cloud[mesh_indices]
        projected = mesh_coords @ frame[:, :2]
        triangles, quads, edges = _planar_mesh(projected, scale, mesh_coords @ outward)
        patches = []
        patch_normals = defaultdict(list)
        for vertices, kind in [(value, "threefold") for value in triangles] + [
            (value, _hollow_kind(len(value))) for value in quads
        ]:
            check_cancel()
            positions = mesh_coords[list(vertices)]
            coordinate = positions.mean(axis=0)
            frac = coordinate @ reduced_inverse
            if not (-1e-7 <= frac[0] < 1 - 1e-7 and -1e-7 <= frac[1] < 1 - 1e-7):
                continue
            atoms = [cloud_atoms[mesh_indices[index]] for index in vertices]
            _, _, basis = np.linalg.svd(positions - coordinate, full_matrices=False)
            patch_normal = _unit(basis[-1])
            if np.dot(patch_normal, outward) < 0:
                patch_normal = -patch_normal
            if len(vertices) == 3:
                area = np.linalg.norm(np.cross(positions[1] - positions[0], positions[2] - positions[0])) / 2
            else:
                polygon = positions[ConvexHull(projected[list(vertices)]).vertices]
                area = sum(np.linalg.norm(np.cross(polygon[i] - polygon[0], polygon[i + 1] - polygon[0])) / 2
                           for i in range(1, len(polygon) - 1))
            normals, labels = [patch_normal], [face + "_patch"]
            for first in vertices:
                if "ontop" in selected:
                    atom = cloud_atoms[mesh_indices[first]]
                    add("ontop", mesh_coords[first], [atom], [patch_normal], ["local_patch"], face)
                for second in vertices:
                    if first < second:
                        patch_normals[(first, second)].append(patch_normal)
            for atom in atoms:
                for direction in side_normals.get(atom["index"], []):
                    if not any(np.dot(direction, value) > .94 for value in normals):
                        normals.append(direction)
                        labels.append("side")
            flags = ["nonplanar_or_step_patch"] if np.ptp(positions @ outward) > .25 * scale else []
            if "hollow" in selected:
                add("hollow", coordinate, atoms, normals, labels, face, area=area, hollow_kind=kind, flags=flags)
            patches.append((vertices, positions, atoms, normals, labels, area, flags))
        if "bridge" in selected:
            for first, second in edges:
                check_cancel()
                positions = mesh_coords[[first, second]]
                coordinate = positions.mean(axis=0)
                frac = coordinate @ reduced_inverse
                if not (-1e-7 <= frac[0] < 1 - 1e-7 and -1e-7 <= frac[1] < 1 - 1e-7):
                    continue
                atoms = [cloud_atoms[mesh_indices[index]] for index in (first, second)]
                normals = patch_normals.get(tuple(sorted((first, second))), []) or [outward]
                labels = [face + "_patch"] * len(normals)
                for atom in atoms:
                    for direction in side_normals.get(atom["index"], []):
                        if not any(np.dot(direction, value) > .94 for value in normals):
                            normals.append(direction)
                            labels.append("side")
                flags = ["long_delaunay_edge"] if np.linalg.norm(positions[1] - positions[0]) > 1.65 * scale else []
                add("bridge", coordinate, atoms, normals, labels, face, flags=flags)
        # Independently tessellate exposed side-wall patches. A terrace/side
        # edge is not replaced by a single averaged slanted normal. Nearby
        # lower atoms in the same wall plane remain real patch endpoints even
        # if their own upward ray is occluded by the upper terrace.
        for index, directions in side_normals.items():
            check_cancel()
            center = centers[index]
            nearby = tree.query_ball_point(center, 2.1 * scales[index])
            for direction in directions:
                wall_indices = [
                    cloud_index for cloud_index in nearby
                    if abs(np.dot(cloud[cloud_index] - center, direction)) < .22 * scales[index]
                    and float(cloud[cloud_index] @ outward) >= middle - .1 * scale
                ]
                if len(wall_indices) < 2:
                    continue
                wall = cloud[wall_indices]
                tangent = _unit(np.cross(outward, direction))
                wall_projected = np.column_stack((wall @ tangent, wall @ outward))
                wall_triangles, wall_quads, wall_edges = _planar_mesh(wall_projected, scale)
                if not wall_edges and len(wall_indices) == 2:
                    wall_edges = [(0, 1)]
                if "bridge" in selected:
                    for first, second in wall_edges:
                        positions = wall[[first, second]]
                        if np.linalg.norm(positions[1] - positions[0]) > 1.65 * scale:
                            continue
                        coordinate = positions.mean(axis=0)
                        if np.linalg.norm(coordinate - center) > 1.1 * scale:
                            continue
                        atoms = [cloud_atoms[wall_indices[value]] for value in (first, second)]
                        add("bridge", coordinate, atoms, [direction], ["side"], face,
                            flags=["side_patch"])
                for vertices, kind in [(value, "threefold") for value in wall_triangles] + [
                    (value, _hollow_kind(len(value))) for value in wall_quads
                ]:
                    positions = wall[list(vertices)]
                    coordinate = positions.mean(axis=0)
                    if np.linalg.norm(coordinate - center) > 1.1 * scale:
                        continue
                    atoms = [cloud_atoms[wall_indices[value]] for value in vertices]
                    area = float(ConvexHull(wall_projected[list(vertices)]).volume)
                    if "hollow" in selected:
                        add("hollow", coordinate, atoms, [direction], ["side"], face,
                            area=area, hollow_kind=kind, flags=["side_patch"])
                    patches.append((vertices, positions, atoms, [direction], ["side"], area,
                                    ["side_patch"]))
        if off_symmetry:
            areas = [patch[5] for patch in patches if patch[5] > 0]
            median_area = float(np.median(areas)) if areas else 1.0
            for vertices, positions, atoms, normals, labels, area, flags in patches:
                check_cancel()
                count = max(1, min(4 * int(off_symmetry),
                                   int(np.ceil(off_symmetry * area / median_area - 1e-8))))
                if flags:
                    count += 1
                for _ in range(count):
                    weights = random.dirichlet(np.ones(len(vertices)))
                    add("off_symmetry", weights @ positions, atoms, normals, labels, face,
                        area=area, flags=["area_sample", *flags])
    exposed_by_side = {
        face: sorted(exposed_indices_by_side.get(face, set())
                     | {atom["index"] for record in result if record["side"] == face
                        for atom in record["surface_atoms"]})
        for face in sides
    }
    counts = Counter()
    for record in result:
        record["exposed_surface_indices"] = exposed_by_side[record["side"]]
        counts[record["site_type"]] += 1
        record["site_index"] = counts[record["site_type"]]
    return result
