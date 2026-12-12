"""Contact-aware screening and bounded repair of individual geometric poses.

Empirical contact priors are flags, never a proof of bonding or stability.
There is no global surface-height rejection. Expected contacts cannot exempt
extreme interface overlap; less extreme short contacts remain annotated.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from ase.data import atomic_numbers, vdw_radii
from scipy.spatial.transform import Rotation

from adsorption_support.geometry import _radii, GeometryLattice
from adsorption_support.chemistry import chemical_anchor_rejection
from adsorption_support.orientation import repaired_orientation
from .contact_quality import target_metrics, VERSION as CONTACT_QUALITY_VERSION


# Conservative geometry guard, versioned in pipeline metadata. This is not a
# chemical bond-length cutoff or a fitted adsorption-stability threshold.
EXTREME_OVERLAP_RADIUS_FRACTION = .35


def check_substrate_distances(slab):
    """Reject only extreme nuclear overlap, including periodic copies."""
    radii = _radii([site.specie.symbol for site in slab])
    centers, neighbors, images, distances = slab.get_neighbor_list(
        2 * radii.max() * EXTREME_OVERLAP_RADIUS_FRACTION)
    limits = EXTREME_OVERLAP_RADIUS_FRACTION * (radii[centers] + radii[neighbors])
    bad = np.flatnonzero(((centers != neighbors) | np.any(images != 0, axis=1))
                         & (distances < limits - 1e-8))
    if bad.size:
        k = bad[np.argmin(distances[bad])]
        raise ValueError(
            f"基底原子 #{centers[k]+1} 与 #{neighbors[k]+1}（镜像 {images[k].astype(int).tolist()}）"
            f"严重重叠或重合，距离 {distances[k]:.5f} Å。请检查重复原子、晶胞和单位。")
    return radii


def _internal_overlap(coords, radii):
    internal = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
    np.fill_diagonal(internal, np.inf)
    bad = internal < EXTREME_OVERLAP_RADIUS_FRACTION * (radii[:, None] + radii[None, :]) - 1e-8
    if np.any(bad):
        i, j = np.unravel_index(np.where(bad, internal, np.inf).argmin(), internal.shape)
        return int(i), int(j), float(internal[i, j])
    return None


def check_molecule_distances(molecule):
    """Check an input before conformer generation or rigid repairs can hide a unit error."""
    overlap = _internal_overlap(molecule.cart_coords, _radii([site.specie.symbol for site in molecule]))
    if overlap:
        i, j, distance = overlap
        raise ValueError(f"分子内部原子 #{i+1} 与 #{j+1} 严重重叠，距离 {distance:.5f} Å。"
                         "请检查坐标单位（Å）及重复原子。")


@lru_cache(maxsize=128)
def _image_radii(symbols):
    numbers = [atomic_numbers[s] for s in symbols]
    radii = tuple(float(vdw_radii[n]) if n < len(vdw_radii) else np.nan for n in numbers)
    # Use the same fallback as the weak contact prior when either radius is missing.
    maximum = max(r for r in radii if np.isfinite(r)) if any(np.isfinite(radii)) else 0.
    if not all(np.isfinite(radii)):
        maximum = max(maximum, 1.45 * _radii(symbols).max())
    return radii, maximum


def periodic_export_screen(slab, options):
    """Use the actual fully periodic POSCAR cell for particle export checks."""
    if options.geometry_mode != "particle":
        return None
    from pymatgen.core import Lattice, Structure
    periodic = Structure(Lattice(slab.lattice.matrix), slab.species, slab.cart_coords,
                         coords_are_cartesian=True, site_properties=slab.site_properties)
    return ContactScreen(periodic, options)


class ContactScreen:
    def __init__(self, slab, options):
        self.slab = slab
        self.options = options
        self.distance_lattice = GeometryLattice(slab.lattice.matrix, pbc=slab.lattice.pbc)
        self.molecular_analysis = None
        self.surface_analysis = None
        if (not np.all(np.isfinite(slab.lattice.matrix))
                or abs(np.linalg.det(slab.lattice.matrix)) < 1e-8
                or not np.all(np.isfinite(slab.cart_coords))):
            raise ValueError("基底含无效晶胞或非有限坐标。")
        self.radii = check_substrate_distances(slab)
        self.surface_frac = np.array(slab.frac_coords, copy=True)
        self.surface_coords = np.array(slab.cart_coords, copy=True)
        self.search_coords = np.ascontiguousarray(slab.lattice.get_cartesian_coords(self.surface_frac))
        self.surface_elements = [site.specie.symbol for site in slab]
        self.repair_stop_reason = None
        self.diagnostics = {"version": "screening-work-1", "evaluations": 0,
                            "neighbor_batch_requests": 0, "neighbor_query_centers": 0}
        if getattr(options, "geometry_mode", "slab") == "particle" and all(slab.lattice.pbc):
            centers, neighbors, images, distances = slab.get_neighbor_list(2*self.radii.max()*options.collision_scale)
            translated = np.any(images != 0, axis=1)
            limits = options.collision_scale*(self.radii[centers]+self.radii[neighbors])
            if np.any(translated & (distances < limits-1e-8)):
                raise ValueError("颗粒基底在导出晶胞中与周期副本重叠；请增加晶胞真空。")

    def _neighbors(self, points, centers, radius):
        """Same periodic kernel as pymatgen, queried once for all centers."""
        self.diagnostics["neighbor_batch_requests"] += 1
        self.diagnostics["neighbor_query_centers"] += len(centers)
        try:
            from pymatgen.optimization.neighbors import find_points_in_spheres
        except ImportError:
            fractional = self.slab.lattice.get_fractional_coords(points)
            for i, center in enumerate(centers):
                for _, distance, j, image in self.slab.lattice.get_points_in_sphere(fractional, center, radius):
                    yield i, distance, j, image
            return
        indices, neighbors, images, distances = find_points_in_spheres(
            all_coords=np.ascontiguousarray(points), center_coords=np.ascontiguousarray(centers),
            r=float(radius), pbc=np.ascontiguousarray(self.slab.lattice.pbc, dtype=np.int64),
            lattice=np.ascontiguousarray(self.slab.lattice.matrix), tol=1e-8)
        yield from zip(indices, distances, neighbors, images, strict=True)

    def evaluate(self, coords, symbols, contacts):
        self.diagnostics["evaluations"] += 1
        coords = np.asarray(coords, dtype=float)
        metrics = {"min_surface_distance": None, "min_image_distance": None,
                   "closest_self_image": None, "contact_distances": [], "contact_deviation": 0.0,
                   "hydrogen_bond_angles": [], "nearest_pair": None,
                   "nearest_unexpected_pair": None, "additional_close_contacts": [],
                   "geometry_valid": False, "contact_status": "not_evaluated",
                   "contact_quality_version": CONTACT_QUALITY_VERSION,
                   "contact_assessments": []}
        flags = []
        if coords.shape != (len(symbols), 3) or not np.all(np.isfinite(coords)):
            return "invalid", flags, metrics
        radii = _radii(symbols)
        frac = self.slab.lattice.get_fractional_coords(coords)
        distances = self.distance_lattice.get_all_distances(frac, self.surface_frac)
        metrics["min_surface_distance"] = float(distances.min())
        nearest_i, nearest_j = np.unravel_index(np.argmin(distances), distances.shape)
        distance, image = self.distance_lattice.get_distance_and_image(frac[nearest_i], self.surface_frac[nearest_j])

        def pair_record(i, j, image, distance):
            return {"molecule_index": int(i), "surface_index": int(j),
                    "molecule_element": symbols[i], "surface_element": self.surface_elements[j],
                    "image": [int(value) for value in image], "distance": float(distance)}

        metrics["nearest_pair"] = pair_record(nearest_i, nearest_j, image, distance)
        if distances.min() < 1e-4:
            return "nuclear_coincidence", flags, metrics
        radius_ratios = distances / (radii[:, None] + self.radii[None, :])
        metrics["min_surface_radius_ratio"] = float(radius_ratios.min())
        extreme_overlap = np.any(radius_ratios < EXTREME_OVERLAP_RADIUS_FRACTION - 1e-8)
        internal = _internal_overlap(coords, radii)
        expected = set()
        metrics.update(target_metrics(self.slab, coords, contacts))
        flags.extend(metrics["contact_flags"])
        expected = {(int(edge["molecule_index"]), int(edge["surface_index"]),
                     tuple(int(v) for v in edge.get("image", (0, 0, 0)))) for edge in contacts}
        nearest = metrics["nearest_pair"]
        nearest["is_expected"] = (nearest["molecule_index"], nearest["surface_index"], tuple(nearest["image"])) in expected
        overlap = False
        # Query all atoms together while keeping every image, including a
        # second short image when the nearest one is an expected contact.
        limit = float(radii.max() + self.radii.max()) + 1e-6
        for i, distance, j, image in self._neighbors(self.search_coords, coords, limit):
            key = (int(i), int(j), tuple(int(v) for v in image))
            if key not in expected and distance < radii[i] + self.radii[j] - 1e-8:
                metrics["additional_close_contacts"].append(pair_record(i, int(j), image, distance))
            if (distance < self.options.collision_scale * (radii[i] + self.radii[j]) - 1e-8
                    and key not in expected):
                overlap = True
        if metrics["additional_close_contacts"]:
            metrics["additional_close_contacts"].sort(key=lambda item: (item["distance"], item["molecule_index"], item["surface_index"], item["image"]))
            metrics["nearest_unexpected_pair"] = {
                **metrics["additional_close_contacts"][0], "scope": "within_covalent_radius_sum",
            }
            flags.append("additional_close_contact")
        # Search all image translations inside the overlap radius. This also
        # catches self-images of an atom in an extremely small periodic cell.
        vdw, max_weak = _image_radii(tuple(symbols))
        hard_scale = max(EXTREME_OVERLAP_RADIUS_FRACTION, self.options.collision_scale)
        cutoff = 2 * max(max_weak, radii.max() * hard_scale)
        image_min = np.inf
        periodic_overlap = False
        image_warning = False
        mobile = self.slab.lattice.get_cartesian_coords(frac)
        for i, distance, j, image in self._neighbors(mobile, coords, cutoff + 1e-6):
            if image[0] or image[1] or image[2]:
                if distance < image_min:
                    image_min = float(distance)
                    metrics["closest_self_image"] = {
                        "atom_pair": [int(i)+1, int(j)+1], "image": [int(v) for v in image],
                        "distance": image_min}
                weak = vdw[i] + vdw[j]
                if not np.isfinite(weak):
                    weak = 1.45 * (radii[i] + radii[j])
                if distance < weak - 1e-8:
                    image_warning = True
                if distance < hard_scale * (radii[i] + radii[j]) - 1e-8:
                    periodic_overlap = True
        metrics["min_image_distance"] = float(image_min) if np.isfinite(image_min) else None
        if internal:
            flags.append("extreme_internal_overlap")
            return ("nuclear_coincidence" if internal[2] < 1e-4 else "collision"), sorted(set(flags)), metrics
        if image_min < 1e-4:
            return "nuclear_coincidence", flags, metrics
        if periodic_overlap:
            flags.append("periodic_copy_contact")
            return "periodic_collision", sorted(set(flags)), metrics
        if image_warning:
            flags.append("periodic_image_close_contact")
        if extreme_overlap:
            flags.append("extreme_interface_overlap")
            return "extreme_interface_overlap", sorted(set(flags)), metrics
        if overlap:
            flags.append("unintended_interface_overlap")
            return "collision", sorted(set(flags)), metrics
        metrics["geometry_valid"] = True
        return None, sorted(set(flags)), metrics

    def final_variants(self, pose, symbols, *, molecule=None, export_screen=None):
        """Shared production/audit gate after repairs, including export images."""
        for variant in self.variants(pose, symbols, molecule=molecule):
            if export_screen is not None and variant["reason"] is None:
                reason, flags, metrics = export_screen.evaluate(variant["coords"], symbols, variant["contacts"])
                for key in ("min_image_distance", "closest_self_image"):
                    variant["metrics"][key] = metrics[key]
                if "periodic_image_close_contact" in flags:
                    variant["flags"] = sorted(set(variant["flags"] + ["periodic_image_close_contact"]))
                if reason is not None:
                    variant["reason"] = "periodic_collision"
                    variant["flags"] = sorted(set(variant["flags"]+flags+["particle_export_periodic_overlap"]))
            yield variant

    def variants(self, pose, symbols, *, molecule=None):
        """A repair succeeds only with valid geometry and all target contacts.

        Geometry-only outcomes remain explicit exploratory candidates. Existing
        rigid/torsion contact fits share the fit-work budget and fixed-atom guards.
        """
        self.repair_stop_reason = None
        coords = np.asarray(pose["coords"], dtype=float)
        contacts = pose.get("contacts", [])
        reason, flags, metrics = self.evaluate(coords, symbols, contacts)
        chemical_reason = chemical_anchor_rejection(pose, self.molecular_analysis, self.surface_analysis)
        if chemical_reason:
            reason = chemical_reason
            flags.append(chemical_reason)
        original = dict(pose, reason=reason, flags=sorted(set(pose.get("flags", []) + flags)),
                        metrics=metrics, repair=None)
        fixed_internal = pose.get("internal_proposal", {}).get("constraint") in {
            "contact_atoms_fixed_exactly", "all_heavy_atoms_and_contact_H_fixed"}
        if fixed_internal and (reason is not None or metrics["contact_status"] not in {"contact_preserved", "no_target_contacts"}):
            original["flags"].append("fixed_internal_repair_disabled")
        yield original
        if "extreme_internal_overlap" in flags:
            return
        if fixed_internal:
            # A rigid repair would silently violate the proposal's fixed-atom
            # contract. Keep/reject this proposal at its actual coordinates.
            return
        if reason not in (None, "collision", "periodic_collision", "extreme_interface_overlap"):
            return
        if reason is None and metrics["contact_status"] in {"contact_preserved", "no_target_contacts"}:
            return
        normal = np.array(pose["normal"], dtype=float)
        normal /= np.linalg.norm(normal)
        anchors = sorted({int(edge["molecule_index"]) for edge in contacts})
        center = coords[anchors].mean(axis=0) if anchors else coords.mean(axis=0)
        axis = normal
        if len(anchors) == 1 and len(coords) > 1 and pose.get("mode", {}).get("kind", "single") == "single":
            reference = next(vector for vector in self.slab.lattice.matrix
                             if np.linalg.norm(np.cross(normal, vector)) > 1e-8)
            axis = np.cross(normal, reference)
            axis /= np.linalg.norm(axis)
        motions = [(shift, angle) for shift in (.25, .5, .8) for angle in (0., 10., -10.)]
        for shift, angle in motions:
            matrix = Rotation.from_rotvec(np.deg2rad(angle) * axis).as_matrix()
            moved = (coords - center) @ matrix.T + center + shift * normal
            fitting = None
            new_reason, new_flags, new_metrics = self.evaluate(moved, symbols, contacts)
            already_valid = new_reason is None and new_metrics["contact_status"] in {"contact_preserved", "no_target_contacts"}
            if contacts and not already_valid:
                from .flexible import fit_contact_torsions
                from .binding import _graph
                from .runtime_budget import FitBudgetExceeded
                graph = _graph(molecule) if molecule is not None and getattr(self.options, "joint_torsions", False) else None
                try:
                    moved, fitting = fit_contact_torsions(moved, graph, contacts, self.slab, normal,
                        allow_rigid=True, max_evaluations=getattr(self.options, "torsion_max_evaluations", 80),
                        cancel_event=getattr(self.options, "_cancel_event", None),
                        diagnostics=getattr(self.options, "_generation_work", None),
                        freedoms=molecule.properties.get("molecular_freedoms") if graph is not None else None)
                except (FitBudgetExceeded, InterruptedError) as error:
                    self.repair_stop_reason = "fit_budget_exhausted" if isinstance(error, FitBudgetExceeded) else "cancelled"
                    return
                new_reason, new_flags, new_metrics = self.evaluate(moved, symbols, contacts)
            orientation = repaired_orientation(pose.get("orientation"), matrix, center, shift * normal)
            if fitting and fitting["status"] == "improved":
                rotation = Rotation.from_rotvec(fitting["rigid_rotation_vector_radians"]).as_matrix()
                orientation = repaired_orientation(orientation, rotation, fitting["pivot"], fitting["translation_angstrom"])
                if fitting["torsions"]:
                    orientation = None
            success = new_reason is None and new_metrics["contact_status"] in {"contact_preserved", "no_target_contacts"}
            yield dict(pose, coords=moved, reason=new_reason,
                       flags=sorted(set(pose.get("flags", []) + new_flags + [
                           "rigid_repair" if success else "contact_repair_exploration" if new_reason is None else "rigid_repair_failed"])),
                       orientation=orientation,
                       metrics=new_metrics, repair={"outward_shift": shift,
                           "rotation_degrees": angle, "pivot": center.tolist(), "success": success,
                           "version": CONTACT_QUALITY_VERSION, "contact_status": new_metrics["contact_status"],
                           "method": ("anchored_tilt_and_contact_refit" if fitting and len(anchors) == 1 and angle else
                                      "anchored_tilt" if contacts and len(anchors) == 1 and angle else
                                      "multi_anchor_contact_refit" if fitting and len(anchors) > 1 else
                                      "contact_constrained_refit" if fitting else
                                      "rigid_contact_preserving" if contacts else "rigid_clearance"),
                           "contact_fit": fitting})
            if success:
                return
