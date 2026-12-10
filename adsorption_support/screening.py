"""Contact-aware screening and bounded repair of individual geometric poses.

Empirical contact priors are flags, never a proof of bonding or stability.
There is no global surface-height rejection. Expected contacts cannot exempt
extreme interface overlap; less extreme short contacts remain annotated.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from adsorption_support.geometry import _radii
from adsorption_support.chemistry import chemical_anchor_rejection
from adsorption_support.orientation import repaired_orientation


# Conservative geometry guard, versioned in pipeline metadata. This is not a
# chemical bond-length cutoff or a fitted adsorption-stability threshold.
EXTREME_OVERLAP_RADIUS_FRACTION = .35
CONTACT_QUALITY_VERSION = "contact-integrity-repair-1"


class ContactScreen:
    def __init__(self, slab, options):
        self.slab = slab
        self.options = options
        self.molecular_analysis = None
        self.surface_analysis = None
        if (not np.all(np.isfinite(slab.lattice.matrix))
                or abs(np.linalg.det(slab.lattice.matrix)) < 1e-8
                or not np.all(np.isfinite(slab.cart_coords))):
            raise ValueError("基底含无效晶胞或非有限坐标。")
        self.radii = _radii([site.specie.symbol for site in slab])
        self.surface_frac = np.array(slab.frac_coords, copy=True)
        self.surface_coords = np.array(slab.cart_coords, copy=True)
        self.search_coords = np.ascontiguousarray(slab.lattice.get_cartesian_coords(self.surface_frac))
        self.surface_elements = [site.specie.symbol for site in slab]
        self.repair_stop_reason = None
        self.diagnostics = {"version": "screening-work-1", "evaluations": 0,
                            "neighbor_batch_requests": 0, "neighbor_query_centers": 0}
        centers, neighbors, images, distances = slab.get_neighbor_list(1e-4)
        distinct = (centers != neighbors) | np.any(images != 0, axis=1)
        if np.any(distinct & (distances < 1e-4)):
            raise ValueError("基底中不同原子核（含周期镜像）数值重合。")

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
                   "contact_distances": [], "contact_deviation": 0.0,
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
        distances = self.slab.lattice.get_all_distances(frac, self.surface_frac)
        metrics["min_surface_distance"] = float(distances.min())
        nearest_i, nearest_j = np.unravel_index(np.argmin(distances), distances.shape)
        distance, image = self.slab.lattice.get_distance_and_image(frac[nearest_i], self.surface_frac[nearest_j])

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
        internal = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
        np.fill_diagonal(internal, np.inf)
        if np.any(internal < 1e-4):
            return "nuclear_coincidence", flags, metrics
        if getattr(self.options, "training_perturbations", False) and np.any(internal / (radii[:, None] + radii[None, :]) < EXTREME_OVERLAP_RADIUS_FRACTION - 1e-8):
            return "collision", flags, metrics
        expected = set()
        short_expected = False
        for edge in contacts:
            i, j = int(edge["molecule_index"]), int(edge["surface_index"])
            image = tuple(int(v) for v in edge.get("image", (0, 0, 0)))
            target = self.surface_coords[j] + np.array(image) @ self.slab.lattice.matrix
            actual = float(np.linalg.norm(coords[i] - target))
            expected.add((i, j, image))
            lo, hi = edge["interval"]
            metrics["contact_distances"].append(actual)
            metrics["contact_deviation"] += max(lo - actual, actual - hi, 0.0) ** 2
            state = ("contact_lost" if actual > hi + max(hi-lo, .25) else
                     "contact_distorted" if actual < lo or actual > hi else "contact_preserved")
            metrics["contact_assessments"].append({"molecule_index": i, "surface_index": j,
                "image": list(image), "distance": actual, "interval": [lo, hi], "status": state})
            if actual < lo:
                short_expected = True
            if actual > hi:
                flags.append("expected_contact_long")
            if edge.get("contact_class") == "hydrogen_bond":
                donor = edge.get("donor_index")
                surface_donor = edge.get("surface_donor_index")
                if surface_donor is not None:
                    donor_position = (self.slab[int(surface_donor)].coords
                                      + np.asarray(edge.get("surface_donor_image", image)) @ self.slab.lattice.matrix)
                    dh, ah = donor_position - target, coords[i] - target
                elif donor is not None:
                    dh, ah = coords[int(donor)] - coords[i], target - coords[i]
                else:
                    flags.append("hydrogen_bond_direction_unknown")
                if donor is not None or surface_donor is not None:
                    norm = np.linalg.norm(dh) * np.linalg.norm(ah)
                    angle = float(np.rad2deg(np.arccos(np.clip(np.dot(dh, ah) / norm, -1, 1)))) if norm > 1e-12 else 0.
                    metrics["hydrogen_bond_angles"].append(angle)
                    if angle < 140.:
                        flags.append("hydrogen_bond_direction_deviation")
                        if state == "contact_preserved":
                            metrics["contact_assessments"][-1]["status"] = "contact_distorted"
        if short_expected:
            flags.append("expected_contact_short")
        states = {entry["status"] for entry in metrics["contact_assessments"]}
        metrics["contact_status"] = ("no_target_contacts" if not contacts else "contact_lost" if "contact_lost" in states
            else "contact_distorted" if "contact_distorted" in states else "contact_preserved")
        metrics["target_anchor_count"] = len({int(edge["molecule_index"]) for edge in contacts})
        metrics["preserved_anchor_count"] = sum(all(a["status"] == "contact_preserved" for a in metrics["contact_assessments"]
            if a["molecule_index"] == index) for index in {int(edge["molecule_index"]) for edge in contacts})
        if contacts and metrics["contact_status"] != "contact_preserved":
            flags.append("target_" + metrics["contact_status"])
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
        cutoff = float(2 * radii.max() * self.options.collision_scale)
        image_min = np.inf
        periodic_overlap = False
        mobile = self.slab.lattice.get_cartesian_coords(frac)
        for i, distance, j, image in self._neighbors(mobile, coords, cutoff + 1e-6):
            if np.any(np.asarray(image, dtype=int)):
                image_min = min(image_min, float(distance))
                if distance < 1e-4:
                    return "nuclear_coincidence", flags, metrics
                if distance < self.options.collision_scale * (radii[i] + radii[j]) - 1e-8:
                    periodic_overlap = True
        metrics["min_image_distance"] = float(image_min) if np.isfinite(image_min) else None
        if periodic_overlap:
            flags.append("periodic_copy_contact")
            return "periodic_collision", sorted(set(flags)), metrics
        if extreme_overlap:
            flags.append("extreme_interface_overlap")
            return "extreme_interface_overlap", sorted(set(flags)), metrics
        if overlap:
            flags.append("unintended_interface_overlap")
            return "collision", sorted(set(flags)), metrics
        metrics["geometry_valid"] = True
        return None, sorted(set(flags)), metrics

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
            reference = np.eye(3)[int(np.argmin(np.abs(normal)))]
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
