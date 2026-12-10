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
        centers, neighbors, images, distances = slab.get_neighbor_list(1e-4)
        distinct = (centers != neighbors) | np.any(images != 0, axis=1)
        if np.any(distinct & (distances < 1e-4)):
            raise ValueError("基底中不同原子核（含周期镜像）数值重合。")

    def evaluate(self, coords, symbols, contacts):
        coords = np.asarray(coords, dtype=float)
        metrics = {"min_surface_distance": None, "min_image_distance": None,
                   "contact_distances": [], "contact_deviation": 0.0,
                   "hydrogen_bond_angles": [], "nearest_pair": None,
                   "nearest_unexpected_pair": None, "additional_close_contacts": []}
        flags = []
        if coords.shape != (len(symbols), 3) or not np.all(np.isfinite(coords)):
            return "invalid", flags, metrics
        radii = _radii(symbols)
        frac = self.slab.lattice.get_fractional_coords(coords)
        distances = self.slab.lattice.get_all_distances(frac, self.slab.frac_coords)
        metrics["min_surface_distance"] = float(distances.min())
        nearest_i, nearest_j = np.unravel_index(np.argmin(distances), distances.shape)
        distance, image = self.slab.lattice.get_distance_and_image(frac[nearest_i], self.slab.frac_coords[nearest_j])

        def pair_record(i, j, image, distance):
            return {"molecule_index": int(i), "surface_index": int(j),
                    "molecule_element": symbols[i], "surface_element": self.slab[j].specie.symbol,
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
            target = self.slab[j].coords + np.array(image) @ self.slab.lattice.matrix
            actual = float(np.linalg.norm(coords[i] - target))
            expected.add((i, j, image))
            lo, hi = edge["interval"]
            metrics["contact_distances"].append(actual)
            metrics["contact_deviation"] += max(lo - actual, actual - hi, 0.0) ** 2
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
        if short_expected:
            flags.append("expected_contact_short")
        nearest = metrics["nearest_pair"]
        nearest["is_expected"] = (nearest["molecule_index"], nearest["surface_index"], tuple(nearest["image"])) in expected
        overlap = False
        for i, center in enumerate(coords):
            # A full covalent-radius-sum neighbourhood also exposes extra
            # contacts below the soft annotation threshold. Hard rejection
            # continues to use the existing collision_scale, unchanged.
            limit = radii[i] + self.radii.max()
            # Every real image is classified: in a tiny cell the nearest
            # image can be intended while a second short image is not.
            for _, distance, j, image in self.slab.lattice.get_points_in_sphere(
                    self.slab.frac_coords, center, float(limit) + 1e-6):
                key = (i, int(j), tuple(int(v) for v in image))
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
        for i, center in enumerate(coords):
            for _, distance, j, image in self.slab.lattice.get_points_in_sphere(
                    frac, center, cutoff + 1e-6):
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
        return None, sorted(set(flags)), metrics

    def variants(self, pose, symbols):
        """Record every evaluation, stopping after the first successful repair.

        Repairs are rigid motions of this pose and never alter molecular
        chirality, internal bonds, the substrate, or another binding mode.
        """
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
        if fixed_internal and (reason is not None or "expected_contact_short" in flags):
            original["flags"].append("fixed_internal_repair_disabled")
        yield original
        if fixed_internal:
            # A rigid repair would silently violate the proposal's fixed-atom
            # contract. Keep/reject this proposal at its actual coordinates.
            return
        if reason not in (None, "collision", "periodic_collision", "extreme_interface_overlap"):
            return
        if reason is None and "expected_contact_short" not in flags:
            return
        normal = np.array(pose["normal"], dtype=float)
        normal /= np.linalg.norm(normal)
        center = coords.mean(axis=0)
        motions = [(shift, angle) for shift in (.25, .5, .8) for angle in (0., 10., -10.)]
        for shift, angle in motions:
            matrix = Rotation.from_rotvec(np.deg2rad(angle) * normal).as_matrix()
            moved = (coords - center) @ matrix.T + center + shift * normal
            new_reason, new_flags, new_metrics = self.evaluate(moved, symbols, contacts)
            yield dict(pose, coords=moved, reason=new_reason,
                       flags=sorted(set(pose.get("flags", []) + new_flags + [
                           "rigid_repair" if new_reason is None else "rigid_repair_failed"])),
                       orientation=repaired_orientation(pose.get("orientation"), matrix, center, shift * normal),
                       metrics=new_metrics, repair={"outward_shift": shift,
                                                   "rotation_degrees": angle})
            if new_reason is None:
                return
