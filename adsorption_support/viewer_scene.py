"""GUI-independent, JSON-serializable ball-and-stick scene preparation.

Molecular bonds and surface contacts are separate records. Explicit saved
bond orders are preferred; geometric fallback supplies connectivity only and
labels its single-bond order as inferred. All displayed bonds use direct
unwrapped coordinates, so a periodic shortcut never creates a long stick.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from ase.data import atomic_numbers, covalent_radii
from ase.data.colors import jmol_colors
import numpy as np
from pymatgen.core import Structure
from scipy.spatial import cKDTree

from adsorption_support.geometry import surface_frame


_BOND_SCALE = 1.25
_MIN_DISTANCE = 0.2


def _index(value, size, field):
    try:
        index = int(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"{field} must be a 1-based POSCAR atom index") from error
    if isinstance(value, bool) or str(index) != str(value).strip() or not 1 <= index <= size:
        raise ValueError(f"{field} must be a 1-based POSCAR atom index from 1 to {size}")
    return index - 1


def _indices(values, size, field):
    if isinstance(values, str) and values.strip().startswith("["):
        try:
            values = json.loads(values)
        except json.JSONDecodeError as error:
            raise ValueError(f"{field} must contain a JSON list of indices") from error
    if values is None:
        return []
    if not isinstance(values, (list, tuple)):
        values = [values]
    return list(dict.fromkeys(_index(value, size, field) for value in values))


def _anchor_indices(record, adsorbate_indices, size):
    """Resolve every molecular anchor through the saved, unsorted role map."""
    for key in ("anchor_poscar_indices", "anchor_indices", "anchor_poscar_index"):
        value = record.get(key)
        if value in (None, ""):
            continue
        if key == "anchor_indices":
            return [adsorbate_indices[index] for index in
                    _indices(value, len(adsorbate_indices), key)]
        return _indices(value, size, key)
    return None


def _bond_provenance(metadata, fallback):
    origin = (metadata or {}).get("adsorbate_bond_source")
    if origin is None:
        origin = (metadata or {}).get("conformers", {}).get("graph_status")
    if origin == "inferred_from_coordinates":
        return {"kind": "coordinate_inferred", "source": origin, "confidence": "inferred",
                "label": "坐标推断的分子图与键级"}
    if origin in {"provided_by_local_file", "provided_by_smiles"}:
        return {"kind": "provided", "source": origin, "confidence": "provided",
                "label": "显式分子文件／SMILES 分子图"}
    if fallback == "provided":
        return {"kind": fallback, "source": origin or "saved_bonds_origin_unspecified",
                "confidence": "unknown", "label": "已保存键记录（原始来源未记录）"}
    return {"kind": fallback, "source": origin or fallback,
            "confidence": "inferred" if fallback == "geometric_inferred" else "unavailable",
            "label": "按距离推断连通（单键）" if fallback == "geometric_inferred" else "未提供"}


def _nearby_bonds(coords, indices, radii):
    """Infer direct-distance connectivity without an N-by-N distance matrix."""
    if len(indices) < 2:
        return []
    indices = np.asarray(indices, dtype=int)
    cutoff = 2 * _BOND_SCALE * float(np.max(radii[indices]))
    pairs = cKDTree(coords[indices]).query_pairs(cutoff, output_type="ndarray")
    bonds = []
    for local_i, local_j in pairs:
        i, j = sorted((int(indices[local_i]), int(indices[local_j])))
        distance = float(np.linalg.norm(coords[i] - coords[j]))
        if _MIN_DISTANCE <= distance <= _BOND_SCALE * (radii[i] + radii[j]) + 1e-8:
            bonds.append({"i": i, "j": j, "order": 1.0, "source": "inferred"})
    return sorted(bonds, key=lambda bond: (bond["i"], bond["j"]))


def _provided_bonds(records, coords, radii, adsorbate_indices):
    if not isinstance(records, list):
        raise ValueError("adsorbate_bonds must be a list of explicit POSCAR-indexed bonds")
    allowed = set(adsorbate_indices)
    bonds = {}
    omitted = []
    for record in records:
        if not isinstance(record, dict) or not all(key in record for key in ("i", "j", "order")):
            raise ValueError("each adsorbate_bonds record requires i, j, and order")
        i = _index(record["i"], len(coords), "adsorbate_bonds.i")
        j = _index(record["j"], len(coords), "adsorbate_bonds.j")
        if i == j:
            raise ValueError("an adsorbate bond cannot connect an atom to itself")
        if i not in allowed or j not in allowed:
            raise ValueError("explicit molecular bonds must connect only adsorbate atoms")
        try:
            order = float(record["order"])
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError("explicit bond order must be a positive finite number") from error
        if not math.isfinite(order) or order <= 0:
            raise ValueError("explicit bond order must be a positive finite number")
        i, j = sorted((i, j))
        distance = float(np.linalg.norm(coords[i] - coords[j]))
        if not _MIN_DISTANCE <= distance <= _BOND_SCALE * (radii[i] + radii[j]) + 1e-8:
            omitted.append(
                {
                    "i": i,
                    "j": j,
                    "order": order,
                    "reason": "direct_distance_outside_covalent_limit",
                    "distance": distance,
                }
            )
            continue
        if (i, j) in bonds and bonds[i, j]["order"] != order:
            raise ValueError("conflicting bond orders for the same pair of atoms")
        bonds[i, j] = {"i": i, "j": j, "order": order, "source": "provided"}
    return [bonds[key] for key in sorted(bonds)], omitted


def _surface_contacts(structure, adsorbate_indices, radii, frame):
    if not adsorbate_indices or len(adsorbate_indices) == len(structure):
        return []
    adsorbate = set(adsorbate_indices)
    cutoff = _BOND_SCALE * (
        max(float(radii[i]) for i in adsorbate_indices) + float(np.max(radii))
    )
    centers, neighbors, images, distances = structure.get_neighbor_list(
        cutoff, sites=[structure[index] for index in adsorbate_indices]
    )
    contacts = {}
    for center, neighbor, image, distance in zip(centers, neighbors, images, distances, strict=True):
        # center indices from get_neighbor_list are local to its sites list.
        i, j = adsorbate_indices[int(center)], int(neighbor)
        distance = float(distance)
        if j in adsorbate or distance < _MIN_DISTANCE:
            continue
        if distance > _BOND_SCALE * (radii[i] + radii[j]) + 1e-8:
            continue
        image = np.rint(image).astype(int)
        key = (i, j, tuple(int(value) for value in image))
        if key in contacts and contacts[key]["distance"] <= distance:
            continue
        endpoint = structure[j].coords + image @ structure.lattice.matrix
        contacts[key] = {
            "i": i,
            "j": j,
            "distance": distance,
            "image": image.tolist(),
            "j_coords": (endpoint @ frame).tolist(),
            "source": "geometric_inferred",
        }
    return [contacts[key] for key in sorted(contacts)]


def _candidate_record(poscar_path, metadata_path, metadata):
    """Read the selected manifest row once; never load the full run table."""
    if "expected_contacts" in metadata:
        result = dict(metadata)
        # Run-level metadata can hold a default side; a manifest row is
        # candidate-specific and takes precedence for bottom/dual-face poses.
        if metadata_path is not None:
            manifest = metadata_path.parent / "manifest.csv"
            if manifest.is_file():
                with manifest.open(encoding="utf-8-sig", newline="") as handle:
                    for row in csv.DictReader(handle):
                        name = row.get("file")
                        if not name:
                            continue
                        from .result_selection import safe_candidate_path
                        try:
                            candidate = safe_candidate_path(manifest.parent, name)
                        except (OSError, ValueError):
                            continue
                        if candidate == poscar_path:
                            result.update({key: value for key, value in row.items()
                                           if value not in (None, "")})
                            return result
        return result
    if metadata_path is None:
        return None
    candidates = [metadata_path.parent / "manifest.csv"]
    report = metadata.get("reports")
    if isinstance(report, dict) and report.get("csv"):
        path = Path(report["csv"]).expanduser()
        candidates.append(path if path.is_absolute() else metadata_path.parent / path)
    seen = set()
    for manifest in candidates:
        manifest = manifest.resolve()
        if manifest in seen or not manifest.is_file():
            continue
        seen.add(manifest)
        with manifest.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                name = row.get("file")
                if not name:
                    continue
                from .result_selection import safe_candidate_path
                try:
                    candidate = safe_candidate_path(manifest.parent, name)
                except (OSError, ValueError):
                    continue
                if candidate == poscar_path:
                    return row
    return None


def _periodic_image(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("expected contact image must contain three integer lattice offsets")
    result = []
    for item in value:
        try:
            integer = int(item)
            valid = not isinstance(item, bool) and math.isfinite(float(item)) and float(item) == integer
        except (ValueError, TypeError, OverflowError):
            valid = False
        if not valid:
            raise ValueError("expected contact image must contain three integer lattice offsets")
        result.append(integer)
    return np.array(result, dtype=int)


def _expected_surface_contacts(record, structure, adsorbate_indices, frame):
    """Display hypotheses using their actual image endpoints, never as bonds."""
    value = record["expected_contacts"]
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("candidate expected_contacts must contain a JSON list") from error
    if not isinstance(value, list):
        raise ValueError("candidate expected_contacts must be a list")
    allowed = set(adsorbate_indices)
    result, seen = [], set()
    for edge in value:
        if not isinstance(edge, dict):
            raise ValueError("each expected contact must be an object")
        i = _index(edge.get("molecule_poscar_index"), len(structure),
                   "expected_contacts.molecule_poscar_index")
        j = _index(edge.get("surface_poscar_index"), len(structure),
                   "expected_contacts.surface_poscar_index")
        if i not in allowed or j in allowed:
            raise ValueError("expected contacts must connect an adsorbate to a substrate atom")
        image = _periodic_image(edge.get("image", [0, 0, 0]))
        identity = (i, j, tuple(image), edge.get("contact_class"), edge.get("contact_type"))
        if identity in seen:
            continue
        seen.add(identity)
        endpoint = structure[j].coords + image @ structure.lattice.matrix
        result.append({
            "i": i, "j": j,
            "distance": float(np.linalg.norm(structure[i].coords - endpoint)),
            "image": image.tolist(), "j_coords": (endpoint @ frame).tolist(),
            "source": "geometric_inferred" if record.get("structure_state") == "pre_relaxed" else "expected_contact", "confirmed": False,
            "contact_class": edge.get("contact_class", "unspecified"),
            "contact_type": edge.get("contact_type", "unspecified"),
            "target_distance": edge.get("target_distance"),
            "interval": edge.get("interval"),
        })
    return result


def _image_atoms(contacts, symbols, radii, colors):
    """One display-only sphere per real atom/image, independent of contacts."""
    images = {}
    for contact_index, contact in enumerate(contacts):
        image = tuple(int(value) for value in contact.get("image", (0, 0, 0)))
        if image == (0, 0, 0):
            continue
        index = int(contact["j"])
        key = index, image
        if key not in images:
            images[key] = {
                "index": index, "poscar_index": index + 1, "symbol": symbols[index],
                "image": list(image), "coordinate": list(contact["j_coords"]),
                "radius": float(radii[index]), "color": colors[index],
                "contact_indices": [], "source": "periodic_contact_endpoint",
            }
        images[key]["contact_indices"].append(contact_index)
    return [images[key] for key in sorted(images)]


def _surface_context(candidate, metadata, coords, adsorbate_indices):
    """Prefer the selected candidate side; infer from nearby substrate only as fallback."""
    for record, source in ((candidate, "candidate"), (metadata, "metadata")):
        if isinstance(record, dict) and record.get("surface_side") in {"top", "bottom", "both"}:
            return record["surface_side"], source
    adsorbate = set(adsorbate_indices)
    substrate = [index for index in range(len(coords)) if index not in adsorbate]
    if not substrate or not adsorbate_indices:
        return "top", "default_without_adsorbate_roles"
    points = np.asarray(coords)[substrate]
    midpoint = (float(points[:, 2].min()) + float(points[:, 2].max())) / 2
    _, nearest = cKDTree(points).query(np.asarray(coords)[adsorbate_indices])
    heights = points[np.atleast_1d(nearest), 2]
    if np.ptp(points[:, 2]) < .45:
        heights = np.asarray(coords)[adsorbate_indices, 2]
    sides = {"top" if height >= midpoint else "bottom" for height in heights}
    return ("both" if len(sides) > 1 else next(iter(sides))), "nearest_substrate_fallback"


def build_scene(poscar_path: Path, metadata_path: Path | None = None, *, candidate=None,
                center_adsorbate=False) -> dict:
    """Read a POSCAR and prepare one surface-frame ball-and-stick scene.

    Saved metadata indices are 1-based POSCAR indices; scene indices are
    always zero-based. ``coords`` and ``cell`` use the same orthonormal
    surface frame. ``radii`` are ASE covalent radii in Å and ``colors`` are
    ASE Jmol colors represented as hexadecimal strings.

    With metadata, only the adsorbate receives molecular bonds. Without
    metadata, all direct-distance connectivity is inferred with a KD tree and
    marked ``geometric_inferred``. Geometric inference does not determine
    chemical bond orders. Saved v3 expected contacts take precedence and keep
    every actual periodic image endpoint in ``j_coords``. Both expected and
    inferred surface contacts are hypotheses, separate from molecular bonds.
    """
    poscar_path = Path(poscar_path).expanduser().resolve()
    metadata_path = Path(metadata_path).expanduser().resolve() if metadata_path is not None else None
    structure = Structure.from_file(poscar_path)
    if len(structure) == 0 or not structure.is_ordered:
        raise ValueError("ball-and-stick preview requires an ordered, nonempty POSCAR")
    coords = np.asarray(structure.cart_coords, dtype=float)
    if not np.isfinite(coords).all():
        raise ValueError("ball-and-stick preview requires finite atom coordinates")
    metadata = None
    if metadata_path is not None:
        with metadata_path.open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        if not isinstance(metadata, dict):
            raise ValueError("scene metadata must be a JSON object")
    normal, frame = surface_frame(structure)
    symbols = [site.specie.symbol for site in structure]
    numbers = [atomic_numbers[symbol] for symbol in symbols]
    radii = np.asarray([covalent_radii[number] for number in numbers], dtype=float)
    colors = [
        "#" + "".join(f"{int(round(255 * channel)):02X}" for channel in jmol_colors[number])
        for number in numbers
    ]
    adsorbate_indices = []
    anchors = []
    omitted = []
    candidate = (dict(candidate) if candidate is not None else
                 _candidate_record(poscar_path, metadata_path, metadata) if metadata is not None else None)
    representation = None
    if center_adsorbate:
        from .cell_representation import centered_structure
        structure, candidate, representation = centered_structure(structure, metadata, candidate)
        coords = np.asarray(structure.cart_coords, dtype=float)
    if metadata is None:
        bonds = _nearby_bonds(coords, list(range(len(structure))), radii)
        bond_source = "geometric_inferred"
    else:
        adsorbate_indices = _indices(
            metadata.get("adsorbate_poscar_indices"), len(structure), "adsorbate_poscar_indices"
        )
        records = metadata.get("adsorbate_bonds")
        if records is not None and not adsorbate_indices:
            # Explicit POSCAR-indexed molecular bonds also identify the subset
            # when a metadata version omitted its separate atom-index list.
            if not isinstance(records, list):
                raise ValueError("adsorbate_bonds must be a list")
            adsorbate_indices = _indices(
                [record[key] for record in records for key in ("i", "j")],
                len(structure),
                "adsorbate_bonds",
            )
        anchors = _anchor_indices(candidate or {}, adsorbate_indices, len(structure))
        if anchors is None:
            anchors = _anchor_indices(metadata, adsorbate_indices, len(structure)) or []
        if any(index not in adsorbate_indices for index in anchors):
            raise ValueError("anchor indices must identify adsorbate atoms")
        if records is not None:
            bonds, omitted = _provided_bonds(records, coords, radii, adsorbate_indices)
            bond_source = "provided"
        elif adsorbate_indices:
            bonds = _nearby_bonds(coords, adsorbate_indices, radii)
            bond_source = "geometric_inferred"
        else:
            bonds = []
            bond_source = "unavailable"
    bond_provenance = _bond_provenance(metadata, bond_source)
    bond_source = bond_provenance["kind"]
    if bond_source == "coordinate_inferred":
        bonds = [{**bond, "source": bond_source} for bond in bonds]
    if candidate is not None and "expected_contacts" in candidate:
        contacts = _expected_surface_contacts(candidate, structure, adsorbate_indices, frame)
        contact_source = "geometric_inferred" if candidate.get("structure_state") == "pre_relaxed" else "expected_contact"
    else:
        contacts = _surface_contacts(structure, adsorbate_indices, radii, frame)
        contact_source = "geometric_inferred"
    display_coords = coords @ frame
    markers = []
    for marker in (metadata or {}).get("site_markers", []):
        point = np.asarray(marker["coordinate"], dtype=float)
        directions = np.asarray(marker["normals"], dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all() or directions.ndim != 2 or directions.shape[1] != 3 or not np.isfinite(directions).all():
            raise ValueError("位点标记坐标或方向无效。")
        markers.append({"site_id": marker["site_id"], "site_type": marker["site_type"],
                        "coordinate": (point @ frame).tolist(), "normals": (directions @ frame).tolist()})
    surface_side, side_source = _surface_context(candidate, metadata, display_coords, adsorbate_indices)
    return {
        "coords": display_coords.tolist(),
        "site_markers": markers,
        "cell_representation": representation,
        "surface_side": surface_side,
        "surface_side_source": side_source,
        "symbols": symbols,
        "adsorbate_indices": adsorbate_indices,
        "anchor_indices": anchors,
        "bonds": bonds,
        "cell": (structure.lattice.matrix @ frame).tolist(),
        "normal": normal.tolist(),
        "bond_source": bond_source,
        "bond_provenance": bond_provenance,
        "bond_source_label": bond_provenance["label"],
        "bond_inference": "covalent radii; direct distance; scale 1.25; inferred order 1",
        "omitted_bonds": omitted,
        "contacts": contacts,
        "image_atoms": _image_atoms(contacts, symbols, radii, colors),
        "contact_source": contact_source,
        "contact_note": (
            "Expected contacts are intended placement relationships, not confirmed chemical bonds."
            if contact_source == "expected_contact"
            else "Geometric contacts are distance-based neighbours, not confirmed chemical bonds."
        ),
        "radii": radii.tolist(),
        "colors": colors,
    }
