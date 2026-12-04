"""A human-readable periodic image without changing adsorption geometry.

Sampling and ML keep their original reference frame. Viewing and delivery
translate every atom together along a/b, then wrap only substrate atoms.
Molecular atoms remain a connected, unwrapped object. Contact lattice images
must follow the substrate atom, including a surface hydrogen-bond donor.
"""

from collections import Counter
from copy import deepcopy
import json

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Poscar


REPRESENTATION_VERSION = "adsorbate-centered-ab-1"
RECORD_TRANSFORM_VERSION = "periodic-record-images-2"


def _value(value):
    if isinstance(value, str) and not value:
        return None
    return json.loads(value) if isinstance(value, str) else value


def _missing(value):
    return value is None or isinstance(value, str) and not value


def _image(value):
    try:
        array = np.asarray(value, dtype=float)
        if (array.shape != (3,) or not np.isfinite(array).all()
                or not np.array_equal(array, np.rint(array))
                or any(isinstance(item, (bool, np.bool_)) for item in value)):
            raise ValueError
        return array.astype(int)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("接触镜像必须为三个有限的整数晶格偏移。") from error


def _poscar_identity(edge, role, metadata, atom_count):
    """Prefer explicit export-stable identities over internal role numbering."""
    field = role + "_poscar_index"
    value = edge.get(field, edge.get("poscar_index") if role == "surface" else None)
    internal = edge.get(role + "_index", edge.get("index") if role == "surface" else None)
    mapping = _value(metadata.get("adsorbate_poscar_indices" if role == "molecule" else "substrate_poscar_indices"))
    if value is None and internal is not None and mapping:
        if isinstance(internal, bool) or int(internal) != internal or not 0 <= int(internal) < len(mapping):
            raise ValueError("接触的内部原子编号无法映射到 POSCAR。")
        value = mapping[int(internal)]
    if value is None and internal is not None and role != "molecule":
        inferred = metadata.get("_legacy_substrate_identities", {})
        if inferred:
            if isinstance(internal, bool) or int(internal) != internal or int(internal) < 0:
                raise ValueError("接触的内部原子编号无法映射到 POSCAR。")
            value = inferred.get(int(internal))
    if value is None:
        return None
    if isinstance(value, bool) or int(value) != value or not 1 <= int(value) <= atom_count:
        raise ValueError("接触需要有效的 POSCAR 原子编号。")
    edge[field] = int(value)
    return int(value) - 1


def _transform_edge(edge, metadata, wraps, cart_shift, sign):
    old_image = _image(edge.get("image", (0, 0, 0)))
    sid = _poscar_identity(edge, "surface", metadata, len(wraps))
    _poscar_identity(edge, "molecule", metadata, len(wraps))
    if sid is not None:
        edge["image"] = (old_image + sign * wraps[sid]).tolist()
    donor = _poscar_identity(edge, "surface_donor", metadata, len(wraps))
    if donor is not None:
        donor_image = _image(edge.get("surface_donor_image", old_image))
        edge["surface_donor_image"] = (donor_image + sign * wraps[donor]).tolist()
    if "coordinate" in edge:
        edge["coordinate"] = (np.asarray(edge["coordinate"], dtype=float) + sign * cart_shift).tolist()
    return edge


def _legacy_restore_metadata(structure, record, metadata):
    """Recover only identities evidenced by the old exported slab ledger.

    In 313ee14 slab_coords used internal substrate order, but its coordinates
    were already translated and wrapped exactly like the exported structure.
    A unique direct coordinate match therefore identifies that internal atom;
    periodic nearest neighbours or element order are not sufficient evidence.
    """
    metadata = deepcopy(metadata)
    if metadata.get("substrate_poscar_indices") or _missing(record.get("slab_coords")):
        return metadata
    points = np.asarray(_value(record["slab_coords"]), dtype=float)
    if points.ndim != 2 or points.shape[1:] != (3,) or not np.isfinite(points).all():
        return metadata
    identities = {}
    coordinates = structure.cart_coords
    for index, point in enumerate(points):
        matches = np.flatnonzero(np.all(np.isclose(coordinates, point, atol=1e-6, rtol=0), axis=1))
        if len(matches) == 1:
            identities[index] = int(matches[0]) + 1
    # Duplicate internal rows cannot both identify the same exported atom.
    duplicates = {sid for sid, count in Counter(identities.values()).items() if count > 1}
    identities = {index: sid for index, sid in identities.items() if sid not in duplicates}
    metadata["_legacy_substrate_identities"] = identities
    if len(identities) == len(points) and len(points):
        metadata["substrate_poscar_indices"] = [identities[index] for index in range(len(points))]
    return metadata


def _restore_legacy_edge(edge, metadata, wraps, cart_shift, path, unresolved):
    """Undo exactly the edge fields written by the unversioned exporter."""
    sid = None
    if edge.get("surface_poscar_index", edge.get("poscar_index")) is not None:
        sid = _poscar_identity(edge, "surface", metadata, len(wraps))
    elif "index" in edge:
        identity = {"surface_index": edge["index"]}
        sid = _poscar_identity(identity, "surface", metadata, len(wraps))
        if sid is not None:
            edge["surface_poscar_index"] = sid + 1
        else:
            unresolved.append({"field": path + ".image", "frame": "centered_export_unresolved",
                               "reason": "missing_surface_poscar_mapping"})
    # The old exporter never used surface_index alone to transform an image.
    if sid is not None:
        edge["image"] = (_image(edge.get("image", (0, 0, 0))) - wraps[sid]).tolist()
    if "surface_donor_image" in edge:
        donor = _poscar_identity(edge, "surface_donor", metadata, len(wraps))
        if donor is None:
            unresolved.append({"field": path + ".surface_donor_image", "frame": "centered_export_unresolved",
                               "reason": "missing_surface_donor_poscar_mapping"})
        else:
            edge["surface_donor_image"] = (_image(edge["surface_donor_image"]) - wraps[donor]).tolist()
    if "coordinate" in edge:
        edge["coordinate"] = (np.asarray(edge["coordinate"], dtype=float) - cart_shift).tolist()
    return edge


def _transform_record(record, metadata, wraps, cart_shift, lattice, sign, *, legacy=False, unresolved=None):
    """Apply one coherent frame change to contacts and geometric diagnostics."""
    fields = ("expected_contacts", "surface_atoms", "reference_site_atoms")
    for field in fields if legacy else (*fields, "additional_close_contacts"):
        if not _missing(record.get(field)):
            record[field] = [(_restore_legacy_edge(edge, metadata, wraps, cart_shift,
                                                  f"{field}[{index}]", unresolved) if legacy else
                              _transform_edge(edge, metadata, wraps, cart_shift, sign))
                             for index, edge in enumerate(deepcopy(_value(record[field])))]
    for field in () if legacy else ("nearest_pair", "nearest_unexpected_pair"):
        if not _missing(record.get(field)):
            record[field] = _transform_edge(deepcopy(_value(record[field])), metadata, wraps, cart_shift, sign)
    if not legacy and not _missing(record.get("distance_plan")):
        plan = deepcopy(_value(record["distance_plan"]))
        if plan.get("limiting_clearance") is not None:
            plan["limiting_clearance"] = _transform_edge(plan["limiting_clearance"], metadata, wraps, cart_shift, sign)
            plan.setdefault("provenance_scope", "initial_placement_prior_not_recomputed_after_repair")
        record["distance_plan"] = plan
    for field in ("reference_position", "actual_anchor_positions", "coords", "slab_coords"):
        if _missing(record.get(field)):
            continue
        value = np.array(_value(record[field]), dtype=float)
        if not value.size:
            continue
        if field == "slab_coords" and not metadata.get("substrate_poscar_indices"):
            # Old exports may lack this role map. Do not guess the internal
            # substrate order while restoring their optional diagnostics.
            if unresolved is not None:
                unresolved.append({"field": field, "frame": "centered_export_unresolved",
                                   "reason": "missing_substrate_poscar_mapping"})
            continue
        value += sign * cart_shift
        if field == "slab_coords":
            order = np.array(metadata["substrate_poscar_indices"], dtype=int) - 1
            value -= sign * wraps[order] @ lattice
        record[field] = value.tolist()


def centered_structure(structure, metadata, candidate=None):
    """Return a translated copy, updated candidate and explicit provenance.

    Metadata-free structures are left alone: element identity cannot reliably
    distinguish substrate atoms from an adsorbate. Fractional a/b bounding-box
    midpoints are centred, independently of cell skew and molecular atom order.
    No c translation or atom reordering is performed.
    """
    record = deepcopy(candidate or {})
    values = (metadata or {}).get("adsorbate_poscar_indices")
    if not values:
        return structure, record, None
    prior = _value(record.get("cell_representation"))
    if prior and prior.get("version") == REPRESENTATION_VERSION:
        version = prior.get("record_transform_version")
        if version is None:
            # Upgrade old mixed-frame diagnostics from their common source
            # frame before labelling a new export with the current version.
            structure, record = source_frame(structure, record, metadata)
            record.pop("cell_representation", None)
        elif version != RECORD_TRANSFORM_VERSION:
            raise ValueError("未知的接触记录变换版本，无法安全重新居中。")
    ids = _value(values)
    if (not isinstance(ids, (list, tuple)) or not ids
            or any(isinstance(i, bool) or int(i) != i or not 1 <= i <= len(structure) for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("横向居中需要有效且不重复的吸附物 POSCAR 原子编号。")
    adsorbate = np.array(ids, dtype=int) - 1
    adsorbate_set = set(adsorbate)
    substrate = np.array([i for i in range(len(structure)) if i not in adsorbate_set], dtype=int)
    if not len(substrate):
        return structure, record, None
    fractions = np.asarray(structure.frac_coords)
    points = fractions[adsorbate, :2]
    shift = np.zeros(3)
    shift[:2] = .5 - (points.min(axis=0) + points.max(axis=0)) / 2
    shift[np.abs(shift) < 1e-12] = 0
    translated = fractions + shift
    wraps = np.zeros_like(translated, dtype=int)
    wraps[substrate, :2] = np.floor(translated[substrate, :2]).astype(int)
    translated -= wraps
    centered = Structure(structure.lattice, structure.species, translated,
                         site_properties=deepcopy(structure.site_properties),
                         labels=list(structure.labels), properties=deepcopy(structure.properties),
                         to_unit_cell=False)
    cart_shift = shift @ structure.lattice.matrix
    _transform_record(record, metadata, wraps, cart_shift, structure.lattice.matrix, 1)
    fits = bool(np.all(np.ptp(points, axis=0) <= 1 + 1e-10))
    info = {"version": REPRESENTATION_VERSION, "record_transform_version": RECORD_TRANSFORM_VERSION,
            "fractional_translation": shift.tolist(),
            "substrate_image_shifts": wraps.tolist(), "adsorbate_fits_ab": fits,
            "role_poscar_indices": {key: _value(metadata[key]) for key in
                                    ("substrate_poscar_indices", "adsorbate_poscar_indices") if metadata.get(key)},
            "note": "吸附物横向居中，整体周期平移，吸附几何不变。" if fits else
                    "吸附物横向尺寸超过当前晶胞，居中后仍跨边界；请检查面内扩胞。"}
    prior = _value(record.get("cell_representation"))
    if prior and prior.get("version") == REPRESENTATION_VERSION:
        info["fractional_translation"] = (np.array(prior["fractional_translation"]) + shift).tolist()
        info["substrate_image_shifts"] = (np.array(prior["substrate_image_shifts"]) + wraps).tolist()
    record["cell_representation"] = info
    return centered, record, info


def source_frame(structure, candidate, metadata=None):
    """Recover a common sampling frame for comparisons of centred exports."""
    record = deepcopy(candidate)
    info = _value(record.get("cell_representation"))
    if not info or info.get("version") != REPRESENTATION_VERSION:
        return structure, record
    shift = np.array(info["fractional_translation"], dtype=float)
    wraps = np.array(info["substrate_image_shifts"], dtype=int)
    restored = Structure(structure.lattice, structure.species,
                         structure.frac_coords - shift + wraps,
                         site_properties=deepcopy(structure.site_properties),
                         labels=list(structure.labels), properties=deepcopy(structure.properties),
                         to_unit_cell=False)
    metadata = {**(metadata or {}), **info.get("role_poscar_indices", {})}
    version = info.get("record_transform_version")
    unresolved = []
    if version is None:
        metadata = _legacy_restore_metadata(structure, record, metadata)
        _transform_record(record, metadata, wraps, shift @ structure.lattice.matrix,
                          structure.lattice.matrix, -1, legacy=True, unresolved=unresolved)
    elif version == RECORD_TRANSFORM_VERSION:
        _transform_record(record, metadata, wraps, shift @ structure.lattice.matrix,
                          structure.lattice.matrix, -1, unresolved=unresolved)
    else:
        unresolved.append({"field": "*", "frame": "centered_export_unresolved",
                           "reason": "unsupported_record_transform_version"})
    if version is None or unresolved:
        record["source_frame_restoration"] = {
            "record_transform_version": version or "legacy-unversioned",
            "status": "partial" if unresolved else "complete", "unresolved_fields": unresolved}
    return restored, record


def write_centered(source, target, metadata, record):
    """Write a new POSCAR representation, leaving the source untouched."""
    parsed = Poscar.from_file(source, check_for_potcar=False, read_velocities=True)
    structure, record, info = centered_structure(parsed.structure, metadata, record)
    Poscar(structure, comment=parsed.comment, sort_structure=False,
           velocities=parsed.velocities, predictor_corrector=parsed.predictor_corrector,
           predictor_corrector_preamble=parsed.predictor_corrector_preamble,
           lattice_velocities=parsed.lattice_velocities).write_file(target)
    # Independent Cartesian re-read checks species, constraints, c coordinates,
    # and the exact coherent lattice translation for each original atom.
    actual = Poscar.from_file(target, check_for_potcar=False).structure
    expected = structure.cart_coords
    if ([str(site.specie) for site in actual] != [str(site.specie) for site in structure]
            or not np.allclose(actual.lattice.matrix, structure.lattice.matrix, atol=1e-10, rtol=0)
            or not np.allclose(actual.cart_coords, expected, atol=1e-10, rtol=0)
            or not np.array_equal(actual.site_properties.get("selective_dynamics"),
                                  structure.site_properties.get("selective_dynamics"))):
        raise OSError("居中 POSCAR 写出后几何核对失败。")
    return record, info
