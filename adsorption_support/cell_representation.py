"""A human-readable periodic image without changing adsorption geometry.

Sampling and ML keep their original reference frame. Viewing and delivery
translate every atom together along a/b, then wrap only substrate atoms.
Molecular atoms remain a connected, unwrapped object. Contact lattice images
must follow the substrate atom, including a surface hydrogen-bond donor.
"""

from copy import deepcopy
import json

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Poscar


REPRESENTATION_VERSION = "adsorbate-centered-ab-1"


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
    # Expected edges are stored in both internal and POSCAR numbering. The
    # POSCAR identity survives export and is authoritative for image updates.
    for field in ("expected_contacts", "surface_atoms", "reference_site_atoms"):
        if _missing(record.get(field)):
            continue
        edges = deepcopy(_value(record[field]))
        for edge in edges:
            old_image = _image(edge.get("image", (0, 0, 0)))
            sid = edge.get("surface_poscar_index", edge.get("poscar_index"))
            if sid is None and "index" in edge and (metadata or {}).get("substrate_poscar_indices"):
                sid = metadata["substrate_poscar_indices"][int(edge["index"])]
            if sid is not None:
                edge["image"] = (old_image + wraps[int(sid)-1]).tolist()
            donor = edge.get("surface_donor_index")
            if donor is not None and (metadata or {}).get("substrate_poscar_indices"):
                donor_sid = metadata["substrate_poscar_indices"][int(donor)]
                # Missing donor image originally inherits the OLD acceptor image.
                donor_image = _image(edge.get("surface_donor_image", old_image))
                edge["surface_donor_image"] = (donor_image + wraps[int(donor_sid)-1]).tolist()
            if "coordinate" in edge:
                edge["coordinate"] = (np.array(edge["coordinate"]) + cart_shift).tolist()
        record[field] = edges
    for field in ("reference_position", "actual_anchor_positions", "coords", "slab_coords"):
        if _missing(record.get(field)):
            continue
        value = np.array(_value(record[field]), dtype=float)
        if not value.size:
            continue
        if field == "slab_coords":
            # The ledger is never passed through here. Reopenable exports may
            # nevertheless include endpoint coordinates in internal role order.
            order = np.array(metadata["substrate_poscar_indices"], dtype=int)-1
            value = value + cart_shift - wraps[order] @ structure.lattice.matrix
        else:
            value = value + cart_shift
        record[field] = value.tolist()
    fits = bool(np.all(np.ptp(points, axis=0) <= 1 + 1e-10))
    info = {"version": REPRESENTATION_VERSION, "fractional_translation": shift.tolist(),
            "substrate_image_shifts": wraps.tolist(), "adsorbate_fits_ab": fits,
            "note": "吸附物横向居中，整体周期平移，吸附几何不变。" if fits else
                    "吸附物横向尺寸超过当前晶胞，居中后仍跨边界；请检查面内扩胞。"}
    prior = _value(record.get("cell_representation"))
    if prior and prior.get("version") == REPRESENTATION_VERSION:
        info["fractional_translation"] = (np.array(prior["fractional_translation"]) + shift).tolist()
        info["substrate_image_shifts"] = (np.array(prior["substrate_image_shifts"]) + wraps).tolist()
    record["cell_representation"] = info
    return centered, record, info


def source_frame(structure, candidate):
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
    if not _missing(record.get("expected_contacts")):
        contacts = deepcopy(_value(record["expected_contacts"]))
        for edge in contacts:
            sid = int(edge["surface_poscar_index"])-1
            edge["image"] = (_image(edge.get("image", [0, 0, 0])) - wraps[sid]).tolist()
        record["expected_contacts"] = contacts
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
