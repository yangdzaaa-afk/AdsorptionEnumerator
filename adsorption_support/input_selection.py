"""Map input atom choices to a displayed preview without guessing atom order."""

from __future__ import annotations

import re


def explicit_indices(value):
    """Return explicit positive indices, or None for incomplete/invalid text.

    ``heavy`` and ``all`` are implicit eligibility rules, rather than an
    explicit user selection. They therefore have no selection halo.
    """
    if value is None:
        return ()
    if isinstance(value, str):
        value = value.strip()
        if not value or value.casefold() in {"heavy", "all"}:
            return ()
        tokens = re.split(r"[,，;；\s]+", value)
    elif isinstance(value, (tuple, list)):
        tokens = value
    else:
        return None
    try:
        indices = tuple(int(token) for token in tokens)
    except (ValueError, TypeError):
        return None
    if any(isinstance(token, bool) or re.fullmatch(r"\+?\d+", str(token).strip()) is None
           for token in tokens):
        return None
    if any(index < 1 for index in indices) or len(set(indices)) != len(indices):
        return None
    return indices


def _input_mapping(context):
    if not isinstance(context, dict) or context.get("kind") not in {"surface", "molecule"}:
        return ()
    values = context.get("input_indices")
    if not isinstance(values, (tuple, list)):
        return ()
    try:
        result = tuple(int(value) for value in values)
    except (TypeError, ValueError):
        return ()
    if any(isinstance(value, bool) or value != number or number < 1
           for value, number in zip(values, result, strict=True)):
        return ()
    return result


def mapped_input_index(context, atom):
    """Map a 1-based displayed POSCAR index to its original input identity."""
    mapping = _input_mapping(context)
    if not mapping or not isinstance(atom, dict):
        return None
    raw = atom.get("poscar_index")
    try:
        index = int(raw)
    except (ValueError, TypeError):
        return None
    if isinstance(raw, bool) or raw != index or not 1 <= index <= len(mapping):
        return None
    return mapping[index - 1]


def selection_groups(context, values):
    """Build POSCAR-indexed groups for exactly the currently displayed input."""
    mapping = _input_mapping(context)
    if not mapping:
        return []
    if context["kind"] == "surface":
        source_groups = (("surface_region", explicit_indices(values.get("surface_region_indices"))),)
    else:
        required = set(explicit_indices(values.get("required_anchor_indices")) or ())
        allowed = set(explicit_indices(values.get("anchors")) or ()) - required
        source_groups = (("allowed_anchor", allowed), ("required_anchor", required))
    groups = []
    for kind, source_indices in source_groups:
        selected = set(source_indices or ())
        indices = [position for position, original in enumerate(mapping, start=1) if original in selected]
        if indices:
            groups.append({"kind": kind, "indices": indices})
    return groups
