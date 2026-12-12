"""Canvas geometry in drawing units. No molecule conversions during pointer motion."""

import math


BOND_LENGTH = 65.


def template_offsets(template):
    """Match the sketch bond length and give six-membered rings vertical fusion edges."""
    atoms = template["atoms"]
    coords = [(atom["x"], atom["y"]) for atom in atoms]
    cx, cy = ((max(axis) + min(axis)) / 2 for axis in zip(*coords))
    edge = template["bonds"][0]
    a, b = coords[edge["i"]], coords[edge["j"]]
    scale = BOND_LENGTH / math.dist(a, b)
    angle = 0.
    if len(atoms) == 6 and len(template["bonds"]) == 6:
        angle = math.pi / 2 - math.atan2(b[1] - a[1], b[0] - a[0])
    c, s = scale * math.cos(angle), scale * math.sin(angle)
    return [((x - cx)*c - (y - cy)*s, (x - cx)*s + (y - cy)*c) for x, y in coords]


def fusion_target(drawing, pointer, zoom, size):
    """Pick an edge near the cursor or near the center of a potential adjoining ring.

    The wider region follows the scale of the actual bond, even after importing
    or resizing a drawing. Never use this tolerance for erasing or editing bonds.
    """
    atoms = drawing["atoms"]
    hits = []
    # Distance from a regular polygon's side to its center, in bond lengths.
    reach = .5 / math.tan(math.pi / size) if 3 <= size <= 8 else .87
    for index, edge in enumerate(drawing["bonds"]):
        a, b = (atoms[edge[k]] for k in ("i", "j"))
        dx, dy = b["x"] - a["x"], b["y"] - a["y"]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        x, y = pointer[0] - a["x"], pointer[1] - a["y"]
        along = abs((x*dx + y*dy) / length - length / 2)
        across = abs(x*dy - y*dx) / length
        direct = across <= min(.38 * length, 22 / zoom)
        if along > .48 * length or not direct and across > (reach + .30) * length:
            continue
        hits.append((not direct, math.hypot(along, across), index, direct))
    if not hits:
        return None
    _, _, index, direct = min(hits)
    return index, direct


def ring_centers(drawing, rings):
    """Annotate perimeter bonds with the center toward which an inner stroke belongs."""
    centers = {}
    for ring in rings:
        coords = [drawing["atoms"][i] for i in ring]
        center = tuple(sum(a[key] for a in coords) / len(coords) for key in ("x", "y"))
        for i, j in zip(ring, (*ring[1:], ring[0])):
            key = min(i, j), max(i, j)
            centers[key] = center if key not in centers else None
    return centers
