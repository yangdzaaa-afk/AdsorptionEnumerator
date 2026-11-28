"""Read finite molecular components from periodic CIF coordinates.

ASE's covalent-radius neighbour list supplies atom-image bond edges. Integer
image offsets are propagated through each connected component before making
an isolated Molecule. A nonzero translation around a graph cycle identifies
a lattice-percolating network, which cannot be unwrapped as one molecule.
"""

from __future__ import annotations

from collections import Counter, deque
from pathlib import Path

from ase.neighborlist import natural_cutoffs, neighbor_list
import numpy as np
from pymatgen.core import Composition, Molecule, Structure
from pymatgen.io.ase import AseAtomsAdaptor


_BOND_SCALE = 1.25


def _components(path):
    path = Path(path).expanduser().resolve()
    try:
        structure = Structure.from_file(path)
    except Exception as exc:
        raise ValueError(f"无法读取分子 CIF：{path}；{exc}") from exc
    if not structure.is_ordered:
        raise ValueError("分子 CIF 含部分占据或无序原子，不能从中任意选择元素；请先提供确定的分子结构。")
    cell = np.asarray(structure.lattice.matrix, dtype=float)
    if not len(structure) or not np.isfinite(structure.cart_coords).all() or not np.isfinite(cell).all() or abs(np.linalg.det(cell)) < 1e-10:
        raise ValueError("分子 CIF 必须包含有效晶胞和有限原子坐标。")
    atoms = AseAtomsAdaptor.get_atoms(structure)
    first, second, images = neighbor_list(
        "ijS", atoms, natural_cutoffs(atoms, mult=_BOND_SCALE), self_interaction=False,
    )
    adjacency = [[] for _ in structure]
    for i, j, image in zip(first, second, images, strict=True):
        adjacency[int(i)].append((int(j), np.asarray(image, dtype=int)))
    visited = set()
    result = []
    for start in range(len(structure)):
        if start in visited:
            continue
        offsets = {start: np.zeros(3, dtype=int)}
        pending = deque([start])
        cycles = set()
        while pending:
            i = pending.popleft()
            visited.add(i)
            for j, image in adjacency[i]:
                proposed = offsets[i] + image
                if j not in offsets:
                    offsets[j] = proposed
                    pending.append(j)
                elif np.any(proposed != offsets[j]):
                    difference = tuple(int(value) for value in proposed - offsets[j])
                    # ± translations describe the same winding direction.
                    if next(value for value in difference if value) < 0:
                        difference = tuple(-value for value in difference)
                    cycles.add(difference)
        indices = sorted(offsets)
        translations = np.asarray([offsets[index] for index in indices], dtype=int)
        descriptor = {
            "component": len(result) + 1,
            "formula": Composition(Counter(structure[index].specie for index in indices)).reduced_formula,
            "atom_count": len(indices),
            "atom_indices": [index + 1 for index in indices],
            "finite": not cycles,
            "periodic_cycle_translations": [list(value) for value in sorted(cycles)],
        }
        result.append((descriptor, indices, translations))
    return path, structure, result


def inspect_molecular_cif(path) -> list[dict]:
    """Return stable one-based component choices, including network flags."""
    return [record[0] for record in _components(path)[2]]


def _available(records):
    return "；".join(
        f"component={item[0]['component']}：{item[0]['formula']}，{item[0]['atom_count']} 个原子"
        + ("，无限周期网络" if not item[0]["finite"] else "，有限分子")
        for item in records
    )


def read_molecular_cif(path, *, component=None) -> Molecule:
    """Unwrap one explicitly selected finite component; never pick a fragment.

    ``component`` is one-based. With more than one component, omitting it is
    an error even if all components have the same formula. The bond graph is
    a radius-based connectivity hypothesis; no formal charge, spin or bond
    order is inferred by this reader.
    """
    path, structure, records = _components(path)
    if component is None:
        if len(records) != 1:
            raise ValueError(
                f"CIF 含 {len(records)} 个成键组分，请明确选择，不能自动取其中一个。"
                f"可用组分：{_available(records)}。输入示例：{path.name}::component=1"
            )
        selected = 1
    else:
        try:
            selected = int(component)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"component 需要从 1 开始的组分编号。可用组分：{_available(records)}") from exc
        if isinstance(component, bool) or str(selected) != str(component).strip() or not 1 <= selected <= len(records):
            raise ValueError(f"component 需要从 1 到 {len(records)} 的组分编号。可用组分：{_available(records)}")
    descriptor, indices, translations = records[selected - 1]
    if not descriptor["finite"]:
        raise ValueError(
            f"component={selected}（{descriptor['formula']}）是无限周期成键网络，"
            f"不能转换成一个孤立吸附分子。可用组分：{_available(records)}"
        )
    coords = structure.cart_coords[indices] + translations @ structure.lattice.matrix
    return Molecule(
        [structure[index].specie for index in indices], coords,
        properties={"molecular_cif": {
            "path": str(path), "component": selected,
            "components": [item[0] for item in records],
            "atom_indices": descriptor["atom_indices"],
            "image_offsets": translations.tolist(),
            "connectivity": "ASE natural_cutoffs covalent radii × 1.25",
            "bond_order": "not_inferred", "identity": "charge_and_spin_not_assigned_by_cif_reader",
        }},
    )
