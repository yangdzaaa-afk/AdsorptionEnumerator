"""Cache a pymatgen POSCAR template while only adsorbate coordinates change.

Header, lattice, species grouping, substrate coordinate rows and selective
dynamics are produced once by pymatgen. Subsequent candidates replace only
their adsorbate coordinate rows, retaining all other template bytes.
"""

from __future__ import annotations

from numbers import Integral
import hashlib
from pathlib import Path

from monty.io import zopen
import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Poscar


class CandidatePoscarWriter:
    """Write candidates in a fixed atom order without rebuilding the slab.

    slab atom indices occupy the original [0, N) range, followed by the M
    adsorbate symbols. order is the full permutation selecting output rows
    from that combined sequence. coords passed to write are Cartesian M×3,
    in the original adsorbate order. Fractional positions are never wrapped.
    The first real candidate initializes the standard pymatgen template.
    """

    def __init__(self, slab, symbols, order, comment):
        if not isinstance(slab, Structure) or not len(slab) or not slab.is_ordered:
            raise ValueError("POSCAR writer 需要非空、有序的固定基底 Structure。")
        matrix = np.asarray(slab.lattice.matrix, dtype=float)
        if (not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-10
                or not np.isfinite(slab.cart_coords).all()):
            raise ValueError("基底晶胞与坐标必须有效且有限。")
        self._slab = slab.copy()
        self.symbols = tuple(str(symbol) for symbol in symbols)
        if not self.symbols:
            raise ValueError("POSCAR writer 需要至少一个吸附物原子。")
        values = tuple(order)
        total = len(slab) + len(self.symbols)
        if (len(values) != total
                or any(not isinstance(value, Integral) or isinstance(value, bool) for value in values)
                or sorted(int(value) for value in values) != list(range(total))):
            raise ValueError("order 必须是基底＋吸附物全部原子的完整整数排列。")
        self.order = tuple(int(value) for value in values)
        self.comment = str(comment)
        if "\n" in self.comment or "\r" in self.comment:
            raise ValueError("POSCAR 注释必须为单行。")
        self._lines = None
        self._adsorbate_rows = []
        self._inverse_lattice = None
        self._coordinate_start = None

    def _initialize_template(self, coords):
        combined = self._slab.copy()
        selective = "selective_dynamics" in combined.site_properties
        for symbol, coordinate in zip(self.symbols, coords, strict=True):
            combined.append(
                symbol, coordinate, coords_are_cartesian=True,
                properties={"selective_dynamics": [True, True, True]} if selective else None,
            )
        grouped = Structure.from_sites([combined[index] for index in self.order],
                                       to_unit_cell=False)
        if np.linalg.det(grouped.lattice.matrix) < 0:
            # Poscar.get_str emits -lattice for a left-handed input. Convert
            # fractional positions through Cartesian coordinates at the same
            # time so that atom positions remain physically unchanged.
            grouped = Structure(
                Lattice(-grouped.lattice.matrix), grouped.species,
                grouped.cart_coords, coords_are_cartesian=True,
                site_properties=grouped.site_properties, labels=grouped.labels,
            )
        template = Poscar(grouped, comment=self.comment).get_str(
            direct=True, significant_figures=16
        )
        lines = template.splitlines(keepends=True)
        header = next(
            (index for index in range(7, len(lines))
             if lines[index].strip().casefold() == "direct"), None
        )
        if header is None or len(lines) < header + 1 + len(grouped):
            raise ValueError("pymatgen 生成的 POSCAR 模板缺少完整 Direct 坐标段。")
        self._coordinate_start = header + 1
        self._inverse_lattice = np.linalg.inv(grouped.lattice.matrix)
        self._adsorbate_rows = []
        for output_index, source_index in enumerate(self.order):
            if source_index < len(self._slab):
                continue
            row = lines[self._coordinate_start + output_index]
            fields = row.split(maxsplit=3)
            if len(fields) != 4:
                raise ValueError("pymatgen POSCAR 原子行缺少固定属性后缀。")
            self._adsorbate_rows.append((
                output_index, source_index - len(self._slab), fields[3],
            ))
        self._lines = tuple(lines)

    def write(self, path, coords):
        coordinates = np.asarray(coords, dtype=float)
        if coordinates.shape != (len(self.symbols), 3) or not np.isfinite(coordinates).all():
            raise ValueError(f"吸附物坐标必须是有限的 ({len(self.symbols)}, 3) Cartesian 数组。")
        if self._lines is None:
            self._initialize_template(coordinates)
        fractional = coordinates @ self._inverse_lattice
        lines = list(self._lines)
        for output_index, adsorbate_index, suffix in self._adsorbate_rows:
            values = fractional[adsorbate_index]
            lines[self._coordinate_start + output_index] = (
                " ".join(f"{value:21.16f}" for value in values) + " " + suffix
            )
        content = "".join(lines)
        with zopen(Path(path), mode="wt", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        # The pipeline writes plain .vasp files. For compressed callers this
        # identifies the uncompressed UTF-8/LF content, not the gzip archive.
        return hashlib.sha256(content.encode("utf-8")).hexdigest()
