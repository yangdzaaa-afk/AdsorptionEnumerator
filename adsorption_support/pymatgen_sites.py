"""ASF proposals with their actual Delaunay atom/image ensembles.

ASF performs its own surface selection. Coordinates alone are never mapped
to a guessed nearest pair/triple. ASF's actual mesh supplies Delaunay endpoints,
and shared co-circular normalization removes square/hexagon diagonals.
"""
from itertools import product
import importlib.metadata
from importlib import import_module

import numpy as np
from pymatgen.analysis.adsorption import AdsorbateSiteFinder
from pymatgen.core import Lattice, Structure
from scipy.spatial import Delaunay

from .sites import _planar_mesh


VERSION = "pymatgen-ensemble-topology-2"


def enumerate_asf(context, face, *, cancel_event=None):
    from .site_backends import _tessellation_artifact

    def check():
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("pymatgen 位点枚举已取消。")

    check()
    frame = context.frame.copy()
    if face == "bottom":
        frame[:, 1:] *= -1
    # No native surface_properties are supplied: ASF selects independently.
    aligned = Structure(Lattice(context.reduced @ frame), context.original.species,
        context.centers @ frame, coords_are_cartesian=True,
        site_properties={"adsorption_original_index": list(range(len(context.original)))})
    class TracedFinder(AdsorbateSiteFinder):
        def get_extended_surface_mesh(self, *args, **kwargs):
            check()
            self.traced_mesh = super().get_extended_surface_mesh(*args, **kwargs)
            return self.traced_mesh

    finder = TracedFinder(aligned, mi_vec=[0., 0., 1.])

    def endpoint(site, shift=None):
        index = int(site.properties["adsorption_original_index"])
        coordinate = site.coords @ frame.T
        if shift is not None:
            coordinate = coordinate - shift
        fractional = context.original.lattice.get_fractional_coords(coordinate - context.original[index].coords)
        image = np.rint(fractional).astype(int)
        if np.linalg.norm((fractional - image) @ context.cell) > 1e-5:
            raise ValueError("pymatgen 端点无法对应原始原子和整数周期镜像。")
        return {"index": index, "image": image.tolist(), "coordinate": coordinate,
                "element": context.original[index].specie.symbol}

    exposed = sorted(int(s.properties["adsorption_original_index"]) for s in finder.surface_sites)
    records = []
    for site in finder.surface_sites:
        atom = endpoint(site)
        records.append(context.record(atom["coordinate"], [atom], face, "pymatgen"))
    # Invoke the real public ASF API with complete sites, not symmetry reps.
    public = finder.find_adsorption_sites(distance=0., put_inside=True, symm_reduce=0.,
                                         near_reduce=0., no_obtuse_hollow=False)
    # Recent pymatgen-core vectorizes ensemble centers and no longer invokes
    # ensemble_center(). Trace the real mesh instead and reconstruct the same
    # Delaunay ensembles, checking their centers against the public API output.
    # This is topology from ASF's mesh, not a nearest-endpoint guess.
    mesh = finder.traced_mesh
    rotation = import_module(AdsorbateSiteFinder.__module__).get_rot(finder.slab)
    triangulation = Delaunay([rotation.operate(s.coords)[:2] for s in mesh])
    ensembles = []
    for triangle in triangulation.simplices:
        check()
        if -1 in triangle:
            continue
        ensembles.append(("hollow", triangle))
        ensembles.extend(("bridge", [triangle[a], triangle[b]]) for a, b in ((0, 1), (1, 2), (0, 2)))
    # ASF's 5x5 mesh starts at image (0,0). Its interior cell (2,2)
    # contains all edge-crossing ensembles; the boundary cell may not.
    mesh_shift = np.array([2, 2, 0]) @ context.reduced
    public_fractional = {kind: np.asarray([aligned.lattice.get_fractional_coords(p) for p in public[kind]])
                         for kind in ("bridge", "hollow")}
    for kind, indices in ensembles:
        sites = [mesh[int(i)] for i in indices]
        coordinate = np.mean([s.coords for s in sites], axis=0) @ frame.T - mesh_shift
        if context.central(coordinate):
            targets = public_fractional[kind]
            if not len(targets):
                continue
            delta = aligned.lattice.get_fractional_coords(coordinate @ frame) - targets
            delta[:, :2] -= np.rint(delta[:, :2])
            if not np.any(np.linalg.norm(delta @ aligned.lattice.matrix, axis=1) <= 1e-6):
                raise ValueError("ASF Delaunay 端点与公共 API 位点输出不一致。")
            records.append(context.record(coordinate, [endpoint(s, mesh_shift) for s in sites], face, "pymatgen"))

    # Normalize ASF's selected surface with the same polygon semantics used
    # by native/union: e.g. a square is one fourfold hole, not two triangles.
    cloud = []
    for ix, iy in product(range(-1, 2), repeat=2):
        shift = np.array([ix, iy, 0]) @ context.reduction
        for site in finder.surface_sites:
            atom = endpoint(site)
            atom["coordinate"] = atom["coordinate"] + shift @ context.cell
            atom["image"] = (np.array(atom["image"]) + shift).tolist()
            cloud.append(atom)
    polygons = []
    if len(cloud) >= 3:
        points = np.asarray([a["coordinate"] for a in cloud])
        _, patches, _ = _planar_mesh(points @ context.frame[:, :2], context.scale,
                                      points @ context.normal)
        for vertices in patches:
            check()
            atoms = [cloud[int(i)] for i in vertices]
            coordinate = np.mean([a["coordinate"] for a in atoms], axis=0)
            if context.central(coordinate):
                polygons.append(context.record(coordinate, atoms, face, "pymatgen"))
    raw_count = len(records)
    records = [s for s in records if not _tessellation_artifact(s, polygons)] + polygons
    for site in records:
        site["exposed_surface_indices"] = exposed
        site["surface_selection"] = "pymatgen_independent_height_0.9A"
    return records, {"version": VERSION, "package_version": importlib.metadata.version("pymatgen"),
        "status": "completed", "surface_selection": "independent_ASF_height_0.9A",
        "exposed_indices": exposed, "raw_proposals": raw_count, "proposals": len(records),
        "polygon_normalization": "shared_periodic_cocircular_mesh",
        "limitations": "height_selection;not_full_3D_accessibility_or_surface_completeness"}
