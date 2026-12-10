"""ASF proposals with their actual Delaunay atom/image ensembles.

ASF performs its own surface selection. Coordinates alone are never mapped
to a guessed nearest pair/triple. The ASF ensemble hook retains endpoints,
and shared co-circular normalization removes square/hexagon diagonals.
"""
from itertools import product
import importlib.metadata

import numpy as np
from pymatgen.analysis.adsorption import AdsorbateSiteFinder
from pymatgen.core import Lattice, Structure

from .sites import _planar_mesh


VERSION = "pymatgen-ensemble-topology-1"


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
    ensembles = []

    class TracedFinder(AdsorbateSiteFinder):
        def ensemble_center(self, site_list, indices, cartesian=True):
            check()
            result = super().ensemble_center(site_list, indices, cartesian=cartesian)
            ensembles.append((np.asarray(result), [site_list[int(i)] for i in indices]))
            return result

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
    finder.find_adsorption_sites(distance=0., put_inside=True, symm_reduce=0.,
                                near_reduce=0., no_obtuse_hollow=False)
    # ASF's 5x5 mesh starts at image (0,0). Its interior cell (2,2)
    # contains all edge-crossing ensembles; the boundary cell may not.
    mesh_shift = np.array([2, 2, 0]) @ context.reduced
    for coordinate, sites in ensembles:
        coordinate = coordinate @ frame.T - mesh_shift
        if context.central(coordinate):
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
