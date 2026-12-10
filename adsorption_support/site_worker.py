"""Isolated CatKit 0.5.4 adapter. Read one JSON request, emit one JSON reply.

Compatibility transformations are confined to this child interpreter. The
installed distribution and shared Python/NumPy modules are never modified.
"""

from __future__ import annotations

import contextlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import json
import sys


class _CatKitCompatibility(importlib.abc.MetaPathFinder):
    patches = {
        "catkit.gen": [("from collections import MutableMapping", "from collections.abc import MutableMapping")],
        "catkit.gen.adsorption": [
            ("np.in1d(index, surface_atoms)", "np.isin(index, surface_atoms)"),
            ("np.array(self.r1_topology)", "np.array(self.r1_topology, dtype=object)"),
            ("np.array(self.r2_topology)", "np.array(self.r2_topology, dtype=object)"),
            ("topology = np.array(topology)", "topology = np.array(topology, dtype=object)"),
        ],
    }

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.patches:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None:
            return None
        patches = self.patches[fullname]

        class Loader(importlib.machinery.SourceFileLoader):
            def get_code(self, name):
                source = self.get_data(self.path).decode("utf-8")
                for old, new in patches:
                    if source.count(old) != 1:
                        raise ImportError(f"CatKit source differs from supported 0.5.4: {old}")
                    source = source.replace(old, new)
                return compile(source, self.path, "exec")

        spec.loader = Loader(fullname, spec.origin)
        return spec


def catkit_sites(request):
    if request.get("catkit_path"):
        sys.path.insert(0, request["catkit_path"])
    version = importlib.metadata.version("CatKit")
    if version != "0.5.4":
        raise ImportError(f"supported CatKit version is 0.5.4, found {version}")
    sys.meta_path.insert(0, _CatKitCompatibility())
    from ase import Atoms
    from catkit.gen.adsorption import AdsorptionSites

    atoms = Atoms(request["symbols"], positions=request["positions"],
                  cell=request["cell"], pbc=(True, True, False))
    sites = AdsorptionSites(atoms, surface_atoms=request["surface_indices"])
    indices = sites.get_periodic_sites()
    vectors = sites.get_adsorption_vectors(unique=False)
    records = []
    for index, direction in zip(indices, vectors, strict=True):
        endpoints = [{"index": int(sites.index[vertex]),
                      "coordinate": sites.coordinates[vertex].tolist()}
                     for vertex in sites.r1_topology[index]]
        records.append({"coordinate": sites.coordinates[index].tolist(),
                        "normal": direction.tolist(), "endpoints": endpoints})
    return {"sites": records, "version": version, "compatibility": "catkit054-python312-numpy2-v1"}


def external_sites(request):
    """Optional packages execute in a cancellable child, without global patches."""
    if request.get("package_path"):
        sys.path.insert(0, request["package_path"])
    import numpy as np
    from ase import Atoms
    atoms = Atoms(request["symbols"], positions=request["positions"],
                  cell=request["cell"], pbc=request["pbc"])
    name = request["backend"]
    if name == "autoadsorbate":
        from autoadsorbate.autoadsorbate import Surface
        surface = Surface(atoms, mode="slab" if any(atoms.pbc) else "particle")
        rows = surface.site_df.to_dict("records")
        records = [{"coordinate": np.asarray(s["coordinates"]).tolist(), "normal": np.asarray(s["n_vector"]).tolist(),
                    "indices": [int(i) for i in s["topology"]]} for s in rows]
        family = "autoadsorbate_shrinkwrap"
    else:
        from acat.adsorption_sites import SlabAdsorptionSites, ClusterAdsorptionSites
        from acat.settings import CustomSurface, adsorbate_elements
        excluded = sorted(set(request["symbols"]) & set(adsorbate_elements))
        if excluded:
            raise ValueError("ACAT would remove substrate elements: " + ",".join(excluded)
                             + "; use native spatial or AutoAdsorbate for this substrate")
        if any(atoms.pbc):
            surface = SlabAdsorptionSites(atoms, surface=CustomSurface(atoms), composition_effect=True)
            family = "acat_custom_reference"
        else:
            surface = ClusterAdsorptionSites(atoms, composition_effect=True)
            family = "acat_cluster"
        records = [{"coordinate": np.asarray(s["position"]).tolist(), "normal": np.asarray(s["normal"]).tolist(),
                    "indices": [int(i) for i in s["indices"]], "site_label": s["site"]} for s in surface.get_sites()]
    valid = [r for r in records if np.shape(r["coordinate"]) == (3,) and np.shape(r["normal"]) == (3,)
             and np.isfinite(r["coordinate"]).all() and np.isfinite(r["normal"]).all()
             and np.linalg.norm(r["normal"]) > 1e-8 and r["indices"]]
    return {"sites": valid, "version": importlib.metadata.version(name), "algorithm_family": family,
            "symmetry_reduced": False, "input_atoms": len(atoms), "worker_threads": 1,
            "invalid_proposals_skipped": len(records)-len(valid)}


def main():
    from .text_protocol import configure_utf8_stdio
    configure_utf8_stdio()
    try:
        request = json.load(sys.stdin)
        with contextlib.redirect_stdout(sys.stderr):
            result = external_sites(request) if request.get("backend") in {"acat", "autoadsorbate"} else catkit_sites(request)
        # Serialize completely before publishing; NaN must never leave a
        # partial success object followed by a second error JSON object.
        sys.stdout.write(json.dumps({"ok": True, **result}, allow_nan=False))
    except Exception as error:
        json.dump({"ok": False, "error": f"{type(error).__name__}: {error}"}, sys.stdout)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
