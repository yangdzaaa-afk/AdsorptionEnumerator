"""Periodic union must retain real topology, stackings and origin invariance."""

from collections import Counter
from copy import deepcopy
from pathlib import Path

from ase.build import fcc111, graphene
import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor
import pytest

from adsorption_support.site_backends import enumerate_joint_sites, merge_sites


def square(shear=0):
    return Structure(Lattice([[2.6, 0, 0], [shear * 2.6, 2.6, 0], [0, 0, 16]]),
                     ["Cu"] * 3, [[0, 0, 3], [0, 0, 5], [0, 0, 7]], coords_are_cartesian=True)


@pytest.mark.parametrize("shear", [0, 100])
def test_voronoi_periodic_endpoints_square_sheared_and_both_faces(shear):
    slab = square(shear)
    sites, info = enumerate_joint_sites(slab, backends=("native", "voronoi"), off_symmetry=0, side="both")
    assert Counter(s["site_type"] for s in sites) == {"ontop": 2, "bridge": 4, "hollow": 2}
    assert info["merged"] > 0
    for site in sites:
        assert site["normals"][0][2] * (1 if site["side"] == "top" else -1) > .99
        for atom in site["surface_atoms"]:
            np.testing.assert_allclose(atom["coordinate"], slab[atom["index"]].coords + np.array(atom["image"]) @ slab.lattice.matrix)
        if site["site_type"] == "hollow":
            assert len(site["surface_atoms"]) == 4
            assert "voronoi" in site["sources"]


def test_voronoi_origin_translation_preserves_physical_pair_distances():
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=8))
    first, _ = enumerate_joint_sites(slab, backends=("native", "voronoi"), off_symmetry=0)
    slab.translate_sites(range(len(slab)), [.5, 0, 0], frac_coords=True, to_unit_cell=True)
    second, _ = enumerate_joint_sites(slab, backends=("native", "voronoi"), off_symmetry=0)
    def signature(sites):
        return sorted((s["site_type"], len(s["surface_atoms"]), tuple(sorted(round(float(np.linalg.norm(a["coordinate"] - b["coordinate"])), 5)
                       for i, a in enumerate(s["surface_atoms"]) for b in s["surface_atoms"][i + 1:]))) for s in sites)
    assert signature(first) == signature(second)
    assert len({s["environment"] for s in first if s["site_type"] == "hollow"}) > 1


def test_union_never_merges_different_periodic_contact_topology():
    slab = square()
    sites, _ = enumerate_joint_sites(slab, backends=("native",), off_symmetry=0)
    bridge = next(s for s in sites if s["site_type"] == "bridge")
    other = deepcopy(bridge)
    other["surface_atoms"][1]["image"] = [4, 0, 0]
    assert len(merge_sites(slab, [bridge, other])) == 2


def test_catkit_actual_worker_retains_images_and_sources():
    installed = Path(__file__).resolve().parents[2] / ".backends/catkit"
    if not installed.is_dir():
        pytest.skip("isolated optional CatKit backend not installed")
    sites, info = enumerate_joint_sites(square(100), off_symmetry=0, side="both")
    assert Counter(s["site_type"] for s in sites) == {"ontop": 2, "bridge": 4, "hollow": 2}
    assert info["backends"]["catkit"]["bottom"]["compatibility"] == "catkit054-python312-numpy2-v1"
    assert all("catkit" in s["sources"] for s in sites)


def test_requested_backend_failure_is_explicit():
    with pytest.raises((ValueError, OSError)):
        enumerate_joint_sites(square(), backends=("catkit",), catkit_python="/no/such/python", off_symmetry=0)


def test_graphene_union_preserves_six_real_endpoints_and_excludes_diagonals():
    backends = ("native", "voronoi", "catkit") if (Path(__file__).resolve().parents[2] / ".backends/catkit").is_dir() else ("native", "voronoi")
    slab = AseAtomsAdaptor.get_structure(graphene(size=(2, 2, 1), vacuum=8))
    sites, info = enumerate_joint_sites(slab, off_symmetry=0, backends=backends)
    hollows = [s for s in sites if s["site_type"] == "hollow"]
    assert len(hollows) == 4
    assert all(len(s["surface_atoms"]) == 6 for s in hollows)
    for site in sites:
        if site["site_type"] == "bridge":
            a, b = site["surface_atoms"]
            assert np.linalg.norm(a["coordinate"] - b["coordinate"]) < 1.5
    assert info["union_sites"] == len(sites)
