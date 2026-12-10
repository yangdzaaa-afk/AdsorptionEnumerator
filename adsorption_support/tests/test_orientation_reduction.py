"""Only verified substrate/contact/3D molecular orbits can omit directions."""
from copy import deepcopy

from ase.build import fcc111
import numpy as np
from pymatgen.core import Molecule
from pymatgen.io.ase import AseAtomsAdaptor
import pytest

from adsorption_support.binding import _single_poses
from adsorption_support.equivalence import ContactEquivalence
from adsorption_support.geometry import SamplingOptions, SubstrateSymmetry
from adsorption_support.sites import enumerate_periodic_sites


@pytest.mark.parametrize("broken", [False, True])
def test_exact_direction_reduction_preserves_independent_coverage(broken):
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=10))
    if broken:
        slab.add_site_property("selective_dynamics", [[True, False, False] for _ in slab])
    site = enumerate_periodic_sites(slab, ("ontop",), off_symmetry=0)[0]
    molecule = Molecule(["O", "C"], [[0., 0., 0.], [0., 0., 1.15]])
    options = SamplingOptions(azimuths=(0., 120., 240.), tilts=(45.,), rolls=(0.,), distance_scales=(1.,))
    mode = {"kind": "single", "anchors": [0]}
    full = list(_single_poses(molecule, site, mode, options, np.array(site["normals"][0])))
    options.site_sampling_policy = "representative_first_v1"
    options._substrate_symmetry = SubstrateSymmetry(slab)
    options._orientation_reduction_work = {}
    reduced = list(_single_poses(molecule, site, mode, options, np.array(site["normals"][0])))
    assert len(reduced) == (3 if broken else 1)
    matcher = ContactEquivalence(slab, molecule, 1e-7, approximate=True,
                                 substrate_symmetry=options._substrate_symmetry)
    for pose in reduced:
        matcher.match_or_add(pose["coords"], pose["contacts"])
    assert all(matcher.match_or_add(p["coords"], p["contacts"], add=False) is not None for p in full)
    assert options._orientation_reduction_work.get("omitted", 0) == len(full)-len(reduced)


def test_different_periodic_contact_topology_cannot_be_a_direction_stabilizer():
    from adsorption_support.equivalence import OrientationOrbit
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=10))
    molecule = Molecule(["O", "C"], [[0., 0., 0.], [0., 0., 1.15]])
    site = enumerate_periodic_sites(slab, ("ontop",), off_symmetry=0)[0]
    atom = site["surface_atoms"][0]
    contact = {"molecule_index": 0, "surface_index": atom["index"], "image": atom["image"]}
    other = deepcopy(contact)
    other["image"][0] += 1
    orbit = OrientationOrbit(molecule, SubstrateSymmetry(slab), np.asarray(site["coordinate"])+[0, 0, 2],
                             [contact, other], 0, np.array([0., 0., 1.]), {})
    assert len(orbit.actions) < 3


def test_pair_rolls_reuse_targets_without_changing_rigid_poses(monkeypatch):
    from adsorption_support import binding
    from adsorption_support.tests.test_binding import atom, site
    molecule = Molecule(["O", "C", "O"], [[-1., 0., 0.], [0., 1., 0.], [1., 0., 0.]])
    centers = [atom(0, [0., 0., 0.]), atom(1, [2.5, 0., 0.])]
    options = SamplingOptions(rolls=(0., 90., 180., 270.), distance_scales=(1.,))
    mode = {"kind": "pair", "anchors": [0, 2]}
    original, targets = binding._pair_targets, []
    def counted(*args, **kwargs):
        value = original(*args, **kwargs)
        targets.append(value.copy())
        return value
    monkeypatch.setattr(binding, "_pair_targets", counted)
    poses = list(binding._pair_pattern(molecule, site(centers), mode, centers, options, np.array([0., 0., 1.])))
    assert len(poses) == 4 and len(targets) == 1
    for pose in poses:
        expected = binding._rigid_pair(molecule.cart_coords, mode["anchors"], targets[0], pose["roll"])
        np.testing.assert_array_equal(pose["coords"], expected)
