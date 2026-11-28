"""Budget allocation follows coarse topology, not 0.001-Angstrom descriptors."""

from collections import Counter
import json

from ase.build import fcc111, graphene
import numpy as np
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
import pytest

from adsorption_support.sites import enumerate_periodic_sites


def copper_slab():
    return AseAtomsAdaptor.get_structure(fcc111("Cu", size=(3, 3, 4), vacuum=8))


def perturbed(slab, seed):
    return Structure(
        slab.lattice, slab.species,
        slab.cart_coords + np.random.default_rng(seed).normal(0, .01, (len(slab), 3)),
        coords_are_cartesian=True,
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5, 7, 11, 42, 61453])
def test_small_relaxation_noise_keeps_four_fcc111_budget_classes(seed):
    slab = copper_slab()
    exact = enumerate_periodic_sites(slab, off_symmetry=0)
    noisy = enumerate_periodic_sites(perturbed(slab, seed), off_symmetry=0)
    expected = {"ontop": 9, "bridge": 27, "hollow": 18}
    assert Counter(record["site_type"] for record in exact) == expected
    assert Counter(record["site_type"] for record in noisy) == expected
    assert len({record["environment"] for record in exact}) == 4
    assert len({record["environment"] for record in noisy}) == 54
    assert len({record["budget_group"] for record in exact}) == 4
    assert len({record["budget_group"] for record in noisy}) == 4
    assert {record["budget_group"] for record in exact} == {
        record["budget_group"] for record in noisy
    }
    assert all(json.loads(record["budget_group"]) == json.loads(json.dumps(record["budget_features"]))
               for record in noisy)


def test_budget_topology_preserves_both_hollow_stackings_and_surface_sides():
    sites = enumerate_periodic_sites(copper_slab(), off_symmetry=0, side="both")
    for side in ("top", "bottom"):
        hollows = [record for record in sites if record["site_type"] == "hollow" and record["side"] == side]
        assert len({record["budget_group"] for record in hollows}) == 2
        features = [json.dumps(record["budget_features"]["subsurface_topology"]) for record in hollows]
        assert len(set(features)) == 2
    top = {record["budget_group"] for record in sites if record["side"] == "top"}
    bottom = {record["budget_group"] for record in sites if record["side"] == "bottom"}
    assert top.isdisjoint(bottom)


def test_vacancy_and_heterogeneous_site_budgets_remain_distinct():
    slab = copper_slab()
    top = np.flatnonzero(slab.cart_coords[:, 2] > slab.cart_coords[:, 2].max() - .1)
    slab.remove_sites([int(top[0])])
    slab.replace(int(top[-1]) - 1, "Ni")
    sites = enumerate_periodic_sites(slab, off_symmetry=0)
    ontops = [record for record in sites if record["site_type"] == "ontop"]
    assert any(record["budget_features"]["surface_elements"] == [("Ni", 1)] for record in ontops)
    copper_coordination = {
        tuple(value) for record in ontops
        if record["budget_features"]["surface_elements"] == [("Cu", 1)]
        for value, _ in record["budget_features"]["local_coordination"]
    }
    assert len(copper_coordination) > 1
    assert len({record["budget_group"] for record in ontops}) > 2


def test_off_symmetry_budget_inherits_patch_topology_without_position_explosion():
    ideal = enumerate_periodic_sites(copper_slab(), off_symmetry=2, seed=12)
    noisy = enumerate_periodic_sites(perturbed(copper_slab(), 7), off_symmetry=2, seed=12)
    assert len({record["budget_group"] for record in ideal}) == 6
    assert len({record["budget_group"] for record in noisy}) == 6
    assert {record["budget_group"] for record in ideal} == {
        record["budget_group"] for record in noisy
    }


@pytest.mark.parametrize("repeat", [1, 2, 3])
def test_graphene_hexagon_centers_have_six_real_periodic_carbon_endpoints(repeat):
    slab = AseAtomsAdaptor.get_structure(graphene(size=(repeat, repeat, 1), vacuum=8))
    sites = enumerate_periodic_sites(slab, off_symmetry=0)
    assert Counter(record["site_type"] for record in sites) == {
        "ontop": 2 * repeat ** 2, "bridge": 3 * repeat ** 2, "hollow": repeat ** 2,
    }
    hollows = [record for record in sites if record["site_type"] == "hollow"]
    bond_length = float(np.linalg.norm(slab.lattice.matrix[0])) / repeat / np.sqrt(3)
    for record in hollows:
        assert record["hollow_kind"] == "sixfold"
        atoms = record["surface_atoms"]
        assert len(atoms) == 6
        assert len({(atom["index"], tuple(atom["image"])) for atom in atoms}) == 6
        assert all(atom["element"] == "C" for atom in atoms)
        for atom in atoms:
            np.testing.assert_allclose(
                atom["coordinate"], slab[atom["index"]].coords + np.array(atom["image"]) @ slab.lattice.matrix
            )
            assert np.linalg.norm(atom["coordinate"] - record["coordinate"]) == pytest.approx(bond_length)
    for record in sites:
        if record["site_type"] == "bridge":
            first, second = record["surface_atoms"]
            assert np.linalg.norm(first["coordinate"] - second["coordinate"]) == pytest.approx(bond_length)
    assert all(record["exposed_surface_indices"] == list(range(len(slab))) for record in sites)


def test_pure_hollow_selection_still_reports_all_exposed_centers():
    slab = copper_slab()
    sites = enumerate_periodic_sites(slab, ("hollow",), off_symmetry=0)
    top = np.flatnonzero(slab.cart_coords[:, 2] > slab.cart_coords[:, 2].max() - .1).tolist()
    assert all(record["exposed_surface_indices"] == top for record in sites)
