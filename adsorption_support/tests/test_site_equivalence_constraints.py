"""Perturbed substrates, explicit periodic mappings and actual anchor bounds."""
from copy import deepcopy
from itertools import islice
from types import SimpleNamespace

from ase.build import fcc111, fcc100
import numpy as np
from pymatgen.core import Molecule
from pymatgen.io.ase import AseAtomsAdaptor
import pytest

from adsorption_support.binding import iter_binding_poses
from adsorption_support.geometry import SamplingOptions, SubstrateSymmetry
from adsorption_support.site_catalog import build_catalog, site_parameters
from adsorption_support.site_constraints import atoms_in_pool, endpoint_key, pose_allowed, relative_site_images, restrict_sites
from adsorption_support.site_identity import physical_site_key
from adsorption_support.site_symmetry import classify_sites, combination_id, representative_order


@pytest.mark.parametrize("noise", [.005, .02, .05])
def test_perturbed_cu_preserves_complete_sites_and_verified_approximate_members(noise):
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(4, 4, 3), vacuum=10))
    for i, delta in enumerate(np.random.default_rng(12).uniform(-noise, noise, (len(slab), 3))):
        slab.translate_sites([i], delta, frac_coords=False)
    before = slab.cart_coords.copy()
    payload = build_catalog(slab, site_parameters())
    assert len(payload["sites"]) == 96
    assert payload["summary"]["symmetry_groups"] == 96
    if noise < .05:
        assert payload["summary"]["approximate_groups"] == 4
    else:
        # This random perturbation exceeds the verified global mapping bound;
        # do not manufacture ideal symmetry just because the parent was Cu111.
        assert payload["summary"]["approximate_groups"] == 96
    np.testing.assert_array_equal(slab.cart_coords, before)
    for site in payload["sites"]:
        evidence = site["equivalence_evidence"].get("approximate_equivalence_id")
        if evidence:
            assert evidence["substrate_max_residual_A"] <= .10 + 1e-8
            assert evidence["representative"] == site["approximate_equivalence_id"]
            assert len(evidence["endpoint_mapping"]) == len(site["surface_atoms"])


def test_explicit_symmetry_atom_image_maps_and_budget_groups_are_independent():
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=10))
    symmetry = SubstrateSymmetry(slab, slab_tolerance=1e-5)
    for (rotation, translation), mapping in zip(symmetry.operations, symmetry.atom_mappings, strict=True):
        actual = slab.cart_coords @ rotation.T + translation + np.array(mapping["images"]) @ slab.lattice.matrix
        np.testing.assert_allclose(actual, slab.cart_coords[mapping["indices"]], atol=1e-5)
    sites = build_catalog(slab, site_parameters())["sites"]
    for i, site in enumerate(sites):
        site["budget_group"] = f"different-bin-{i}"
    assert classify_sites(slab, sites)["groups"] == 4


@pytest.mark.parametrize("defect", ["alloy", "vacancy", "distortion", "constraint"])
def test_real_local_inequivalence_survives(defect):
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(3, 3, 3), vacuum=10))
    if defect == "alloy":
        slab.replace(18, "Ag")
    elif defect == "vacancy":
        slab.remove_sites([18])
    elif defect == "distortion":
        slab.translate_sites([18], [.3, .16, .2], frac_coords=False)
    else:
        slab.add_site_property("selective_dynamics", [[False]*3 if i == 18 else [True]*3 for i in range(len(slab))])
    sites = build_catalog(slab, site_parameters())["sites"]
    tops = [s for s in sites if s["site_type"] == "ontop"]
    assert len({s["approximate_equivalence_id"] for s in tops}) > 1
    lookup = {s["site_id"]: s for s in sites}
    for site in sites:
        representative = lookup[site["approximate_equivalence_id"]]
        assert sorted(a["element"] for a in site["surface_atoms"]) == sorted(a["element"] for a in representative["surface_atoms"])


def test_square_perturbation_and_identity_preserve_distinct_endpoint_topologies():
    slab = AseAtomsAdaptor.get_structure(fcc100("Ag", size=(2, 2, 3), vacuum=10))
    slab.translate_sites([8], [.005, 0, .004], frac_coords=False)
    sites = build_catalog(slab, site_parameters())["sites"]
    assert any(len(s["surface_atoms"]) == 4 for s in sites if s["site_type"] == "hollow")
    first = sites[0]
    other = deepcopy(first)
    other["surface_atoms"][0]["index"] += 1
    assert physical_site_key(first) != physical_site_key(other)
    shifted = deepcopy(first)
    for atom in shifted["surface_atoms"]:
        atom["image"][0] += 1
    assert physical_site_key(first) == physical_site_key(shifted)


def test_pool_requires_one_translation_and_actual_selected_centers():
    pool = {(1, (0, 0, 0)), (2, (1, 0, 0))}
    assert atoms_in_pool([(1, (2, 0, 0)), (2, (3, 0, 0))], pool)
    assert not atoms_in_pool([(1, (0, 0, 0)), (2, (0, 0, 0))], pool)
    options = {"site_selection_mode": "pool", "_selected_endpoint_pool": pool,
               "_selected_site_groups": [pool]}
    pose = {"contacts": [{"molecule_index": 0, "surface_index": 1, "image": [0, 0, 0]}]}
    assert not pose_allowed(pose, options)  # Selecting bridge 1–2 does not select top 1.


def test_shared_bridge_endpoint_cannot_create_an_unselected_top_image():
    # The requested top (1,0) is distinct from the endpoint (1,+a) in a bridge.
    top = {(1, (0, 0, 0))}
    bridge = {(1, (1, 0, 0)), (2, (0, 0, 0))}
    options = {"site_selection_mode": "pool", "_selected_endpoint_pool": top | bridge,
               "_selected_site_groups": [top, bridge]}
    contacts = [{"molecule_index": 0, "surface_index": 1, "image": [1, 0, 0]},
                {"molecule_index": 1, "surface_index": 1, "image": [1, 0, 0]},
                {"molecule_index": 1, "surface_index": 2, "image": [0, 0, 0]}]
    assert not pose_allowed({"contacts": contacts}, options)
    contacts[0]["image"] = [0, 0, 0]
    assert pose_allowed({"contacts": contacts}, options)


def test_nearest_is_stable_whole_site_translation_in_slab_plane():
    cell = np.array([[10, 0, 0], [4, 8, 0], [0, 0, 20]])
    sites = [{"site_id": name, "coordinate": point,
              "surface_atoms": [{"index": i, "element": "Cu", "image": [0, 0, 0]}]}
             for i, (name, point) in enumerate([("a", [0, 0, 0]), ("b", [13, 8, 0]), ("c", [5, 0, 19])])]
    sites[1]["surface_atoms"].append({"index": 3, "element": "Ag", "image": [0, 1, 0]})
    source = deepcopy(sites)
    info = relative_site_images(sites[::-1], cell, (True, True, True), "nearest")
    assert sites == source
    assert [m["shift"] for m in info["members"]] == [[0, 0, 0], [-1, -1, 0], [0, 0, 0]]
    assert [a["image"] for a in info["members"][1]["partners"]] == [[-1, -1, 0], [-1, 0, 0]]
    assert info["spans"][0]["used_A"] == pytest.approx(1.)
    assert info["spans"][2]["used_A"] > info["spans"][2]["nearest_A"]
    with pytest.raises(ValueError, match="面内周期"):
        relative_site_images(sites, cell, (False, False, False), "nearest")


def test_incompatible_requests_fail_before_sampling():
    base = dict(site_catalog="catalog.json", selected_site_ids=["x", "y"])
    with pytest.raises(ValueError, match="最近像"):
        SamplingOptions.from_dict(dict(base, site_selection_mode="reference", site_image_policy="nearest"))
    with pytest.raises(ValueError, match="最近像"):
        SamplingOptions.from_dict(dict(base, site_selection_mode="pool", site_image_policy="nearest",
                                       selected_site_ids=["x", "y", "z", "w"]))
    with pytest.raises(ValueError, match="combination"):
        SamplingOptions.from_dict(dict(base, site_selection_mode="pool", site_combinations=[["x", "y"]]))
    with pytest.raises(ValueError, match="已选"):
        SamplingOptions.from_dict(dict(base, site_selection_mode="combination", site_combinations=[["x", "z"]]))


@pytest.mark.parametrize("mode", ["reference", "pool", "combination"])
def test_real_cross_periodic_bidentate_generation_obeys_selection(mode):
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=10))
    catalog = build_catalog(slab, site_parameters())
    tops = [s for s in catalog["sites"] if s["site_type"] == "ontop"]
    # Explicitly pick the neighboring image rather than allowing each endpoint
    # to wrap independently. A-C and same-index/different-image must not leak.
    tops[1] = deepcopy(tops[1])
    tops[1]["surface_atoms"][0]["image"] = [1, 0, 0]
    tops[1]["surface_atoms"][0]["coordinate"] = (slab[tops[1]["surface_atoms"][0]["index"]].coords + slab.lattice.matrix[0]).tolist()
    ids = [s["site_id"] for s in tops[:2]]
    sites, pool, combos = restrict_sites(tops, ids, mode, [ids] if mode == "combination" else [])
    options = SimpleNamespace(distance_scales=(1.,), azimuths=(0.,), tilts=(0.,), rolls=(0.,),
        max_denticity=2, site_selection_mode=mode, _selected_endpoint_pool=pool,
        _selected_site_groups=[{endpoint_key(a) for a in s["surface_atoms"]} for s in sites],
        _selected_site_combinations=combos)
    molecule = Molecule(["N", "N"], [[0, 0, 0], [5, 0, 0]])
    modes = [{"kind": "pair", "anchors": (0, 1), "denticity": 2,
              "requested_contact_pattern": "cross_center"}]
    poses = list(islice(iter_binding_poses(molecule, sites, modes, options, slab=slab), 100))
    assert poses
    if mode == "reference":
        assert any(not atoms_in_pool([(c["surface_index"], tuple(c["image"])) for c in p["contacts"]], pool) for p in poses)
    else:
        assert all(pose_allowed(p, options) for p in poses)
        assert all(atoms_in_pool([(c["surface_index"], tuple(c["image"])) for c in p["contacts"]], pool) for p in poses)


def test_representative_order_keeps_every_member_and_training_differences():
    sites = [{"site_id": str(i), "exact_equivalence_id": str(i),
              "approximate_equivalence_id": str(i % 2)} for i in range(6)]
    ordered = representative_order(sites)
    assert len(ordered) == len(sites)
    assert {s["approximate_equivalence_id"] for s in ordered[:2]} == {"0", "1"}
    assert representative_order(sites, approximate=False) == sites
    with pytest.raises(ValueError, match="指定组合"):
        SamplingOptions.from_dict({"site_selection_mode": "combination"})


def test_combination_class_uses_actual_labeled_centers_and_coherent_images():
    slab = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=10))
    symmetry = SubstrateSymmetry(slab, slab_tolerance=1e-5)
    centers = [{"index": i, "image": [0, 0, 0]} for i in (8, 9)]
    label = combination_id(centers, (0, 1), [0, 0, 1], symmetry)
    common_shift = [{**a, "image": [2, -1, 0]} for a in centers]
    assert combination_id(common_shift, (0, 1), [0, 0, 1], symmetry) == label
    distant = [centers[0], {**centers[1], "image": [2, 0, 0]}]
    assert combination_id(distant, (0, 1), [0, 0, 1], symmetry) != label


def test_weighted_sampling_preserves_supplemental_sites_and_releases_generators(monkeypatch):
    from adsorption_support import binding
    sites = [{"site_id": str(i), "approximate_equivalence_id": str(i % 2)} for i in range(6)]
    def poses(conformer, site, *args):
        for n in range(5):
            yield {"site": site["site_id"], "n": n}
    monkeypatch.setattr(binding, "_site_poses", poses)
    stats = {"constructed": 0, "active": 0, "peak_active": 0}
    actual = list(binding._representative_site_poses(None, sites, {}, {}, None, None, None, None,
                  set(), False, {}, stats))
    assert len(actual) == 30
    assert {r["site"] for r in actual} == {str(i) for i in range(6)}
    assert sum(r["site"] in {"0", "1"} for r in actual[:8]) == 6
    assert stats["constructed"] == 6 and stats["active"] == 0
