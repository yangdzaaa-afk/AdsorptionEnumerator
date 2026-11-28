"""Joint priors must change with both partners and retain exploration."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
from pymatgen.core import Lattice, Structure
import pytest

from adsorption_support.binding import _graph, enumerate_binding_modes, pose_streams
from adsorption_support.chemistry import annotate_surface_sites, apply_chemistry_policy
from adsorption_support.matching import add_surface_donor_modes, add_weak_contact_modes, match_site
from adsorption_support.pipeline import _plan, _redistribute_budget
from adsorption_support.screening import ContactScreen
from adsorption_support.tests.test_chemistry import molecular


def prepared(smiles):
    molecule = molecular(smiles)
    modes, analysis = apply_chemistry_policy(molecule, _graph(molecule), enumerate_binding_modes(molecule))
    return molecule, modes, analysis


def slab_sites():
    slab = Structure(Lattice.orthorhombic(18, 12, 24), ["Cu", "Mg", "O", "C", "O", "H"],
                     [[1, 1, 5], [5, 1, 5], [5, 3, 5], [9, 1, 5], [13, 1, 5], [13, 1, 5.98]],
                     coords_are_cartesian=True)
    sites = [{"site_type": "ontop", "site_index": index + 1, "side": "top",
              "coordinate": site.coords, "normals": [np.array([0., 0., 1.])],
              "environment": f"site-{index}", "surface_atoms": [{"index": index, "image": [0, 0, 0],
                                                                  "element": site.specie.symbol,
                                                                  "coordinate": site.coords}]}
             for index, site in enumerate(slab)]
    summary = annotate_surface_sites(slab, sites)
    return slab, sites, summary


def test_donor_and_pi_preferences_depend_on_real_surface_environment():
    _, modes, analysis = prepared("CO")
    _, sites, summary = slab_sites()
    oxygen = next(mode for mode in modes if mode["kind"] == "single" and mode["anchors"] == (1,))
    metal = match_site(oxygen, sites[0], analysis, summary)
    oxide_oxygen = match_site(oxygen, sites[2], analysis, summary)
    assert metal["factor"] > oxide_oxygen["factor"] > 0
    assert oxide_oxygen["tier"] == "exploration"
    _, rings, ring_analysis = prepared("c1ccccc1")
    ring = next(mode for mode in rings if mode["kind"] == "ring")
    assert match_site(ring, sites[3], ring_analysis, summary)["factor"] > oxide_oxygen["factor"]
    assert metal["adsorption_energy_predicted"] is False


def test_joint_weight_reaches_actual_stratum_budget_and_all_environments_survive():
    molecule, modes, analysis = prepared("CO")
    slab, sites, surface = slab_sites()
    mode = next(mode for mode in modes if mode["kind"] == "single" and mode["anchors"] == (1,))
    options = SimpleNamespace(max_denticity=1, distance_scales=(1.,), free_orientations=0,
                              azimuths=(0.,), tilts=(0.,), rolls=(0.,),
                              chemistry_policy="chon", _molecular_analysis=analysis, _surface_analysis=surface)
    streams = pose_streams(molecule, sites, [mode], options, slab=slab)
    assert len(streams) == len(sites)
    allocations = _plan(streams, SimpleNamespace(max_candidates=18, budget_per_stratum=10))[1]
    budgets = {stream["environment"]: value for stream, value in zip(streams, allocations, strict=True)}
    assert budgets["site-0"] > budgets["site-2"]
    assert min(allocations) >= 1
    assert all(stream["joint_match"]["rules"] for stream in streams)


@pytest.mark.parametrize("smiles,eligible", [("CN", True), ("C[NH3+]", False),
                                            ("CC(=O)N", False), ("c1cc[nH]c1", False)])
def test_surface_hydrogen_bond_donor_targets_molecular_acceptors_not_every_n(smiles, eligible):
    _, modes, analysis = prepared(smiles)
    expanded = add_surface_donor_modes(modes, analysis)
    n_indices = {atom["index"] - 1 for atom in analysis["atoms"] if atom["element"] == "N"}
    reverse = [mode for mode in expanded if mode.get("interaction_type") == "surface_hydrogen_bond"
               and set(mode["anchors"]) & n_indices]
    assert bool(reverse) is eligible


def test_surface_donor_geometry_and_periodic_images_are_explicit_and_screenable():
    molecule, modes, analysis = prepared("N")
    slab, sites, surface = slab_sites()
    modes = add_surface_donor_modes(modes, analysis)
    reverse = [mode for mode in modes if mode.get("interaction_type") == "surface_hydrogen_bond"]
    options = SimpleNamespace(max_denticity=1, distance_scales=(1.,), free_orientations=0,
                              azimuths=(0.,), tilts=(0.,), rolls=(0.,), chemistry_policy="chon",
                              _molecular_analysis=analysis, _surface_analysis=surface)
    streams = pose_streams(molecule, sites, reverse, options, slab=slab)
    assert len(streams) == 1
    pose = next(streams[0]["generator"])
    edge = pose["contacts"][0]
    assert edge["surface_donor_index"] == 4 and edge["surface_index"] == 5
    assert edge["contact_class"] == "hydrogen_bond"
    assert edge["surface_donor_image"] == [0, 0, 0]
    screen = ContactScreen(slab, SimpleNamespace(collision_scale=.65))
    reason, flags, metrics = screen.evaluate(pose["coords"], [site.specie.symbol for site in molecule], pose["contacts"])
    assert reason is None
    assert metrics["hydrogen_bond_angles"] == pytest.approx([180.])
    assert "hydrogen_bond_direction_unknown" not in flags
    translated = deepcopy(pose)
    translated["coords"] += slab.lattice.matrix[0]
    for contact in translated["contacts"]:
        contact["image"][0] += 1
        contact["surface_donor_image"][0] += 1
    assert screen.evaluate(translated["coords"], [site.specie.symbol for site in molecule], translated["contacts"])[2]["hydrogen_bond_angles"] == pytest.approx([180.])


def test_free_pose_randomness_is_independent_of_other_modes_and_priority_order():
    molecule, modes, _ = prepared("CCO")
    slab, sites, _ = slab_sites()
    free = next(mode for mode in modes if mode["kind"] == "free")
    single = next(mode for mode in modes if mode["kind"] == "single")
    options = SimpleNamespace(max_denticity=1, distance_scales=(1.,), free_orientations=3,
                              azimuths=(0.,), tilts=(0.,), rolls=(0.,))
    first = pose_streams(molecule, sites[:1], [free], options, slab=slab)
    second = pose_streams(molecule, sites[:1], [single, free], options, slab=slab)
    observed = list(first[0]["generator"])
    reordered = list(next(stream for stream in second if stream["mode"]["kind"] == "free")["generator"])
    for left, right in zip(observed, reordered, strict=True):
        np.testing.assert_allclose(left["coords"], right["coords"], atol=1e-10)


def test_exhausted_stratum_returns_unused_budget_without_losing_caps_or_prior_samples():
    streams = [{"budget_weight": 4.}, {"budget_weight": 2.}, {"budget_weight": 1.}]
    coverage = [{"allocation": 6, "sampled": 1, "generator_exhausted": True},
                {"allocation": 2, "sampled": 2, "generator_exhausted": False},
                {"allocation": 2, "sampled": 1, "generator_exhausted": False}]
    recipients = _redistribute_budget(streams, coverage, 6)
    assert set(recipients) == {1, 2}
    assert sum(item["allocation"] for item in coverage) == 10
    assert coverage[0]["allocation"] == 1
    assert all(item["sampled"] <= item["allocation"] <= 6 for item in coverage)
    assert coverage[1]["allocation"] >= coverage[2]["allocation"]


def test_closed_shell_donor_and_ring_keep_distinct_strong_and_weak_channels():
    for smiles, kind in (("CO", "single"), ("c1ccccc1", "ring")):
        _, modes, analysis = prepared(smiles)
        expanded = add_weak_contact_modes(modes, analysis)
        interactions = {mode.get("interaction_type") for mode in expanded if mode["kind"] == kind}
        assert None in interactions
        assert ("weak_atomic_contact" if kind == "single" else "weak_face") in interactions


def test_unknown_or_unsupported_molecular_analysis_keeps_original_modes():
    _, modes, _ = prepared("c1ccccc1")
    original = [dict(mode) for mode in modes]
    assert add_weak_contact_modes(modes, {"status": "graph_unknown", "atoms": []}) == original
    assert add_weak_contact_modes(modes, {"status": "unsupported_elements", "atoms": []}) == original


def test_joint_match_metadata_describes_the_same_site_average_used_for_budget():
    molecule, modes, analysis = prepared("CO")
    slab, sites, surface = slab_sites()
    mixed = [dict(sites[0], environment="mixed", budget_group="mixed"),
             dict(sites[2], environment="mixed", budget_group="mixed")]
    mode = next(mode for mode in modes if mode["kind"] == "single" and mode["anchors"] == (1,))
    options = SimpleNamespace(max_denticity=1, distance_scales=(1.,), free_orientations=0,
                              azimuths=(0.,), tilts=(0.,), rolls=(0.,), chemistry_policy="chon",
                              _molecular_analysis=analysis, _surface_analysis=surface)
    streams = pose_streams(molecule, mixed, [mode], options, slab=slab)
    assert len(streams) == 1
    stream = streams[0]
    factors = [match_site(mode, site, analysis, surface)["factor"] for site in mixed]
    assert stream["joint_match"]["factor"] == pytest.approx(np.mean(factors))
    assert stream["budget_weight"] == pytest.approx(mode["chemistry_weight"] * np.mean(factors))
    assert stream["joint_match"]["minimum_factor"] == pytest.approx(min(factors))
    assert stream["joint_match"]["maximum_factor"] == pytest.approx(max(factors))
    assert stream["joint_match"]["site_count"] == 2
    assert len(stream["joint_match"]["rules"]) >= 2
