"""Experimental feedback: fixed slab symmetry, contacts, replay and one budget."""

from copy import deepcopy

import numpy as np
from pymatgen.core import Lattice, Molecule, Structure
import pytest
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from adsorption_support.adaptive_sampling import AdaptiveSampler
from adsorption_support.binding import local_contact_poses, replay_local_coords
from adsorption_support.equivalence import StructuralNovelty
from adsorption_support.geometry import SamplingOptions
from adsorption_support.orientation import rigid_orientation
from adsorption_support.task_store import cli_argv
from adsorption_support.tests.test_adaptive_sampling import stream
from adsorption_support.tests import test_progressive_pipeline as pipeline_cases
from adsorption_support.tests.test_progressive_pipeline import source, parameters, read_result


program = pipeline_cases.program


@pytest.fixture
def interface():
    slab = Structure(Lattice.orthorhombic(8, 10, 20), ["Cu"], [[0, 0, 5]], coords_are_cartesian=True)
    molecule = Molecule(["N", "C", "O"], [[0, 0, 7], [.9, .4, 8], [1.4, -.5, 8.5]])
    contacts = [{"molecule_index": 0, "surface_index": 0, "image": [0, 0, 0],
                 "contact_type": "single_center", "contact_class": "chemical"}]
    return slab, molecule, contacts


def test_tiny_rotation_periodic_translation_and_slab_symmetry_do_not_earn_new_credit(interface):
    slab, molecule, contacts = interface
    novelty = StructuralNovelty(slab, molecule)
    coords = molecule.cart_coords
    assert novelty.observe(coords, contacts, candidate_id=11)["credit"] == 1
    for angle in (.2, 180):
        rotated = (coords - coords[0]) @ Rotation.from_euler("z", angle, degrees=True).as_matrix().T + coords[0]
        assert novelty.observe(rotated, contacts)["credit"] == 0
    shifted_contacts = [dict(contacts[0], image=[1, 0, 0])]
    assert novelty.observe(coords + slab.lattice.matrix[0], shifted_contacts)["credit"] == 0
    assert novelty.summary()["archive_size"] == 1


def test_new_geometry_and_contact_graph_have_distinct_credit_and_one_coherent_image(interface):
    slab, molecule, contacts = interface
    novelty = StructuralNovelty(slab, molecule)
    coords = molecule.cart_coords
    novelty.observe(coords, contacts)
    tilted = (coords - coords[0]) @ Rotation.from_euler("y", 60, degrees=True).as_matrix().T + coords[0]
    assert novelty.observe(tilted, contacts)["credit"] == .5
    assert novelty.observe(coords, [dict(contacts[0], contact_class="weak")])["credit"] == 1
    broken = coords.copy()
    broken[1] += slab.lattice.matrix[0]
    assert novelty.observe(broken, contacts)["credit"] == .5


def test_defect_is_not_promoted_to_approximate_slab_symmetry(interface):
    _, molecule, contacts = interface
    slab = Structure(Lattice.orthorhombic(8, 10, 20), ["Cu", "Ag"], [[0, 0, 5], [4.1, 0, 5]],
                     coords_are_cartesian=True)
    novelty = StructuralNovelty(slab, molecule)
    novelty.observe(molecule.cart_coords, contacts)
    different = novelty.observe(molecule.cart_coords + [4.1, 0, 0], [dict(contacts[0], surface_index=1)])
    assert different["credit"] == 1
    assert novelty.equivalence.base.slab_tolerance == 1e-5


def test_archive_limit_is_unknown_without_false_completeness(interface):
    slab, molecule, contacts = interface
    novelty = StructuralNovelty(slab, molecule, limit=1)
    novelty.observe(molecule.cart_coords, contacts)
    result = novelty.observe(molecule.cart_coords + [0, 0, 2], contacts)
    assert result["level"] == "archive_limit_unknown" and result["credit"] == 0
    assert novelty.summary()["used_to_delete_candidates"] is False


@pytest.mark.parametrize("kind,count", [("single", 6), ("free", 12)])
def test_local_proposals_replay_and_preserve_internal_geometry_and_anchor(interface, kind, count):
    _, molecule, contacts = interface
    coords = molecule.cart_coords
    parent = {"mode": {"kind": kind, "anchors": (0,) if kind == "single" else ()},
              "coords": coords, "normal": np.array([0, 0, 1.]), "contacts": contacts if kind == "single" else [],
              "orientation": rigid_orientation(np.eye(3), [0, 0, 0], [0, 0, 0], np.eye(3))}
    proposals = list(local_contact_poses(parent, 17))
    assert len(proposals) == count
    for pose in proposals:
        record = pose["local_proposal"]
        assert record["parent_candidate_id"] == 17
        np.testing.assert_allclose(replay_local_coords(coords, record), pose["coords"], atol=1e-12)
        np.testing.assert_allclose(pdist(coords), pdist(pose["coords"]), atol=1e-12)
        orientation = pose["orientation"]
        replay = (coords - orientation["reference_center"]) @ np.array(orientation["rotation_matrix_cartesian"]).T + orientation["translation_cartesian"]
        np.testing.assert_allclose(replay, pose["coords"], atol=1e-12)
        if kind == "single":
            np.testing.assert_array_equal(coords[0], pose["coords"][0])
            assert pose["contacts"] == contacts
    with pytest.raises(ValueError, match="父构型"):
        replay_local_coords(coords + 1, proposals[0]["local_proposal"])


def test_structural_credit_changes_yield_choice_without_spending_extra_budget():
    sampler = AdaptiveSampler([stream(i) for i in range(20)], 9, 9, novelty_policy="structural")
    first = second = None
    for turn in range(5):
        index = sampler.next_stream()
        if turn == 0:
            first = index
        if turn == 1:
            second = index
        sampler.feedback(index, accepted=True, novelty_credit=1. if turn == 1 else 0.)
    assert sampler.next_stream() == second != first
    sampler.feedback(second, accepted=True, novelty_credit=.5)
    assert sampler.summary()["sampled"] == 6
    assert sampler.summary()["structural_credit"] == 1.5


@pytest.mark.parametrize("credit", [None, True, -1., 1.1, float("nan"), float("inf")])
def test_invalid_credit_keeps_reservation_unspent(credit):
    sampler = AdaptiveSampler([stream(0)], 2, 2, novelty_policy="structural")
    index = sampler.next_stream()
    with pytest.raises(ValueError):
        sampler.feedback(index, accepted=True, novelty_credit=credit)
    assert sampler.summary()["sampled"] == 0 and sampler.summary()["pending_stream"] == index
    sampler.feedback(index, accepted=True, novelty_credit=.5)
    assert sampler.summary()["sampled"] == 1


def test_hydrogen_bond_donor_role_is_part_of_contact_topology(interface):
    slab, molecule, contacts = interface
    novelty = StructuralNovelty(slab, molecule)
    contacts = [dict(contacts[0], contact_class="hydrogen_bond", donor_index=1)]
    novelty.observe(molecule.cart_coords, contacts)
    assert novelty.observe(molecule.cart_coords, [dict(contacts[0], donor_index=2)])["credit"] == 1.


def test_cancelled_generation_drops_pending_reservation_without_spending_or_marking_exhausted():
    sampler = AdaptiveSampler([stream(0)], 2, 2)
    assert sampler.next_stream() == 0
    sampler.cancel()
    summary = sampler.summary()
    assert summary["sampled"] == summary["exhausted_streams"] == 0
    assert summary["pending_stream"] is None and summary["stop_reason"] == "cancelled"
    assert sampler.next_stream() is None


@pytest.mark.parametrize("values", [{"novelty_policy": "structural"}, {"local_refinement": True},
    {"search_strategy": "adaptive", "local_refinement": True},
    {"search_strategy": "adaptive", "novelty_policy": "unknown"}])
def test_invalid_optional_combinations_fail_explicitly(values):
    with pytest.raises(ValueError):
        SamplingOptions.from_dict(values)


def test_pipeline_local_global_share_budget_and_replay_options(program, tmp_path):
    settings = parameters(novelty_policy="structural", local_refinement=True,
                          distance_scales=[1.], max_candidates=48, budget_per_stratum=48)
    result = program.generate(source(tmp_path), "smiles:N", tmp_path / "out", offline=True, seed=17,
                              optimize=False, make_plot=False, site_types=["ontop"],
                              options=settings, log=lambda _: None)
    metadata, rows = read_result(result)
    assert metadata["scientific_defaults_version"] == "periodic-adaptive-structural-search-1.0+quality-1"
    raw_ids = {r["sampled_id"] for r in rows}
    assert len(raw_ids) == result["stats"]["sampled"] == metadata["adaptive_search"]["sampled"] <= 48
    local = [r for r in rows if r.get("local_proposal")]
    assert local and metadata["local_refinement"]["sampled"] == len({r["sampled_id"] for r in local})
    by_id = {r["candidate_id"]: r for r in rows}
    for row in local:
        proposal = row["local_proposal"]
        parent = by_id[proposal["parent_candidate_id"]]
        assert parent["file"] and parent["sampled_id"] < row["sampled_id"]
        predicted = replay_local_coords(parent["coords"], proposal)
        if row["repair"] is None:
            np.testing.assert_allclose(predicted, row["coords"], atol=1e-12)
    assert all(s["active"] == 0 for s in metadata["search_preparation"]["per_stream"])
    saved = {"options": settings}
    before = deepcopy(saved)
    replay = program.cli_settings(program.parser().parse_args(cli_argv(saved)[2:]))
    assert replay["options"]["novelty_policy"] == "structural"
    assert replay["options"]["local_refinement"] is True
    assert saved == before
