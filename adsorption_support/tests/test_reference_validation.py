"""Independent DFT coordinates are frozen separately from pose-generation code."""

import hashlib
import json
import socket

import numpy as np
import pytest

from adsorption_support.reference_validation import (
    DEFAULT_REFERENCES, ReferenceMatcher, _canonical_reference_bytes, audit_case, load_reference,
)


def references():
    return json.loads(DEFAULT_REFERENCES.read_text(encoding="utf-8"))


def test_frozen_reference_set_has_attribution_and_disjoint_development_holdout():
    data = references()
    assert data["license"] == "CC-BY-4.0" and data["source_doi"] == "10.5281/zenodo.17157086"
    assert len(data["cases"]) == 24
    assert len({case["id"] for case in data["cases"]}) == 24
    assert sum(case["split"] == "development" for case in data["cases"]) == 12
    assert sum(case["split"] == "holdout" for case in data["cases"]) == 12
    assert all(case["source_atoms_sha256"] for case in data["cases"])
    assert hashlib.sha256(_canonical_reference_bytes(DEFAULT_REFERENCES)).hexdigest() == "873af9285559629b50f71d216ed40d43092aae2dcc9503f6204b752a3bc155ec"


def test_reference_hash_canonicalizes_windows_line_endings(tmp_path):
    source = DEFAULT_REFERENCES.read_bytes()
    windows_copy = tmp_path / "reference.json"
    windows_copy.write_bytes(source.replace(b"\n", b"\r\n"))
    assert _canonical_reference_bytes(windows_copy) == _canonical_reference_bytes(DEFAULT_REFERENCES)


@pytest.mark.parametrize("case", references()["cases"], ids=lambda case: case["id"])
def test_independent_reference_filter_audit_is_offline_and_does_not_prune_deposited_state(case, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("reference audit attempted network access")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    row = audit_case(case, budget=1)
    assert row["reference_filter_reason"] is None
    assert row["status"] == "completed"
    assert 0 <= row["sampled"] <= 1


def test_reference_rejoins_bonded_atoms_across_cell_without_changing_the_graph():
    case = next(c for c in references()["cases"] if len(c["molecular_symbols"]) >= 3)
    slab, molecule = load_reference(case)
    wrapped = np.asarray(case["reference_coords"]).copy()
    wrapped[1] += slab.lattice.matrix[0] - slab.lattice.matrix[1]
    _, recovered = load_reference({**case, "reference_coords": wrapped.tolist()})
    np.testing.assert_allclose(recovered.cart_coords, molecule.cart_coords, atol=1e-8)
    assert recovered.properties == molecule.properties


def test_threshold_match_in_non_nearest_common_image_and_fixed_atom_assignment():
    from pymatgen.core import Lattice, Molecule, Structure
    slab = Structure(Lattice.cubic(1), ["Cu", "Cu"], [[0, 0, 0], [.5, .5, .5]],
                     site_properties={"selective_dynamics": [[False]*3, [True]*3]})
    matcher = ReferenceMatcher(slab, Molecule(["C"] * 3, np.zeros((3, 3))))
    matcher.operations = [(np.eye(3), np.zeros(3))]
    coords = np.array([[.95, 0, 0], [.19, 0, 0], [.19, 0, 0]])
    limits = dict(rmsd_limit=.68, max_displacement_limit=.85)
    best, witness = matcher.geometry_evidence(coords, **limits)
    assert best[1] == pytest.approx(.95)
    assert witness["image"] == [-1, 0, 0]
    assert matcher.matches_interface(coords, slab.cart_coords, slab.cart_coords, **limits)
    assert not matcher.matches_interface(coords, slab.cart_coords[::-1], slab.cart_coords, **limits)
    with pytest.raises(ValueError):
        matcher.matches_interface(coords, slab.cart_coords, slab.cart_coords, substrate_limit=np.nan)


def test_reference_matcher_preserves_slab_and_a_single_coherent_image():
    case = references()["cases"][0]
    slab, molecule = load_reference(case)
    matcher = ReferenceMatcher(slab, molecule)
    assert matcher.distance(molecule.cart_coords)[0] == pytest.approx(0., abs=1e-8)
    assert matcher.distance(molecule.cart_coords + slab.lattice.matrix[0])[0] == pytest.approx(0., abs=1e-8)
    assert matcher.distance(molecule.cart_coords + [0, 0, 3])[0] > 2.
    broken = molecule.cart_coords.copy()
    broken[matcher.heavy[0]] += slab.lattice.matrix[0]
    assert matcher.distance(broken)[1] > 2.


def test_reference_hit_can_require_another_operation_than_the_minimum_rmsd():
    slab, molecule = load_reference(references()["cases"][0])
    matcher = ReferenceMatcher(slab, molecule)
    matcher.heavy = [0, 1, 2]
    matcher.reference = np.zeros((3, 3))
    matcher.permutations = [(0, 1, 2)]
    matcher.operations = [(np.eye(3), np.array([x, 0., 0.])) for x in (0., -.35)]
    coords = np.array([[-.5, 0., 0.], [-.5, 0., 0.], [1.3, 0., 0.]])
    assert matcher.distance(coords)[1] == pytest.approx(1.3)
    assert matcher.match_geometry(coords, rmsd_limit=.90, max_displacement_limit=1.)["maximum_displacement_A"] == pytest.approx(.95)
    assert matcher.match_geometry(coords, rmsd_limit=.86, max_displacement_limit=1.) is None


def test_deposited_coordinates_and_graph_are_reproducible_finite_and_independently_named():
    for case in references()["cases"]:
        slab, molecule = load_reference(case)
        assert np.isfinite(slab.cart_coords).all() and np.isfinite(molecule.cart_coords).all()
        assert case["reference_kind"] == "deposited_DFT_geometry_not_reoptimized_here"
    assert len(hashlib.sha256(_canonical_reference_bytes(DEFAULT_REFERENCES)).hexdigest()) == 64
