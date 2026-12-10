"""Approximate representative grouping stays explicit and non-transitive."""

import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from ase.build import fcc111
import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar
import pytest
from scipy.optimize import linear_sum_assignment

from adsorption_support.geometry import SamplingOptions, SurfaceDeduplicator, surface_frame


@pytest.fixture
def perturbed_slab():
    base = AseAtomsAdaptor.get_structure(fcc111("Cu", size=(2, 2, 3), vacuum=8))
    return Structure(
        base.lattice,
        base.species,
        base.cart_coords + np.random.default_rng(101).normal(0, 0.01, (len(base), 3)),
        coords_are_cartesian=True,
        site_properties={"selective_dynamics": [[False] * 3] * 4 + [[True] * 3] * 8},
    )


@pytest.fixture(scope="module")
def program():
    script = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("adsorption_similarity_pipeline", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_similarity_is_explicit_and_default_options_keep_strict_mode():
    assert SamplingOptions().similarity_tol == 0
    assert SamplingOptions.from_dict({}).similarity_tol == 0
    assert SamplingOptions.from_dict({"similarity_tol": 0.2}).similarity_tol == 0.2


@pytest.mark.parametrize("value", [-0.01, float("inf"), float("nan")])
def test_similarity_tolerance_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="similarity_tol"):
        SamplingOptions.from_dict({"similarity_tol": value})


def test_approximate_symmetry_groups_poses_that_strict_mode_retains(perturbed_slab):
    strict = SurfaceDeduplicator(perturbed_slab, ["C"], tolerance=0.001)
    approximate = SurfaceDeduplicator(
        perturbed_slab, ["C"], tolerance=0.001, slab_tolerance=0.1
    )
    assert len(strict.operations) == 1
    assert len(approximate.operations) > 1
    assert max(approximate.operation_residuals) <= 0.1
    assert min(approximate.operation_residuals[1:]) > 0.002
    representative = np.array([[0.42, 0.71, 14.0]])
    rotation, translation = approximate.operations[1]
    candidate = (representative - translation) @ rotation
    assert not strict.is_duplicate(representative)
    assert not strict.is_duplicate(candidate)
    assert strict.last_match is None
    assert not approximate.is_duplicate(representative)
    assert approximate.is_duplicate(candidate)
    match = approximate.last_match
    assert match["index"] == 0
    assert match["max_displacement"] <= approximate.tolerance
    assert 0.002 < match["slab_displacement"] <= approximate.slab_tolerance
    assert len(approximate.coords) == 1


def test_fingerprint_margin_keeps_a_valid_approximate_surface_match(perturbed_slab):
    approximate = SurfaceDeduplicator(
        perturbed_slab, ["C"], tolerance=0.001, slab_tolerance=0.1
    )
    representative = np.array([[0.42, 0.71, 14.0]])
    rotation, translation = approximate.operations[1]
    candidate = (representative - translation) @ rotation
    difference = float(np.max(np.abs(
        approximate._fingerprint(representative) - approximate._fingerprint(candidate)
    )))
    # The relaxed slab breaks exact distance invariance by about 0.026 Å.
    # The former tolerance-only prefilter would discard this exact pose match.
    assert difference > approximate.tolerance
    assert difference <= approximate.tolerance + approximate.slab_tolerance
    assert not approximate.is_duplicate(representative)
    assert approximate.is_duplicate(candidate)


def test_surface_mapping_is_verified_even_when_symmetry_provider_proposes_it(
    perturbed_slab, monkeypatch
):
    permissive = SurfaceDeduplicator(
        perturbed_slab, ["C"], tolerance=0.001, slab_tolerance=0.1
    )
    rotation, translation = permissive.operations[1]
    operation = SimpleNamespace(rotation_matrix=rotation, translation_vector=translation)
    provider = SimpleNamespace(get_symmetry_operations=lambda **kwargs: [operation])
    monkeypatch.setattr("adsorption_support.geometry.SpacegroupAnalyzer", lambda *args, **kwargs: provider)
    checked = SurfaceDeduplicator(
        perturbed_slab, ["C"], tolerance=0.001, slab_tolerance=0.02
    )
    assert len(checked.operations) == 1
    representative = np.array([[0.42, 0.71, 14.0]])
    assert not checked.is_duplicate(representative)
    assert not checked.is_duplicate((representative - translation) @ rotation)


def test_representatives_do_not_chain_transitively(perturbed_slab):
    # This tolerance still sees only identity symmetry for the perturbed slab.
    grouping = SurfaceDeduplicator(
        perturbed_slab, ["C"], tolerance=0.1, slab_tolerance=0.05
    )
    assert len(grouping.operations) == 1
    a, b, c = [np.array([[0.4, 0.7, height]]) for height in (14.0, 14.08, 14.16)]
    assert not grouping.is_duplicate(a)
    assert grouping.is_duplicate(b)
    assert grouping.last_match["index"] == 0
    assert grouping.last_match["max_displacement"] == pytest.approx(0.08)
    # B is not inserted as a representative. C is close to B, but not A.
    assert not grouping.is_duplicate(c)
    assert grouping.last_match is None
    assert len(grouping.coords) == 2
    control = SurfaceDeduplicator(
        perturbed_slab, ["C"], tolerance=0.1, slab_tolerance=0.05
    )
    assert not control.is_duplicate(b)
    assert control.is_duplicate(c)


@pytest.mark.parametrize("restriction", ["element", "selective_dynamics", "directional_constraint"])
def test_approximate_operations_preserve_species_constraints_and_top_face(
    perturbed_slab, restriction
):
    unrestricted = SurfaceDeduplicator(
        perturbed_slab, ["C"], tolerance=0.1, slab_tolerance=0.1
    )
    slab = perturbed_slab.copy()
    if restriction == "element":
        slab.replace(0, "Ni", properties=slab[0].properties)
    elif restriction == "selective_dynamics":
        slab.add_site_property("selective_dynamics", [[False] * 3] * 3 + [[True] * 3] * 9)
    else:
        slab.add_site_property("selective_dynamics", [[False] * 3] * 4 + [[True, False, False]] * 8)
    grouping = SurfaceDeduplicator(slab, ["C"], tolerance=0.1, slab_tolerance=0.1)
    assert 1 <= len(grouping.operations) < len(unrestricted.operations)
    normal, _ = surface_frame(slab)
    lattice = Lattice(slab.lattice.matrix, pbc=(True, True, False))
    flags = slab.site_properties["selective_dynamics"]
    labels = [(site.specie.symbol, tuple(flags[index])) for index, site in enumerate(slab)]
    for rotation, translation in grouping.operations:
        np.testing.assert_allclose(rotation @ normal, normal, atol=1e-5)
        transformed = slab.cart_coords @ rotation.T + translation
        distances = lattice.get_all_distances(
            np.ascontiguousarray(lattice.get_fractional_coords(transformed)),
            np.ascontiguousarray(slab.frac_coords),
        )
        for label in set(labels):
            indices = [index for index, item in enumerate(labels) if item == label]
            costs = distances[np.ix_(indices, indices)]
            row, column = linear_sum_assignment((costs > 0.1 + 1e-8).astype(int))
            assert np.all(costs[row, column] <= 0.1 + 1e-8)
        if restriction == "directional_constraint":
            axis = slab.lattice.matrix[0] / np.linalg.norm(slab.lattice.matrix[0])
            projector = np.outer(axis, axis)
            np.testing.assert_allclose(rotation @ projector @ rotation.T, projector, atol=1e-5)


def test_approximate_matching_does_not_exchange_unlike_atoms_or_opposite_faces(perturbed_slab):
    grouping = SurfaceDeduplicator(
        perturbed_slab, ["C", "O"], tolerance=0.1, slab_tolerance=0.1
    )
    coords = np.array([[0.4, 0.7, 14.0], [0.4, 0.7, 15.2]])
    assert not grouping.is_duplicate(coords)
    assert not grouping.is_duplicate(coords[::-1])
    assert not grouping.is_duplicate(coords - [0, 0, 10])


def test_pipeline_similarity_records_direct_representatives_and_conserves_counts(
    program, perturbed_slab, tmp_path
):
    poscar = tmp_path / "POSCAR"
    Poscar(perturbed_slab).write_file(poscar)
    options = {
        "pipeline": "periodic_contact_v3",
        "conformers": 1, "anchors": "2", "azimuths": [0, 90], "tilts": [90],
        "rolls": [0], "distance_scales": [1.3], "dedup_tol": 0.001, "max_candidates": 1000,
    }
    shared = dict(offline=True, make_plot=False, site_types=["ontop"], log=lambda message: None)
    strict = program.generate(poscar, "CO2", tmp_path / "strict", options=options, **shared)
    explicit_strict = program.generate(
        poscar, "CO2", tmp_path / "explicit_strict", options={**options, "similarity_tol": 0}, **shared
    )
    approximate = program.generate(
        poscar, "CO2", tmp_path / "similar", options={**options, "similarity_tol": 0.1}, **shared
    )
    assert strict["stats"] == explicit_strict["stats"]
    assert strict["stats"]["similarity"] == 0
    assert approximate["stats"]["similarity"] > 0
    assert approximate["stats"]["accepted"] == strict["stats"]["accepted"]
    for result in (strict, approximate):
        stats = result["stats"]
        excluded = ("duplicate", "collision", "periodic_collision", "below_surface", "outside_cell", "invalid", "extreme_interface_overlap", "nuclear_coincidence")
        assert stats["attempted"] == stats["accepted"] + sum(stats.get(key, 0) for key in excluded)
    metadata = json.loads(Path(approximate["metadata"]).read_text(encoding="utf-8"))
    assert metadata["schema_version"] == "adsorption-enumerator-3.2"
    assert metadata["deduplication"]["approximate_operation_count"] > metadata["symmetry_operation_count"]
    assert metadata["deduplication"]["approximate_max_substrate_displacement"] <= .06
    assert "group membership only" in metadata["deduplication"]["approximate"]
    with Path(approximate["csv"]).open(encoding="utf-8-sig", newline="") as handle:
        accepted = list(csv.DictReader(handle))
    with Path(approximate["rejections_csv"]).open(encoding="utf-8-sig", newline="") as handle:
        rejected = list(csv.DictReader(handle))
    representatives = {row["file"] for row in accepted}
    similar_rows = [row for row in accepted if row.get("approximate_representative")]
    assert len(similar_rows) == approximate["stats"]["similarity"]
    assert len(accepted) + len(rejected) == approximate["stats"]["attempted"]
    for row in similar_rows:
        assert row["approximate_representative"] in representatives
        assert (Path(approximate["output"]) / row["approximate_representative"]).is_file()
        assert 0 <= float(row["approximate_max_displacement"]) <= 0.1
        assert 0 <= float(row["approximate_substrate_displacement"]) <= .06
