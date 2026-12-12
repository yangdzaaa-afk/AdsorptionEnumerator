"""Scheduled work and physical-direction evidence must remain distinct."""
from copy import deepcopy
from collections import deque
import json

from pymatgen.core import Molecule
import pytest

from adsorption_support import binding, pipeline
from adsorption_support.coverage_assessment import DirectionVisits, direction_key
from adsorption_support.geometry import SamplingOptions
from adsorption_support.runtime_budget import count_fit_work


def sites(count=1, directions=1):
    return [{"site_id": f"s{i}", "site_type": "ontop", "site_index": i,
        "environment": f"env{i}", "coordinate": [i*3., 0, 0],
        "normals": [[j*.001, 0, 1] for j in range(directions)],
        "surface_atoms": [{"index": i, "image": [0, 0, 0], "element": "Cu", "coordinate": [i*3., 0, 0]}]}
        for i in range(count)]


def test_depth_interleaves_another_orientation_before_all_equivalent_positions():
    pool = sites(6)
    for site in pool:
        site.update(environment="terrace", exact_equivalence_id=0)
    audit = DirectionVisits(pool)
    options = SamplingOptions(site_sampling_policy="depth_v1", distance_scales=(1.,), chemistry_policy="geometry")
    options._direction_visits = audit
    molecule = Molecule(["O", "N"], [[0, 0, 0], [0, 0, 1.2]])
    stream, = binding.pose_streams(molecule, pool, [{"kind": "single", "anchors": (0,)}], options)
    poses = []
    for _ in range(3):
        pose = next(stream["generator"])
        poses.append(pose)
        audit.observe(pose)
    assert len({direction_key(p["site"]) for p in poses}) == 2
    assert any(p["tilt"] != poses[0]["tilt"] for p in poses[1:])
    assert len({direction_key(p["site"]) for p in stream["generator"]}) == 6
    stream["close"]()


def test_observing_patterns_only_changes_rotation_in_depth_experiment():
    site, = sites()
    mode = {"kind": "pair", "anchors": (0, 1), "contact_pattern": "cross_center"}
    other = dict(mode, contact_pattern="chelate_same_center")
    for detailed, expected in ((False, 2), (True, 1)):
        audit = DirectionVisits([site], distinguish_patterns=detailed)
        audit.record("sampled", site, mode=mode)
        assert audit.direction_priority(site, mode) == 2
        assert audit.direction_priority(site, other) == expected


def test_depth_tracks_cross_boundary_partners_patterns_faces_and_scales():
    from adsorption_support.coverage_assessment import contact_topology
    site, = sites()
    audit = DirectionVisits([site])
    a = {"molecule_index": 0, "surface_index": 5, "image": [0, 0, 0]}
    b = {"molecule_index": 1, "surface_index": 5, "image": [1, 0, 0]}
    assert contact_topology([a, b]) == contact_topology([dict(b, image=[0, 0, 0]), dict(a, image=[-1, 0, 0])])
    pose = {"site": site, "mode": {"kind": "pair", "contact_pattern": "cross_center", "anchors": (0, 1)},
            "distance_scale": 1., "contacts": [a, b]}
    audit.observe(pose)
    audit.observe(dict(pose, contacts=[a, dict(b, image=[0, 0, 0])],
                       mode=dict(pose["mode"], contact_pattern="chelate_same_center")))
    audit.observe(dict(pose, distance_scale=1.15))
    audit.observe(pose, conformer_id=1)
    for face in (-1, 1):
        audit.observe(dict(pose, mode={"kind": "ring", "anchors": (0, 1), "ring_face": face}))
    result = audit.summary()["local_depth"]
    assert result["sampled_direction_mode_conformer_scale_count"] == 6
    assert result["target_partner_topology_count"] == 2
    assert result["preserved_partner_topology_count_before_deduplication"] == 0
    modes = audit.summary()["sampled_binding_modes"]
    assert {m["ring_face"] for m in modes if m["kind"] == "ring"} == {-1, 1}
    assert {m["contact_pattern"] for m in modes if m["kind"] == "pair"} == {
        "cross_center", "chelate_same_center"}


def test_budget_moves_only_spare_depth_and_counts_each_site_once():
    streams = [{"environment": env, "physical_directions": [(f"{env}{i}", j)
                for i in range(n) for j in range(3)]} for env, n in (("rare", 1), ("large", 8)) for _ in range(2)]
    assert pipeline._plan(streams, SamplingOptions(max_candidates=10, budget_per_stratum=4)) == (10, [1, 1, 4, 4])
    assert pipeline._plan(streams, SamplingOptions(max_candidates=12, budget_per_stratum=4)) == (12, [2, 2, 4, 4])


def test_streams_share_real_visits_across_modes_scales_and_conformers():
    pool = sites(6)
    for i, site in enumerate(pool):
        site.update(environment="terrace", exact_equivalence_id=i//2, approximate_equivalence_id=0)
    audit = DirectionVisits(pool)
    options = SamplingOptions(distance_scales=(.9, 1., 1.1), chemistry_policy="geometry")
    options._direction_visits = audit
    streams = []
    for ci in range(2):
        molecule = Molecule(["O", "N"], [[0, 0, 0], [0, 0, 1.2]], properties={"conformer_id": ci})
        streams.extend(binding.pose_streams(molecule, pool, [{"kind": "single", "anchors": (ci,)}], options))
    audit.plan(streams)
    assert not audit.events
    seen = []
    for stream in streams:
        pose = next(stream["generator"])
        seen.append(pose["site"]["site_index"])
        audit.record("sampled", pose["site"], mode=pose["mode"], scale=pose["distance_scale"])
    assert len({i//2 for i in seen[:3]}) == 3
    assert sorted(seen) == list(range(6))
    for index, stream in zip(seen, streams, strict=True):
        # Deferred sites remain available once breadth has been exhausted.
        assert sorted([index]+[next(stream["generator"])["site"]["site_index"] for _ in range(5)]) == list(range(6))
        stream["close"]()
    assert audit.summary()["sampled_site_count"] == 6


def test_thousand_region_strata_never_fit_or_archive_before_32_allocated_draws(monkeypatch):
    work = {"fit_evaluations": 0, "fit_evaluation_budget": 32}
    archive = []
    def expensive(conformer, site, mode, options, *args):
        count_fit_work(work, "test_residual_evaluations")
        archive.append(site["site_id"])
        yield {"site": site, "contacts": [{"surface_index": 0}]}
    monkeypatch.setattr(binding, "_site_poses", expensive)
    options = SamplingOptions(max_candidates=32, budget_per_stratum=1,
        distance_scales=tuple(1+i*.001 for i in range(1000)), surface_region_indices=(1,))
    streams = binding.pose_streams(Molecule(["O"], [[0, 0, 0]]), sites(),
                                  [{"kind": "single", "anchors": (0,)}], options)
    assert len(streams) == 1000 and archive == [] and work["fit_evaluations"] == 0
    _, allocations = pipeline._plan(streams, options)
    assert archive == []
    for stream, allocation in zip(streams, allocations, strict=True):
        if allocation:
            next(stream["generator"])
        stream["close"]()
    assert len(archive) == work["fit_evaluations"] == 32


def test_empty_region_stream_reassigns_budget_without_counting_a_raw_pose(monkeypatch):
    def maybe(conformer, site, *args):
        if site["site_id"] == "s1":
            yield {"site": site, "contacts": [{"surface_index": 0}]}
    monkeypatch.setattr(binding, "_site_poses", maybe)
    options = SamplingOptions(max_candidates=1, budget_per_stratum=1, surface_region_indices=(1,), distance_scales=(1.,))
    streams = binding.pose_streams(Molecule(["O"], [[0, 0, 0]]), sites(2),
                                  [{"kind": "single", "anchors": (0,)}], options)
    coverage = [{"allocation": 1, "sampled": 0, "generator_exhausted": False},
                {"allocation": 0, "sampled": 0, "generator_exhausted": False}]
    queue = deque([0])
    while queue:
        i = queue.popleft()
        pose = next(streams[i]["generator"], None)
        if pose is None:
            coverage[i]["generator_exhausted"] = True
            queue.extend(pipeline._redistribute_budget(streams, coverage, 1))
        else:
            coverage[i]["sampled"] += 1
    assert coverage[0]["sampled"] == coverage[0]["allocation"] == 0
    assert coverage[1]["sampled"] == coverage[1]["allocation"] == 1
    for stream in streams:
        stream["close"]()


def test_same_region_in_three_distance_streams_visits_three_distinct_directions():
    pool = sites(directions=10)
    options = SamplingOptions(direction_budget_policy="regions_v1", distance_scales=(.9, 1., 1.1))
    audit = options._direction_visits = DirectionVisits(pool)
    streams = binding.pose_streams(Molecule(["O"], [[0, 0, 0]]), pool,
                                  [{"kind": "single", "anchors": (0,)}], options)
    audit.plan(streams)
    for stream in streams:
        pose = next(stream["generator"])
        audit.record("sampled", pose["site"], mode=pose["mode"], scale=pose["distance_scale"])
        stream["close"]()
    assert audit.summary()["sampled_direction_count"] == 3
    assert audit.summary()["sampled_site_count"] == 1


def test_one_sample_in_a_shared_region_is_one_of_ten_physical_directions():
    pool = sites(directions=10)
    audit = DirectionVisits(pool)
    options = SamplingOptions(direction_budget_policy="regions_v1", distance_scales=(1.,),
        azimuths=(0.,), tilts=(0.,), rolls=(0.,), chemistry_policy="geometry")
    options._direction_visits = audit
    streams = binding.pose_streams(Molecule(["O"], [[0, 0, 0]]), pool,
                                  [{"kind": "single", "anchors": (0,)}], options)
    audit.plan(streams)
    pose = next(streams[0]["generator"])
    audit.record("sampled", pose["site"], mode=pose["mode"], scale=pose["distance_scale"])
    for stream in streams:
        stream["close"]()
    result = audit.summary()
    assert result["planned_direction_count"] == 10 and result["sampled_direction_count"] == 1
    assert result["direction_visit_fraction"] == .1 and len(result["unvisited_directions"]) == 9
    assert result["site_visit_fraction"] == 1
    assert result["distance_scales"] == {"planned": [1.], "sampled": [1.]}
    assert result["binding_modes"]["sampled"] == [["single", (0,), "chemical"]]
    assert result["contact_patterns"]["sampled"] == [{"pattern": "single_center", "count": 1}]
    json.dumps(result, allow_nan=False)


def test_strict_reduction_and_interrupted_generation_are_not_actual_direction_visits():
    pool = sites(2)
    audit = DirectionVisits(pool)
    audit.plan([{"physical_directions": tuple(direction_key(s) for s in pool)}])
    audit.record("generation_started", pool[0])
    audit.record("strict_reduced", pool[0], proof={"representative_direction": ["s1", 0]})
    audit.record("generation_started", pool[1])
    result = audit.summary(run_status="fit_budget_exhausted")
    assert result["sampled_direction_count"] == 0 and result["strict_reduced_seed_count"] == 1
    assert [r["execution_status"] for r in result["directions"]] == ["fit_budget_exhausted", "fit_budget_exhausted"]
    assert result["directions"][0]["counts"]["strict_reduced"] == 1


@pytest.mark.parametrize("stop", ["cancelled", "fit_budget_exhausted", "completed"])
def test_partial_seed_proof_never_completes_an_unexhausted_direction(stop):
    audit = DirectionVisits(sites())
    audit.plan([{"physical_directions": (("s0", 0),)}])
    audit.record("generation_started", sites()[0])
    audit.record("strict_reduced", sites()[0], proof={"representative_direction": ["s1", 0]})
    row = audit.summary(run_status=stop)["directions"][0]
    assert row["execution_status"] == (stop if stop != "completed" else "partially_executed")
    assert row["counts"]["strict_reduced"] == 1 and not row["counts"]["generation_exhausted"]


def test_an_exhausted_sibling_does_not_hide_an_interrupted_generator():
    audit = DirectionVisits(sites())
    audit.plan([{"physical_directions": (("s0", 0),)}]*2)
    for _ in range(2):
        audit.record("generation_started", sites()[0])
    audit.record("generation_exhausted", sites()[0])
    audit.record("strict_reduced", sites()[0])
    assert audit.summary(run_status="fit_budget_exhausted")["directions"][0]["execution_status"] == "fit_budget_exhausted"


@pytest.mark.parametrize("stop", ["cancelled", "fit_budget_exhausted", "completed"])
def test_preserved_geometry_does_not_hide_later_incomplete_execution(stop):
    audit = DirectionVisits(sites())
    audit.plan([{"physical_directions": (("s0", 0),)}])
    audit.record("generation_started", sites()[0])
    audit.record("sampled", sites()[0])
    audit.record("strict_reduced", sites()[0])
    audit.screen(sites()[0], {"reason": None, "metrics": {"contact_status": "contact_preserved"}})
    row = audit.summary(run_status=stop, raw_budget_reached=True)["directions"][0]
    assert row["geometry_outcome"] == "target_preserved_found"
    assert row["execution_status"] == (stop if stop != "completed" else "raw_budget_exhausted")
    assert row["strict_reduced_count"] == 1


def test_all_contact_states_partition_valid_geometry_and_preserve_unknowns():
    from adsorption_support.contact_quality import LABELS
    audit = DirectionVisits(sites())
    audit.plan([{"physical_directions": (("s0", 0),)}])
    for status in [*LABELS, "unrecognized"]:
        audit.screen(sites()[0], {"reason": None, "metrics": {"contact_status": status}})
    audit.screen(sites()[0], {"reason": "collision", "metrics": {"contact_status": "contact_preserved"}})
    row = audit.summary()["directions"][0]["counts"]
    assert row["geometry_valid"] == sum(row[s] for s in LABELS) == 6
    assert row["geometry_only"] == row["geometry_valid"]-row["contact_preserved"] == 5
    assert row["unknown"] == 2 and row["screen_rejected"] == 1


@pytest.mark.parametrize("policy", ["individual", "regions_v1"])
def test_production_physical_coverage_agrees_with_raw_ids_in_candidate_ledger(tmp_path, policy):
    from pathlib import Path
    from tools.compare_search import load_program
    result = load_program().generate(Path(__file__).resolve().parents[1]/"examples/POSCAR_Cu111", "smiles:NO",
        tmp_path, offline=True, make_plot=False,
        options={"conformers": 1, "off_symmetry": 0, "max_candidates": 12, "free_orientations": 0,
            "max_denticity": 1, "binding_kinds": ["single"], "distance_scales": [.85, 1., 1.15],
            "direction_budget_policy": policy})
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    ledger = [json.loads(line) for line in Path(metadata["candidate_ledger"]).read_text(encoding="utf-8").splitlines()]
    raw = {row["sampled_id"]: row for row in ledger}
    coverage = metadata["coverage_assessment"]["physical_visits"]
    expected = {(row["reference_site_id"], row["reference_direction_index"]) for row in ledger}
    actual = {(row["site_id"], row["reference_direction_index"]) for row in coverage["directions"] if row["counts"]["sampled"]}
    assert actual == expected
    assert sum(row["counts"]["sampled"] for row in coverage["directions"]) == len(raw) == result["stats"]["sampled"]
    assert coverage["sampled_direction_count"] == len(expected)
    assert len(coverage["unvisited_directions"])+len(expected) == coverage["planned_direction_count"]
    assert metadata["generation_work"]["stream_preparation"]["constructed_site_generators"] == 0
    assert json.loads((Path(result["output"])/"coverage.json").read_text(encoding="utf-8")) == metadata["coverage_assessment"]
    from adsorption_support.contact_quality import LABELS, fields
    for status in LABELS:
        assert sum(row["counts"][status] for row in coverage["directions"]) == sum(
            row["geometry_valid"] and fields(row)["contact_status"] == status for row in ledger)


@pytest.mark.parametrize("applicable,empty,expected", [(False, False, "no_applicable_mode"),
    (True, True, "no_geometric_proposal"), (True, False, "target_preserved_found")])
def test_audit_checked_without_mode_differs_from_unvisited(applicable, empty, expected, monkeypatch):
    from adsorption_support.tests.test_site_quality_scope import slab_and_records
    from adsorption_support.site_backends import merge_sites
    from tools.audit_site_quality import audit_case
    slab, native, _ = slab_and_records()
    site = merge_sites(slab, [native])[0]
    site["site_id"] = "a"
    other = {**deepcopy(site), "site_id": "b"}
    metadata = {"sites": [site, other], "exposed_surface_indices": {"top": site["exposed_surface_indices"]}}
    options = SamplingOptions(max_candidates=2, budget_per_stratum=2, distance_scales=(1.,),
        chemistry_policy="geometry", binding_kinds=("single",) if applicable else ("cross_center",),
        free_orientations=0)
    if empty:
        monkeypatch.setattr(binding, "_single_poses", lambda *a: iter(()))
    result = audit_case({"case_id": "scope", "split": "development", "sampling": {"geometry_mode": "slab"}},
        metadata, Molecule(["O"], [[0, 0, 0]]), slab, site_limit=1, options=options)
    assert [row["geometry_outcome"] for row in result["sites"]] == [expected, "not_visited"]
    assert result["sites"][0]["checked"] and not result["sites"][1]["checked"]
    assert all(d["geometry_outcome"] == "not_visited" for d in result["sites"][1]["direction_audit"]["directions"])
    from adsorption_support.contact_quality import LABELS
    for row in result["sites"]:
        partition = row["direction_audit"]["directions"]
        assert sum(d["counts"]["geometry_valid"] for d in partition) == row["counts"].get("geometry_valid", 0)
        for status in LABELS:
            assert sum(d["counts"][status] for d in partition) == row["counts"].get(status, 0)
