"""Preparation must stay lazy before an adaptive raw-pose budget begins."""

import json
from pathlib import Path
from types import SimpleNamespace
from itertools import islice
import threading

import numpy as np
from pymatgen.core import Molecule
import pytest

from adsorption_support import binding, pipeline
from adsorption_support.adaptive_sampling import AdaptiveSampler
from adsorption_support.geometry import SamplingOptions


@pytest.fixture
def stream_factory(monkeypatch):
    generated = [0]
    original = binding._site_poses

    def counted(*args, **kwargs):
        for pose in original(*args, **kwargs):
            generated[0] += 1
            yield pose

    monkeypatch.setattr(binding, "_site_poses", counted)
    molecule = Molecule(["O"], [[0., 0., 0.]])
    atom = {"index": 0, "image": [0, 0, 0], "coordinate": np.zeros(3),
            "element": "Cu", "target_distance": 2.}
    site = {"site_type": "ontop", "site_index": 1, "coordinate": np.zeros(3),
            "surface_atoms": [atom], "normals": [np.array([0., 0., 1.])],
            "environment": "terrace"}
    mode = {"kind": "single", "anchors": (0,), "priority": 1, "denticity": 1}

    def build(strategy, *, region=(1,)):
        values = dict(surface_region_indices=region, budget_per_stratum=1,
                      max_candidates=2, distance_scales=tuple(1. + i / 100 for i in range(12)),
                      azimuths=(0.,), tilts=(0.,), rolls=(0.,), max_denticity=1)
        if strategy is not None:
            values["search_strategy"] = strategy
        return binding.pose_streams(molecule, [site], [mode], SimpleNamespace(**values),
                                    max_streams=None)

    return build, generated


def test_adaptive_region_streams_do_not_generate_poses_before_scheduling(stream_factory):
    build, generated = stream_factory
    streams = build("adaptive")
    assert len(streams) == 12
    assert generated[0] == 0
    sampler = AdaptiveSampler(streams, total_budget=2, per_stratum_cap=1)
    for expected in (1, 2):
        index = sampler.next_stream()
        assert index is not None
        next(streams[index]["generator"])
        assert generated[0] == expected
        sampler.feedback(index, accepted=True)
    assert sampler.next_stream() is None
    assert sampler.summary()["sampled"] == 2
    assert sampler.summary()["unvisited_streams"] == 10
    assert generated[0] == 2


@pytest.mark.parametrize("strategy", [None, "stratified"], ids=["default", "explicit"])
def test_stratified_region_streams_start_only_after_budget_allocation(stream_factory, strategy):
    build, generated = stream_factory
    streams = build(strategy)
    assert len(streams) == 12 and generated[0] == 0
    options = SamplingOptions(max_candidates=2, budget_per_stratum=1)
    _, allocations = pipeline._plan(streams, options)
    assert generated[0] == 0
    for stream, allocation in zip(streams, allocations, strict=True):
        if allocation:
            assert next(stream["generator"])["site"]["site_index"] == 1
        stream["close"]()
    assert generated[0] == 2


def test_adaptive_unmatched_region_streams_exhaust_without_spending_raw_budget(stream_factory):
    build, generated = stream_factory
    streams = build("adaptive", region=(2,))
    assert len(streams) == 12 and generated[0] == 0
    sampler = AdaptiveSampler(streams, total_budget=2, per_stratum_cap=1)
    exhausted = 0
    while (index := sampler.next_stream()) is not None:
        with pytest.raises(StopIteration):
            next(streams[index]["generator"])
        sampler.exhausted(index)
        exhausted += 1
        assert sampler.summary()["sampled"] == 0
    assert exhausted == 12
    summary = sampler.summary()
    assert summary["stop_reason"] == "finite_streams"
    assert summary["exhausted_streams"] == summary["unvisited_streams"] == 12
    assert summary["pending_stream"] is None
    assert all(row["sampled"] == row["allocation"] == 0 for row in sampler.per_stream())


@pytest.mark.parametrize("channel_count,cap,total", [(24, 24, 2), (24, 3, 20), (4, 24, 20)])
def test_progressive_preparation_respects_channel_stratum_and_global_limits(channel_count, cap, total):
    molecule = Molecule(["O", "H"], [[0., 0., 0.], [0., 0., 1.]])
    options = SimpleNamespace(budget_per_stratum=cap, max_candidates=total)
    samples = list(binding._progressive_samples(molecule, options, channel_count))
    assert len(samples) == min(channel_count, cap, total)


def test_cancelled_adaptive_preparation_keeps_zero_counts_and_policy_version(tmp_path):
    result = pipeline._cancelled_preparation(tmp_path, {}, SamplingOptions(search_strategy="adaptive"))
    metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    assert result["files"] == metadata["output_files"] == []
    assert metadata["scientific_defaults_version"] == "unified-science-4.0"
    assert metadata["sampling"]["search_strategy"] == "adaptive"
    assert metadata["stopped_during"] == "preparation"
    assert metadata["stop_reason"] == "cancelled"
    assert metadata["stats"]["status"] == "cancelled"
    assert metadata["stats"]["sampled"] == metadata["stats"]["attempted"] == 0


@pytest.mark.parametrize("site_count", [25, 100, 400])
def test_twenty_draws_materialize_only_twenty_site_generators(site_count, monkeypatch):
    calls = []

    def construct(conformer, site, mode, options, rng, *args):
        calls.append(site["site_index"])
        return (pose for pose in [{"site": site, "value": rng.random()}])

    monkeypatch.setattr(binding, "_site_poses", construct)
    sites = [{"site_type": "ontop", "site_index": i + 1, "coordinate": np.array([i * 3., 0., 0.]),
              "surface_atoms": [{"index": i, "image": [0, 0, 0], "element": "Cu", "coordinate": np.array([i * 3., 0., 0.])}],
              "normals": [[0., 0., 1.]], "environment": "terrace"} for i in range(site_count)]
    streams = binding.pose_streams(Molecule(["O"], [[0, 0, 0]]), sites,
        [{"kind": "single", "anchors": (0,)}], SamplingOptions(search_strategy="adaptive", distance_scales=(1.,)))
    assert len(streams) == 1 and not calls
    assert len(list(islice(streams[0]["generator"], 20))) == len(calls) == 20
    assert streams[0]["preparation"]["constructed"] == streams[0]["preparation"]["peak_active"] == 20
    streams[0]["close"]()
    assert streams[0]["preparation"]["active"] == 0


def test_lazy_round_robin_preserves_eager_rng_order_and_releases_on_cancel(monkeypatch):
    molecule = Molecule(["O"], [[0, 0, 0]])
    sites = [{"site_index": i} for i in range(4)]
    mode = {"kind": "free", "anchors": ()}

    def poses(conformer, site, mode, options, rng, *args):
        for i in range(3):
            yield (site["site_index"], i, options.orientation_phase, rng.random())

    monkeypatch.setattr(binding, "_site_poses", poses)
    eager_rng, lazy_rng = np.random.default_rng(71), np.random.default_rng(71)
    eager = list(binding._round_robin([poses(molecule, s, mode,
        SimpleNamespace(orientation_phase=i), eager_rng) for i, s in enumerate(sites)]))
    diagnostics = {"constructed": 0, "active": 0, "peak_active": 0}
    lazy = binding._lazy_site_poses(molecule, sites, mode, SimpleNamespace(), lazy_rng,
                                  [], None, None, set(), False, {}, diagnostics)
    assert list(lazy) == eager
    assert lazy_rng.bit_generator.state == eager_rng.bit_generator.state
    cancel = threading.Event()
    lazy = binding._lazy_site_poses(molecule, sites, mode, SimpleNamespace(_cancel_event=cancel), lazy_rng,
                                  [], None, None, set(), False, {}, diagnostics)
    next(lazy)
    cancel.set()
    with pytest.raises(InterruptedError):
        next(lazy)
    assert diagnostics["active"] == 0
