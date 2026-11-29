"""Admission waits and bounded storage preserve work and scientific selection."""

import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
from pymatgen.core import Lattice, Structure
import pytest

from adsorption_support.descriptors import FeatureStore, interface_features, select_diverse
from adsorption_support.runtime_budget import RuntimeBudget, current_budget, resource_limited
from adsorption_support.tests.test_backend_refinement import candidate


def test_disk_soap_matches_in_memory_selection_with_small_cache(tmp_path):
    pytest.importorskip("dscribe")
    slab = Structure(Lattice([[5.2, 0, 0], [0, 5.2, 0], [0, 0, 16]]), ["Cu"] * 3,
                     [[0, 0, 3], [0, 0, 5], [0, 0, 7]], coords_are_cartesian=True)
    rows = [candidate(i, [[0, 0, 9], [x, 0, 10.2]]) for i, x in enumerate([0, .2, .5, 1.], 1)]
    expected, _ = interface_features(slab, ["C", "O"], rows)
    with FeatureStore(tmp_path, cache_bytes=expected[0]["vectors"].nbytes) as store:
        actual, _ = interface_features(slab, ["C", "O"], rows, feature_store=store)
        assert len(actual) == len(expected)
        for i, feature in enumerate(expected):
            np.testing.assert_array_equal(actual[i]["vectors"], feature["vectors"])
            assert actual[i]["labels"] == feature["labels"]
            assert store.cache_bytes <= store.cache_limit
        assert select_diverse(rows, actual, 3) == select_diverse(rows, expected, 3)
        with pytest.raises(IndexError):
            store[-len(store) - 1]
    assert store.handle.closed and not list(tmp_path.iterdir())


def test_memory_pressure_waits_then_resumes_same_work(monkeypatch, tmp_path):
    log = []
    budget = RuntimeBudget(20, directory=tmp_path, log=log.append)
    samples = iter([{"rss_bytes": 20 * 10**9, "available_bytes": 40 * 10**9},
                    {"rss_bytes": 10**9, "available_bytes": 40 * 10**9, "cpu_percent_one_core": 0}])
    monkeypatch.setattr(budget, "snapshot", lambda: next(samples))
    waited = []
    monkeypatch.setattr(budget.cancel, "wait", lambda delay: waited.append(delay) or False)
    budget.wait_for_room()
    assert waited == [1] and budget.wait_count == 1
    assert "暂不启动下一项" in log[0]
    assert not budget.cancel.is_set()


def test_wait_can_be_cancelled_explicitly(monkeypatch, tmp_path):
    event = threading.Event()
    budget = RuntimeBudget(20, directory=tmp_path, cancel_event=event)
    monkeypatch.setattr(budget, "snapshot", lambda: {"rss_bytes": 20 * 10**9, "available_bytes": None})
    monkeypatch.setattr(event, "wait", lambda delay: event.set() or True)
    with pytest.raises(InterruptedError, match="取消排队"):
        budget.wait_for_room()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX flock admission")
def test_independent_processes_queue_and_lock_releases_on_error(tmp_path):
    code = """
import json, sys
from adsorption_support.runtime_budget import RuntimeBudget
with RuntimeBudget(20, directory=sys.argv[1]).admission():
    print(json.dumps({'admitted': True}), flush=True)
    input()
    raise RuntimeError('intentional task failure')
"""
    directory = tmp_path / "queue"
    with subprocess.Popen([sys.executable, "-c", code, str(directory)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as holder:
        try:
            assert json.loads(holder.stdout.readline())["admitted"]
            queued = RuntimeBudget(20, directory=directory)
            waits = []
            def release(delay):
                waits.append(delay)
                holder.communicate("\n", timeout=10)
                return False
            queued.cancel.wait = release
            with queued.admission():
                assert current_budget() is queued
            assert waits and holder.returncode != 0
            assert current_budget() is None
        finally:
            if holder.poll() is None:
                holder.kill()
                holder.communicate()


@pytest.mark.skipif(not Path("/proc/self/stat").is_file(), reason="Linux runtime profile")
def test_nested_pipeline_uses_one_admission_and_restores_affinity(monkeypatch, tmp_path):
    monkeypatch.setenv("ADSORPTION_MEMORY_BUDGET_GB", "20")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    before = os.sched_getaffinity(0)
    @resource_limited
    def nested():
        assert len(os.sched_getaffinity(0)) <= min(10, len(before), max(1, (os.cpu_count() or len(before)) // 2))
        return current_budget()
    @resource_limited
    def outer():
        return current_budget(), nested()
    first, second = outer()
    assert first is second
    assert current_budget() is None
    assert os.sched_getaffinity(0) == before
