"""Measured CPU thread selection, independent of scientific sampling choices."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import tempfile
import time

import numpy as np


POLICY_VERSION = "login-adaptive-cpu-1"


def probe_counts(cap):
    return sorted({value for value in (1, 2, 4, 8, cap) if 1 <= value <= cap})


def efficient_threads(measurements, tolerance=.10):
    valid = [row for row in measurements if row["median_seconds"] > 0 and math.isfinite(row["median_seconds"])]
    if not valid:
        return 1
    fastest = min(row["median_seconds"] for row in valid)
    return min(row["threads"] for row in valid if row["median_seconds"] <= fastest * (1 + tolerance))


def cache_key(model, request):
    cell = np.asarray(request["cell"], dtype=float)
    signature = {"policy": POLICY_VERSION, "checkpoint": model["checkpoint_sha256"],
        "head": model.get("head_or_task"), "dtype": model.get("dtype"),
        "package": [model.get("package"), model.get("package_version")],
        "dispersion": model.get("dispersion"),
        "composition": sorted(Counter(request["symbols"]).items()),
        "cell_metric": np.round(cell @ cell.T, 1).tolist(), "pbc": request["pbc"]}
    return hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()


def tune(calculator, request, budget):
    """Warm each setting; compare identical coordinates with unchanged physics."""
    cap = budget.available_cpu_budget()
    directory = budget.directory / "thread-tuning"
    path = directory / (cache_key(calculator.model_info, request) + ".json")
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if (time.time() - path.stat().st_mtime < 7 * 86400 and cached["policy"] == POLICY_VERSION
                and isinstance(cached["selected_threads"], int) and 1 <= cached["selected_threads"] <= budget.cpu_max
                and cached["tested_cap"] >= cap):
            selected = min(cap, cached["selected_threads"])
            calculator.set_threads(selected)
            calculator.tuning = {**cached, "cache_hit": True, "admitted_threads": selected}
            budget.selected_threads = selected
            budget.log(f"资源调度：复用模型测速，当前使用 {selected} 核，上限 {budget.cpu_max} 核。")
            return calculator._request(request)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if budget.expected_evaluations < 32 or cap == 1:
        calculator.set_threads(1)
        calculator.tuning = {"policy": POLICY_VERSION, "selected_threads": 1,
                             "reason": "small_work_budget_or_node_busy", "tested_cap": cap, "cache_hit": False}
        budget.selected_threads = 1
        return calculator._request(request)
    budget.log(f"资源调度：自动测速，比较 1–{cap} 核；相同构型重复推理，不增加优化起点。")
    measurements, outputs = [], {}
    probe_request = {**request, "recompute": True}
    reference = None
    calls_before = calculator.calls
    evaluation_budget = getattr(calculator, "single_point_evaluation_budget", None)
    reserve = getattr(calculator, "single_point_evaluation_reserve", 0)
    requested, last_result = 0, None

    def probe():
        nonlocal requested, last_result
        # The caller has already charged the first request for this geometry.
        if requested and evaluation_budget is not None and not evaluation_budget.claim("cpu_tuning", reserve=reserve):
            return None
        requested += 1
        last_result = calculator._request(probe_request)
        return last_result

    for threads in probe_counts(cap):
        if threads > budget.available_cpu_budget():
            break
        calculator.set_threads(threads)
        if probe() is None:
            break
        durations = []
        for _ in range(3):
            started = time.monotonic()
            result = probe()
            if result is None:
                break
            durations.append(time.monotonic() - started)
        if not durations:
            break
        result = last_result
        if reference is None:
            reference = result
        elif (not np.isclose(result["energy"], reference["energy"], rtol=1e-10, atol=1e-6)
              or not np.allclose(result["forces"], reference["forces"], rtol=1e-6, atol=1e-6)):
            calculator.set_threads(1)
            calculator.tuning = {"policy": POLICY_VERSION, "selected_threads": 1,
                                 "reason": "thread_results_disagree", "cache_hit": False}
            budget.selected_threads = 1
            return reference
        row = {"threads": threads, "median_seconds": statistics.median(durations), "samples_seconds": durations}
        measurements.append(row)
        outputs[threads] = result
        budget.log(f"资源调度：{threads} 核测速 {row['median_seconds']:.3f} 秒／次。")
    if not measurements:
        calculator.set_threads(1)
        calculator.tuning = {"policy": POLICY_VERSION, "selected_threads": 1, "reason": "node_became_busy"}
        budget.selected_threads = 1
        return last_result if last_result is not None else calculator._request(request)
    optimal = efficient_threads(measurements)
    selected = min(optimal, budget.available_cpu_budget())
    calculator.set_threads(selected)
    calculator.tuning = {"policy": POLICY_VERSION, "selected_threads": optimal, "admitted_threads": selected,
        "tested_cap": max(row["threads"] for row in measurements), "requested_cap": cap,
        "within_fastest_fraction": .10, "measurements": measurements,
        "probe_force_calls": calculator.calls - calls_before, "cache_hit": False}
    budget.selected_threads = selected
    temporary = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(calculator.tuning, handle)
        temporary.replace(path)
    except OSError as error:
        calculator.tuning["cache_write_error"] = str(error)
        budget.log("资源调度：测速缓存未能保存，本次仍按实测核数继续。")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    budget.log(f"资源调度：自动选择 {selected} 核；速度在最快档的 10% 范围内，保留其余 CPU。")
    return outputs[selected] if selected in outputs else reference
