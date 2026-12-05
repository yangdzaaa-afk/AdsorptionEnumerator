"""Cooperative task admission on a shared login node; never kill for memory."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import math
import os
from pathlib import Path
import socket
import threading
import time


_CURRENT = ContextVar("adsorption_runtime_budget", default=None)


class FitBudgetExceeded(RuntimeError):
    """A completed residual exhausted the separate geometry-fit allowance."""


class ModelEvaluationBudget:
    """One ledger for primary and review single-point attempts, including failures.

    Optimizer evaluations belong to the separate start/step budgets.
    """

    def __init__(self, limit, *, used=0):
        self.limit, self.used = limit, used
        self.channels = {}

    def claim(self, channel, *, reserve=0):
        if self.limit is not None and self.used >= max(0, self.limit - reserve):
            return False
        self.used += 1
        self.channels[channel] = self.channels.get(channel, 0) + 1
        return True

    def summary(self):
        return {"version": "model-single-point-budget-1", "limit": self.limit,
                "attempts": self.used, "channels": dict(self.channels),
                "scope": "primary_and_secondary_single_point_attempts;failures_charged;optimizer_separate"}


def count_fit_work(diagnostics, key):
    if diagnostics is None:
        return
    if key.endswith("residual_evaluations"):
        used = diagnostics.get("fit_evaluations", 0)
        limit = diagnostics.get("fit_evaluation_budget")
        if limit is not None and used >= limit:
            diagnostics.update(status="fit_budget_exhausted", exhausted_at=key)
            raise FitBudgetExceeded("内部接触拟合残差评价预算已用完；保留已生成结构。")
        diagnostics["fit_evaluations"] = used + 1
    diagnostics[key] = diagnostics.get(key, 0) + 1


def peak_rss_bytes():
    """Process lifetime high-water RSS; unknown on platforms without getrusage."""
    try:
        import resource
        import sys
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    except ImportError:
        return None


def process_tree_usage(pid=None, proc=Path("/proc")):
    """Read only this program's descendants, including children of workers."""
    pending, seen, rss, ticks = [pid or os.getpid()], set(), 0, 0
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        path = proc / str(current)
        try:
            raw = (path / "stat").read_text(encoding="utf-8", errors="replace")
            fields = raw[raw.rfind(")") + 2:].split()
            rss += int(fields[21]) * os.sysconf("SC_PAGE_SIZE")
            ticks += int(fields[11]) + int(fields[12])
            for children in path.glob("task/*/children"):
                try:
                    pending.extend(int(value) for value in children.read_text(encoding="utf-8").split())
                except OSError:
                    continue
        except (OSError, ValueError, IndexError):
            continue
    available = None
    try:
        values = dict(line.split(":", 1) for line in (proc / "meminfo").read_text(encoding="utf-8").splitlines())
        available = int(values["MemAvailable"].split()[0]) * 1024
    except (OSError, ValueError, KeyError):
        pass
    return {"rss_bytes": rss, "cpu_ticks": ticks, "available_bytes": available}


class RuntimeBudget:
    """One heavy task per user/host, with cancellable admission checkpoints."""

    def __init__(self, memory_gb, *, cpu_max=10, directory=None, cancel_event=None, log=None):
        if not math.isfinite(memory_gb) or memory_gb <= 0:
            raise ValueError("任务内存预算必须为正数（GB）。")
        self.limit = int(memory_gb * 10**9)
        if isinstance(cpu_max, bool) or int(cpu_max) != cpu_max or cpu_max < 1:
            raise ValueError("CPU 核数上限必须为正整数。")
        self.cpu_max = int(cpu_max)
        self.cpu_pool = None
        self.selected_threads = 1
        self.expected_evaluations = 0
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        self.directory = Path(directory) if directory else cache / "AdsorptionEnumerator" / "runtime" / socket.gethostname()
        self.cancel = cancel_event if cancel_event is not None else threading.Event()
        self.log = log or (lambda text: None)
        self.last_sample = None
        self.last_usage = None
        self.last_notice = float("-inf")
        self.peak_rss = 0
        self.wait_count = 0

    def snapshot(self):
        now = time.monotonic()
        previous = self.last_sample
        if previous is not None and now - previous[0] < .5:
            return self.last_usage
        usage = process_tree_usage()
        percent = 0.
        if previous is not None and now > previous[0]:
            percent = max(0, usage["cpu_ticks"] - previous[1]) / os.sysconf("SC_CLK_TCK") / (now - previous[0]) * 100
        self.last_sample = (now, usage["cpu_ticks"])
        self.peak_rss = max(self.peak_rss, usage["rss_bytes"])
        self.last_usage = {**usage, "cpu_percent_one_core": percent}
        return self.last_usage

    def _pause(self, text):
        self.wait_count += 1
        if time.monotonic() - self.last_notice >= 10:
            self.log("资源调度：" + text)
            self.last_notice = time.monotonic()
        if self.cancel.wait(1):
            raise InterruptedError("已取消排队；已有结果保留。")

    def wait_for_room(self, reserve=64 * 2**20):
        """Wait before the next unit; the active calculation is never killed."""
        while True:
            if self.cancel.is_set():
                raise InterruptedError("任务已取消；已有结果保留。")
            usage = self.snapshot()
            enough = usage["rss_bytes"] + reserve <= self.limit
            available = usage["available_bytes"]
            if enough and (available is None or available >= reserve + 256 * 2**20):
                if time.monotonic() - self.last_notice >= 10:
                    self.log(f"资源调度：内存 {usage['rss_bytes'] / 10**9:.2f}/{self.limit / 10**9:g} GB；"
                             f"CPU {usage['cpu_percent_one_core']:.0f}%（单核=100%）")
                    self.last_notice = time.monotonic()
                return
            self._pause(f"等待内存余量，当前程序及子进程 {usage['rss_bytes'] / 10**9:.2f} GB，"
                        f"预算 {self.limit / 10**9:g} GB；暂不启动下一项。")

    def summary(self):
        return {"memory_budget_GB": self.limit / 10**9, "heavy_task_concurrency": 1,
                "cpu_threads": self.selected_threads, "cpu_max": self.cpu_max,
                "cpu_policy": "login-adaptive-cpu-1", "memory_policy": "cooperative_admission_not_OS_hard_limit",
                "memory_action": "wait_before_next_unit; never_terminate_for_memory",
                "peak_observed_tree_rss_bytes": self.peak_rss, "wait_checks": self.wait_count}

    def available_cpu_budget(self):
        getloadavg = getattr(os, "getloadavg", None)
        if getloadavg is None:
            return 1
        try:
            load = float(getloadavg()[0])
        except (OSError, AttributeError, IndexError, TypeError, ValueError):
            return 1
        if not math.isfinite(load):
            return 1
        total = len(self.cpu_pool) if self.cpu_pool else len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        machine = os.cpu_count() or total
        own = self.snapshot()["cpu_percent_one_core"] / 100
        external = max(0., load - own)
        idle = max(1, int(machine - external - max(1, math.ceil(machine * .10))))
        return min(self.cpu_max, total, max(1, machine // 2), idle)

    @contextmanager
    def admission(self):
        import fcntl

        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "heavy-task.lock").open("a+", encoding="utf-8") as lock:
            while True:
                if self.cancel.is_set():
                    raise InterruptedError("已取消排队；已有结果保留。")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    self._pause("其他吸附任务正在计算，本任务排队等待；浏览结果不受影响。")
            token = _CURRENT.set(self)
            affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
            try:
                if affinity:
                    choices = sorted(affinity)
                    self.cpu_pool = choices[:min(self.cpu_max, len(choices), max(1, (os.cpu_count() or len(choices)) // 2))]
                    os.sched_setaffinity(0, self.cpu_pool)
                self.log(f"资源调度：内存预算 {self.limit / 10**9:g} GB；重计算并发 1；CPU 自动选择，上限 {self.cpu_max} 核。")
                self.wait_for_room()
                yield self
            finally:
                if affinity:
                    os.sched_setaffinity(0, affinity)
                _CURRENT.reset(token)
                fcntl.flock(lock, fcntl.LOCK_UN)


def current_budget():
    return _CURRENT.get()


def resource_limited(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        configured = os.environ.get("ADSORPTION_MEMORY_BUDGET_GB")
        if not configured or current_budget() is not None:
            return function(*args, **kwargs)
        if not Path("/proc/self/stat").is_file():
            raise ValueError("当前任务资源调度需要 Linux /proc。")
        budget = RuntimeBudget(float(configured), cpu_max=int(os.environ.get("ADSORPTION_CPU_MAX", "10")),
                               cancel_event=kwargs.get("cancel_event"), log=kwargs.get("log"))
        with budget.admission():
            return function(*args, **kwargs)
    return wrapped
