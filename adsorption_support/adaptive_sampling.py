"""Finite geometry-only raw-pose scheduling with explicit partial coverage.

The scheduler never opens a generator or evaluates a structure. A caller must
aggregate all repair variants before reporting one raw pose's outcome. Novel
geometry yield is a search heuristic, not an energy or confidence estimate.
"""

from collections import deque
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import heapq
import json
import math
from numbers import Integral, Real


VERSION = "adaptive-geometry-budget-2"
PHASES = ("coarse", "coverage", "yield", "exploration")
_BOOTSTRAP_LIMIT = 4
_INTERLEAVE_CYCLE = ("coverage", "yield", "coverage", "exploration")


def _canonical(value):
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("分层身份必须为可序列化且不含非有限数的稳定 key。") from error


def _integer(value, label, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{label} 必须为不小于 {minimum} 的整数。")
    return int(value)


def _hierarchy(stream):
    mode = stream.get("mode", {})
    if not isinstance(mode, Mapping):
        raise ValueError("分层 mode 必须为字典。")
    key = stream["key"]

    def key_part(index, default=None):
        return key[index] if isinstance(key, (tuple, list)) and index < len(key) else default

    return {
        "kind": mode.get("kind", stream.get("kind", key_part(1, "unknown"))),
        "interaction": mode.get("interaction_type", stream.get("interaction", key_part(7, "chemical"))),
        "contact_pattern": stream.get("contact_pattern", mode.get("requested_contact_pattern", key_part(6))),
        "approach": stream.get("approach_label", key_part(4, "unspecified")),
        "environment": stream.get("environment", key_part(0, "unknown")),
        "conformer": stream.get("conformer_id", key_part(3)),
        "scale": stream.get("distance_scale", key_part(5)),
        "anchors": mode.get("anchors", key_part(2, ())),
        "face": mode.get("requested_ring_face", key_part(8)),
    }


class AdaptiveSampler:
    """Reserve, then acknowledge at most one raw pose at a time.

    ``initial_allocations`` is only the bounded bootstrap's 0/1 quota,
    never a hard per-stream limit. At most four initial hierarchical draws
    precede a coverage/yield/coverage/exploration cycle. Extension phases
    select only previously sampled active strata, so feedback can matter
    even when the budget cannot visit every stratum. An unavailable phase
    is skipped; an empty generator does not spend a draw or advance the cycle.
    ``accepted=True`` means at least one new geometrically retained variant;
    ``duplicate=True`` means at least one strict-duplicate variant. The flags
    may overlap, but one feedback call spends exactly one raw-pose draw and
    earns at most one novel credit. No repair variant gets another budget.
    """

    def __init__(self, streams, total_budget, per_stratum_cap, seed=61453, *, novelty_policy="retention", chemical_exploration_limit=None):
        if not isinstance(novelty_policy, str) or novelty_policy not in {"retention", "structural"}:
            raise ValueError("novelty_policy 必须为 retention 或 structural。")
        self.novelty_policy = novelty_policy
        self._chemical_limit = (_integer(chemical_exploration_limit, "化学探索起点上限", minimum=0)
                                if chemical_exploration_limit is not None else None)
        self._chemical_streams = set()
        self._chemical_draws = 0
        self._chemical_closed = False
        self.total_budget = _integer(total_budget, "总起点预算")
        self.per_stratum_cap = _integer(per_stratum_cap, "单分层上限")
        self.seed = _integer(seed, "随机种子", minimum=0)
        self._rows, self._ties, self._paths = [], [], []
        seen = set()
        for stream in streams:
            if not isinstance(stream, Mapping) or "key" not in stream:
                raise ValueError("每个分层都需要明确的稳定 key。")
            key = _canonical(stream["key"])
            if key in seen:
                raise ValueError("分层 key 重复，无法建立独立预算身份。")
            seen.add(key)
            weight = stream.get("budget_weight", 1.)
            if isinstance(weight, bool) or not isinstance(weight, Real):
                raise ValueError("分层优先级权重必须为有限正数。")
            try:
                weight = float(weight)
            except (OverflowError, ValueError) as error:
                raise ValueError("分层优先级权重必须为有限正数。") from error
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError("分层优先级权重必须为有限正数。")
            hierarchy = _hierarchy(stream)
            if stream.get("mode", {}).get("chemical_exploration"):
                self._chemical_streams.add(len(self._rows))
            path = tuple(_canonical(value) for value in hierarchy.values())
            self._rows.append({"key": json.loads(key), "weight": weight,
                               "stable_id": hashlib.sha256(key.encode("utf-8")).hexdigest(),
                               "hierarchy": json.loads(_canonical(hierarchy))})
            self._ties.append(self._rank(("stream", key)))
            self._paths.append(path)
        self._count = len(self._rows)
        order = self._coverage_order()
        self._coverage = deque(order)
        initial = set(order[:min(_BOOTSTRAP_LIMIT, self.total_budget)])
        self._initial_allocations = [int(index in initial) for index in range(self._count)]
        self._initial_count = len(initial)
        self._bootstrap_remaining = self._initial_count
        self._sampled = [0] * self._count
        self._novel = [0] * self._count
        self._credits = [0.] * self._count
        self._duplicate = [0] * self._count
        self._exhausted = [False] * self._count
        self._revision = [0] * self._count
        self._last_draw = [0] * self._count
        self._phase_counts = [{phase: 0 for phase in PHASES} for _ in self._rows]
        self._phases = {phase: 0 for phase in PHASES}
        self._active = set(range(self._count))
        self._coarse_visited = set()
        self._draws = self._novel_total = self._duplicate_total = self._visited = self._exhausted_count = 0
        self._cycle_turn = self._heap_compactions = self._stale_pops = 0
        self._pending = self._pending_cycle = self._last_selection = None
        self._cancelled = False
        self._heap_limit = max(32, 4 * self._count)
        self._heaps = {}
        self._build_heaps()

    def _rank(self, value):
        text = f"{self.seed}\0{_canonical(value)}"
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _coverage_order(self):
        """Round-robin every hierarchy level, independent of input ordering."""
        tree = {}
        for index, path in enumerate(self._paths):
            node = tree
            for part in path:
                node = node.setdefault(part, {})
            node.setdefault(None, []).append(index)

        def walk(node, path=()):
            if None in node:
                yield from sorted(node[None], key=lambda index: self._ties[index])
                return
            children = deque(iter(walk(node[part], (*path, part))) for part in sorted(
                node, key=lambda part: self._rank(("coverage", path, part))))
            while children:
                child = children.popleft()
                try:
                    index = next(child)
                except StopIteration:
                    continue
                yield index
                children.append(child)

        return list(walk(tree))

    def _entry(self, index, phase):
        if phase == "yield":
            score = self._rows[index]["weight"] * (self._credits[index] / max(1, self._sampled[index]))
            priority = -score
        else:
            priority = self._sampled[index]
        return priority, self._last_draw[index], self._ties[index], index, self._revision[index]

    def _build_heaps(self):
        for phase in ("yield", "exploration"):
            self._heaps[phase] = [self._entry(index, phase) for index in self._active if self._sampled[index]]
            heapq.heapify(self._heaps[phase])

    def _compact_if_needed(self):
        if not self._active or any(len(heap) > self._heap_limit for heap in self._heaps.values()):
            self._heap_compactions += 1
            self._build_heaps()

    def _pop(self, phase):
        heap = self._heaps[phase]
        while heap:
            *_, index, revision = heapq.heappop(heap)
            if index in self._active and self._sampled[index] and revision == self._revision[index]:
                return index
            self._stale_pops += 1
        return None

    def _pop_coverage(self):
        while self._coverage:
            index = self._coverage.popleft()
            if index in self._active and not self._sampled[index]:
                return index
        return None

    def _stop_reason(self):
        if self._cancelled:
            return "cancelled"
        if self._draws >= self.total_budget:
            return "budget"
        if not self._active:
            return "finite_streams" if self._exhausted_count == self._count else "per_stratum_caps"
        return None

    @property
    def initial_allocations(self):
        return list(self._initial_allocations)

    @property
    def last_phase(self):
        return self._last_selection["phase"] if self._last_selection is not None else None

    @property
    def last_selection(self):
        return deepcopy(self._last_selection)

    def next_stream(self):
        if self._pending is not None:
            raise RuntimeError("上一预定起点尚未反馈或确认枯竭。")
        if not self._chemical_closed and self._chemical_limit is not None and self._chemical_draws >= self._chemical_limit:
            self._active.difference_update(self._chemical_streams)
            self._chemical_closed = True
        if self._stop_reason() is not None:
            return None
        index, phase, cycle_slot = None, "coverage", None
        if self._bootstrap_remaining:
            index = self._pop_coverage()
        if index is None:
            for offset in range(len(_INTERLEAVE_CYCLE)):
                slot = (self._cycle_turn + offset) % len(_INTERLEAVE_CYCLE)
                phase = _INTERLEAVE_CYCLE[slot]
                index = self._pop_coverage() if phase == "coverage" else self._pop(phase)
                if index is not None:
                    cycle_slot = slot
                    break
        if index is None:
            return None
        if phase == "coverage" and self._paths[index][:4] not in self._coarse_visited:
            phase = "coarse"
        self._pending = index, phase
        self._pending_cycle = cycle_slot
        reason = {"coarse": "hierarchical_mechanism_coverage", "coverage": "unvisited_stratum_coverage",
                  "yield": "geometric_novelty_yield", "exploration": "least_sampled_stratum_exploration"}[phase]
        self._last_selection = {"policy": VERSION, "stream_index": index,
                                "stable_id": self._rows[index]["stable_id"], "phase": phase,
                                "reason": reason, "stream_sampled_before": self._sampled[index],
                                "total_sampled_before": self._draws}
        return index

    def _check_pending(self, index):
        if (isinstance(index, bool) or not isinstance(index, Integral) or self._pending is None
                or index != self._pending[0]):
            raise ValueError("该分层不是当前预定的待确认起点。")
        return int(index), self._pending[1]

    def feedback(self, index, *, accepted=False, duplicate=False, novelty_credit=None):
        index, phase = self._check_pending(index)
        if not isinstance(accepted, bool) or not isinstance(duplicate, bool):
            raise ValueError("每个原始起点的汇总反馈必须为布尔值。")
        credit = float(accepted) if self.novelty_policy == "retention" else novelty_credit
        if (isinstance(credit, bool) or not isinstance(credit, Real) or not math.isfinite(credit)
                or not 0 <= credit <= 1 or (not accepted and credit != 0)):
            raise ValueError("新颖性反馈需要 0–1 有限数；未保留的起点不得获得奖励。")
        cycle_slot = self._pending_cycle
        self._pending = None
        self._pending_cycle = None
        self._visited += self._sampled[index] == 0
        self._sampled[index] += 1
        self._novel[index] += accepted
        self._credits[index] += credit
        self._duplicate[index] += duplicate
        self._draws += 1
        self._chemical_draws += index in self._chemical_streams
        self._novel_total += accepted
        self._duplicate_total += duplicate
        self._phase_counts[index][phase] += 1
        self._phases[phase] += 1
        self._coarse_visited.add(self._paths[index][:4])
        self._last_draw[index] = self._draws
        self._revision[index] += 1
        if cycle_slot is None:
            self._bootstrap_remaining = max(0, self._bootstrap_remaining - 1)
        else:
            self._cycle_turn = (cycle_slot + 1) % len(_INTERLEAVE_CYCLE)
        if self._sampled[index] >= self.per_stratum_cap:
            self._active.remove(index)
        else:
            for heap_phase, heap in self._heaps.items():
                heapq.heappush(heap, self._entry(index, heap_phase))
        self._compact_if_needed()

    def exhausted(self, index):
        index, _ = self._check_pending(index)
        self._pending = None
        self._pending_cycle = None
        self._active.remove(index)
        self._exhausted[index] = True
        self._exhausted_count += 1
        self._revision[index] += 1
        self._compact_if_needed()

    def cancel(self):
        """Discard an unspent reservation when the caller ends this run."""
        self._pending = self._pending_cycle = None
        self._cancelled = True

    def summary(self):
        return {"policy": VERSION, "novelty_policy": self.novelty_policy,
                "chemical_exploration": {"limit": self._chemical_limit, "sampled": self._chemical_draws,
                    "stream_count": len(self._chemical_streams), "shares_raw_budget": True},
                "structural_credit": sum(self._credits) if self.novelty_policy == "structural" else None,
                "seed": self.seed, "total_budget": self.total_budget,
                "per_stratum_cap": self.per_stratum_cap, "stream_count": self._count,
                "sampled": self._draws, "novel": self._novel_total, "duplicate": self._duplicate_total,
                "visited_streams": self._visited, "unvisited_streams": self._count - self._visited,
                "coverage_complete": bool(self._count) and self._visited == self._count,
                "exhausted_streams": self._exhausted_count, "pending_stream": self._pending[0] if self._pending else None,
                "initial_coverage_quota": self._initial_count, "phase_counts": dict(self._phases),
                "bootstrap_draw_limit": _BOOTSTRAP_LIMIT,
                "bootstrap_sampled": self._initial_count - self._bootstrap_remaining,
                "interleave_cycle": list(_INTERLEAVE_CYCLE),
                "stop_reason": self._stop_reason(), "heap_entries": {phase: len(heap) for phase, heap in self._heaps.items()},
                "heap_entry_limit": self._heap_limit, "heap_compactions": self._heap_compactions,
                "stale_heap_pops": self._stale_pops, "energy_signal_used": False, "search_converged": False,
                "confidence_estimated": False, "novelty_signal": ("maximum_structural_credit_over_retained_variants"
                    if self.novelty_policy == "structural" else "raw_pose_with_any_new_geometrically_retained_variant"),
                "duplicate_signal": "raw_pose_with_any_strict_duplicate_variant;may_overlap_novel",
                "hierarchy": ["kind", "interaction", "contact_pattern", "approach", "environment", "conformer", "scale", "anchors", "face"],
                "extension": "interleave_unvisited_coverage_weighted_geometric_yield_and_least_sampled_exploration",
                "extension_pool": "previously_sampled_active_strata_only",
                "coverage_log": "per_stream_includes_every_input_stratum_including_unvisited"}

    def per_stream(self):
        return [{**deepcopy(row), "index": index, "initial_quota": self._initial_allocations[index],
                 "allocation": self._sampled[index], "cap": self.per_stratum_cap,
                 "sampled": self._sampled[index], "novel": self._novel[index], "duplicate": self._duplicate[index],
                 "feedback_credit": self._credits[index],
                 "exhausted": self._exhausted[index], "visit": self._sampled[index] > 0,
                 "visited": self._sampled[index] > 0, "phase_counts": dict(self._phase_counts[index]),
                 "geometric_novel_yield": self._novel[index] / self._sampled[index] if self._sampled[index] else None}
                for index, row in enumerate(self._rows)]
