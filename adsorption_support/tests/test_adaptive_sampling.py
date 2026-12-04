"""Finite raw-pose budgets, hierarchical coverage and non-energy exploration."""

from copy import deepcopy
import json

import pytest

from adsorption_support.adaptive_sampling import AdaptiveSampler, VERSION


def stream(index, *, kind="single", interaction="chemical", pattern=None,
           approach="top", environment=None, conformer=0, scale=1., anchors=(0,), weight=1.):
    environment = str(index) if environment is None else environment
    return {"key": (environment, kind, anchors, conformer, approach, scale, pattern, interaction, index),
            "mode": {"kind": kind, "interaction_type": interaction, "anchors": anchors},
            "contact_pattern": pattern, "approach_label": approach,
            "environment": environment, "distance_scale": scale, "budget_weight": weight}


def draw_all(sampler, *, accepted=lambda index: True, duplicate=lambda index: False):
    selected = []
    while (index := sampler.next_stream()) is not None:
        selected.append(index)
        sampler.feedback(index, accepted=accepted(index), duplicate=duplicate(index))
    return selected


def test_budget_smaller_than_number_of_strata_is_partial_coverage_not_an_error():
    streams = [stream(i) for i in range(10)]
    sampler = AdaptiveSampler(streams, 3, 9, seed=17)
    assert len(sampler.initial_allocations) == len(streams)
    assert sum(sampler.initial_allocations) == 3
    assert set(sampler.initial_allocations) <= {0, 1}
    selected = draw_all(sampler)
    assert len(selected) == len(set(selected)) == 3
    summary = sampler.summary()
    assert summary["sampled"] == 3 and summary["stop_reason"] == "budget"
    assert summary["visited_streams"] == 3 and summary["unvisited_streams"] == 7
    assert not summary["coverage_complete"]
    assert len(sampler.per_stream()) == 10
    assert sum(row["sampled"] == 0 for row in sampler.per_stream()) == 7


def test_coarse_mode_kinds_are_covered_before_a_large_family_can_dominate():
    streams = [stream(i) for i in range(60)] + [stream(60, kind="ring"), stream(61, kind="free")]
    sampler = AdaptiveSampler(streams, 3, 20, seed=23)
    selected = draw_all(sampler)
    assert {streams[i]["mode"]["kind"] for i in selected} == {"single", "ring", "free"}
    assert sampler.summary()["phase_counts"]["coarse"] == 3


@pytest.mark.parametrize("dimension,values", [
    ("interaction", ["chemical", "weak_atomic_contact"]),
    ("pattern", ["chelate_same_center", "cross_center"]),
    ("approach", ["top", "side"]),
])
def test_hierarchy_also_preserves_interaction_pattern_and_approach(dimension, values):
    streams = [stream(i, **{dimension: values[0]}) for i in range(30)]
    streams.append(stream(30, **{dimension: values[1]}))
    selected = draw_all(AdaptiveSampler(streams, 2, 5, seed=11))
    assert 30 in selected and len(selected) == 2


def test_secondary_coverage_spreads_environments_conformers_scales_and_anchors():
    streams = [stream(i, environment=str(i % 2), conformer=(i // 2) % 2,
                      scale=(.85, 1.15)[(i // 4) % 2], anchors=((i // 8) % 2,)) for i in range(16)]
    chosen = draw_all(AdaptiveSampler(streams, 32, 4, seed=9))
    assert len(set(chosen)) == 16
    assert {streams[i]["environment"] for i in chosen[:2]} == {"0", "1"}
    assert {streams[i]["key"][3] for i in chosen[:4]} == {0, 1}


def test_empty_generator_returns_its_quota_without_consuming_a_raw_draw():
    sampler = AdaptiveSampler([stream(i) for i in range(7)], 3, 5, seed=7)
    first = sampler.next_stream()
    sampler.exhausted(first)
    assert sampler.summary()["sampled"] == 0
    selected = draw_all(sampler)
    assert len(selected) == 3 and first not in selected
    assert sampler.per_stream()[first]["exhausted"]
    assert sampler.per_stream()[first]["sampled"] == 0


def test_every_finite_generator_can_exhaust_before_the_budget_without_false_sampling():
    sampler = AdaptiveSampler([stream(i) for i in range(4)], 100, 20)
    remaining = [2, 1, 0, 3]
    while (index := sampler.next_stream()) is not None:
        if not remaining[index]:
            sampler.exhausted(index)
        else:
            remaining[index] -= 1
            sampler.feedback(index, accepted=True)
    assert sampler.summary()["sampled"] == 6
    assert sampler.summary()["stop_reason"] == "finite_streams"
    assert sampler.summary()["unvisited_streams"] == 1
    assert not sampler.summary()["coverage_complete"]


def test_per_stratum_caps_are_hard_even_when_the_total_budget_is_larger():
    sampler = AdaptiveSampler([stream(i) for i in range(3)], 100, 2)
    assert len(draw_all(sampler)) == 6
    assert [row["sampled"] for row in sampler.per_stream()] == [2, 2, 2]
    assert sampler.summary()["stop_reason"] == "per_stratum_caps"


def test_empty_input_has_no_work_and_no_complete_coverage_claim():
    sampler = AdaptiveSampler([], 10, 5)
    assert sampler.next_stream() is None
    assert sampler.summary()["stop_reason"] == "finite_streams"
    assert sampler.summary()["sampled"] == 0 and sampler.initial_allocations == []
    assert not sampler.summary()["coverage_complete"]


def test_one_unconfirmed_reservation_cannot_be_reissued_or_counted_twice():
    sampler = AdaptiveSampler([stream(i) for i in range(3)], 5, 3)
    index = sampler.next_stream()
    assert sampler.summary()["sampled"] == 0
    with pytest.raises(RuntimeError, match="反馈|确认"):
        sampler.next_stream()
    with pytest.raises(ValueError, match="预定|待确认"):
        sampler.feedback((index + 1) % 3)
    sampler.feedback(index, accepted=True)
    with pytest.raises(ValueError, match="预定|待确认"):
        sampler.feedback(index, accepted=True)
    assert sampler.summary()["sampled"] == 1


def test_repair_outcomes_aggregate_to_one_raw_pose_with_at_most_one_novel_credit():
    sampler = AdaptiveSampler([stream(0)], 2, 5)
    index = sampler.next_stream()
    sampler.feedback(index, accepted=True, duplicate=True)
    assert sampler.summary()["sampled"] == 1
    assert sampler.summary()["novel"] == 1 and sampler.summary()["duplicate"] == 1
    index = sampler.next_stream()
    sampler.feedback(index, accepted=False, duplicate=True)
    assert sampler.summary()["sampled"] == 2
    assert sampler.summary()["novel"] == 1 and sampler.summary()["duplicate"] == 2
    assert sampler.per_stream()[0]["allocation"] == 2


def test_expansion_alternates_novel_yield_and_under_sampled_exploration_without_starvation():
    sampler = AdaptiveSampler([stream(i) for i in range(5)], 45, 40, seed=42)
    phases = []
    while (index := sampler.next_stream()) is not None:
        phases.append(sampler.last_phase)
        sampler.feedback(index, accepted=index == 0, duplicate=index != 0)
    rows = sampler.per_stream()
    assert all(row["sampled"] >= 4 for row in rows)
    assert rows[0]["sampled"] > rows[-1]["sampled"]
    extension = [phase for phase in phases if phase in {"yield", "exploration"}]
    assert extension and extension == ["yield" if i % 2 == 0 else "exploration" for i in range(len(extension))]


@pytest.mark.parametrize("distinct_mechanisms", [False, True])
def test_feedback_and_exploration_are_used_before_oversubscribed_coverage_is_complete(distinct_mechanisms):
    streams = [stream(i, pattern=f"mechanism-{i}" if distinct_mechanisms else None) for i in range(300)]
    sampler = AdaptiveSampler(streams, 200, 20, seed=17)
    productive = None
    phases = []
    visited_at_first_yield = None
    while (index := sampler.next_stream()) is not None:
        if productive is None:
            productive = index
        phases.append(sampler.last_phase)
        if sampler.last_phase == "yield" and visited_at_first_yield is None:
            visited_at_first_yield = sampler.summary()["visited_streams"]
        sampler.feedback(index, accepted=index == productive, duplicate=index != productive)
    summary, rows = sampler.summary(), sampler.per_stream()
    assert summary["phase_counts"]["yield"] > 0
    assert summary["phase_counts"]["exploration"] > 0
    assert visited_at_first_yield is not None and visited_at_first_yield < 300
    assert rows[productive]["sampled"] > 1
    assert 4 < summary["visited_streams"] < 200
    assert sum(row["sampled"] for row in rows) == summary["sampled"] == 200
    assert len(rows) == 300
    assert sum(not row["visited"] for row in rows) == summary["unvisited_streams"]
    assert not summary["coverage_complete"]
    assert summary["energy_signal_used"] is False


def test_low_budget_feedback_changes_the_next_yield_choice_before_all_strata_are_visited():
    streams = [stream(i) for i in range(300)]
    first = AdaptiveSampler(streams, 200, 20, seed=17)
    second = AdaptiveSampler(streams, 200, 20, seed=17)
    bootstrap = []
    for turn in range(first.summary()["bootstrap_draw_limit"]):
        a, b = first.next_stream(), second.next_stream()
        assert a == b
        bootstrap.append(a)
        first.feedback(a, accepted=turn == 0)
        second.feedback(b, accepted=turn == 1)
    # The cycle first continues unvisited coverage, then consults feedback.
    a, b = first.next_stream(), second.next_stream()
    assert a == b and a not in bootstrap
    first.feedback(a)
    second.feedback(b)
    assert first.next_stream() == bootstrap[0]
    assert second.next_stream() == bootstrap[1]
    assert first.last_phase == second.last_phase == "yield"
    assert first.summary()["unvisited_streams"] == second.summary()["unvisited_streams"] == 295


def test_cap_one_skips_unavailable_feedback_phases_and_only_records_actual_coverage():
    sampler = AdaptiveSampler([stream(i) for i in range(300)], 200, 1, seed=17)
    selected = draw_all(sampler)
    summary = sampler.summary()
    assert len(selected) == len(set(selected)) == summary["visited_streams"] == 200
    assert summary["unvisited_streams"] == 100
    assert summary["phase_counts"]["yield"] == summary["phase_counts"]["exploration"] == 0
    assert sum(summary["phase_counts"].values()) == summary["sampled"] == 200
    assert all(row["sampled"] <= 1 for row in sampler.per_stream())


def test_exhausted_yield_reservation_does_not_spend_a_draw_or_advance_to_coverage():
    sampler = AdaptiveSampler([stream(i) for i in range(30)], 20, 10, seed=17)
    while (index := sampler.next_stream()) is not None and sampler.last_phase != "yield":
        sampler.feedback(index, accepted=True)
    assert index is not None and sampler.last_phase == "yield"
    before = sampler.summary()["sampled"]
    sampler.exhausted(index)
    replacement = sampler.next_stream()
    assert replacement is not None and replacement != index
    assert sampler.last_phase == "yield"
    assert sampler.summary()["sampled"] == before
    assert sampler.summary()["phase_counts"]["yield"] == 0
    sampler.feedback(replacement, accepted=True)
    assert sampler.summary()["sampled"] == before + 1
    assert sampler.summary()["phase_counts"]["yield"] == 1
    assert sampler.next_stream() is not None
    assert sampler.last_phase in {"coarse", "coverage"}


def test_empty_bootstrap_generators_return_opportunities_without_shortening_the_prefix():
    sampler = AdaptiveSampler([stream(i) for i in range(12)], 9, 10, seed=17)
    exhausted = []
    for _ in range(3):
        index = sampler.next_stream()
        exhausted.append(index)
        sampler.exhausted(index)
    assert sampler.summary()["sampled"] == sampler.summary()["bootstrap_sampled"] == 0
    assert sampler.summary()["exhausted_streams"] == 3
    for _ in range(4):
        index = sampler.next_stream()
        assert index not in exhausted and sampler.last_phase in {"coarse", "coverage"}
        sampler.feedback(index)
    assert sampler.summary()["sampled"] == sampler.summary()["bootstrap_sampled"] == 4
    assert sum(sampler.initial_allocations) == sampler.summary()["initial_coverage_quota"] == 4


def test_partial_coverage_schedule_stays_stable_when_input_strata_are_reordered():
    streams = [stream(i, kind=("single", "ring", "free")[i % 3], weight=1 + i % 5) for i in range(300)]

    def run(values):
        sampler = AdaptiveSampler(values, 200, 12, seed=71)
        decisions = []
        while (index := sampler.next_stream()) is not None:
            decisions.append((values[index]["key"], sampler.last_phase))
            sampler.feedback(index, accepted=int(values[index]["environment"]) % 7 == 0)
        return decisions, sampler.summary()["unvisited_streams"]

    forward, forward_unvisited = run(streams)
    reverse, reverse_unvisited = run(list(reversed(streams)))
    assert forward == reverse
    assert forward_unvisited == reverse_unvisited > 0
    assert any(phase == "yield" for _, phase in forward)
    assert any(phase == "exploration" for _, phase in forward)


def test_large_finite_weights_preserve_yield_priority_after_multiple_novel_draws():
    sampler = AdaptiveSampler([stream(0, weight=1e308), stream(1, weight=1e308),
                               stream(2, weight=1.5e308)], 25, 25)
    yield_selections = []
    while (index := sampler.next_stream()) is not None:
        if sampler.last_phase == "yield":
            yield_selections.append(index)
        sampler.feedback(index, accepted=True)
    assert len(yield_selections) > 3
    assert set(yield_selections) == {2}


def test_seed_and_stable_identity_make_selection_deterministic_under_input_reordering():
    streams = [stream(i, kind=("single", "ring")[i % 2], weight=1 + i % 3) for i in range(20)]

    def run(values, seed):
        sampler = AdaptiveSampler(values, 35, 5, seed=seed)
        selected = draw_all(sampler, accepted=lambda i: values[i]["mode"]["kind"] == "ring")
        return [json.dumps(values[i]["key"]) for i in selected]

    before = deepcopy(streams)
    first = run(streams, 17)
    assert first == run(streams, 17) == run(list(reversed(streams)), 17)
    assert first != run(streams, 18)
    assert streams == before


def test_heap_stale_entries_stay_bounded_for_long_adaptive_runs():
    sampler = AdaptiveSampler([stream(i, weight=100. if i == 0 else 1.) for i in range(12)], 5000, 5000)
    while (index := sampler.next_stream()) is not None:
        sampler.feedback(index, accepted=index == 0, duplicate=index != 0)
        summary = sampler.summary()
        assert max(summary["heap_entries"].values()) <= summary["heap_entry_limit"]
    assert sampler.summary()["sampled"] == 5000
    assert all(row["sampled"] > 0 for row in sampler.per_stream())


def test_phase_diagnostics_and_last_selection_are_json_safe_and_read_only_copies():
    sampler = AdaptiveSampler([stream(i) for i in range(3)], 5, 3)
    index = sampler.next_stream()
    selection = sampler.last_selection
    assert selection["stream_index"] == index and selection["policy"] == VERSION
    selection["phase"] = "changed by caller"
    assert sampler.last_phase != "changed by caller"
    sampler.feedback(index, accepted=True)
    draw_all(sampler)
    summary, rows = sampler.summary(), sampler.per_stream()
    assert summary["policy"] == VERSION
    assert sum(summary["phase_counts"].values()) == summary["sampled"]
    assert sum(sum(row["phase_counts"].values()) for row in rows) == summary["sampled"]
    assert summary["energy_signal_used"] is False and summary["search_converged"] is False
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows


@pytest.mark.parametrize("budget,cap", [(0, 1), (-1, 2), (1.5, 2), (True, 2), (2, 0), (2, -1), (2, 1.5), (2, True)])
def test_invalid_budgets_are_rejected(budget, cap):
    with pytest.raises(ValueError):
        AdaptiveSampler([stream(0)], budget, cap)


@pytest.mark.parametrize("weight", [0., -1., float("nan"), float("inf"), True, "1",
                                    pytest.param(10 ** 1000, id="overflowing-integer")])
def test_invalid_weights_are_rejected(weight):
    with pytest.raises(ValueError):
        AdaptiveSampler([stream(0, weight=weight)], 3, 2)


def test_duplicate_or_nonfinite_stream_keys_are_rejected():
    value = stream(0)
    with pytest.raises(ValueError, match="重复"):
        AdaptiveSampler([value, deepcopy(value)], 3, 2)
    with pytest.raises(ValueError):
        AdaptiveSampler([{"key": [float("nan")]}], 3, 2)
    with pytest.raises(ValueError):
        AdaptiveSampler([{"budget_weight": 1.}], 3, 2)


def test_invalid_feedback_flags_and_indices_are_rejected_without_spending_budget():
    sampler = AdaptiveSampler([stream(0)], 3, 2)
    index = sampler.next_stream()
    with pytest.raises(ValueError):
        sampler.feedback(index, accepted=2)
    with pytest.raises(ValueError):
        sampler.feedback(-1)
    assert sampler.summary()["sampled"] == 0
    sampler.feedback(index, accepted=True)
