"""Adversarial selection tests use synthetic ranks, not claims of model accuracy."""

from copy import deepcopy
from contextlib import contextmanager
import json
from pathlib import Path
import threading

import numpy as np
import pytest

from adsorption_support.selection_groups import multimodel_plan, search_plan
from adsorption_support.tests.test_selection_groups import row, feature


def pool(count=30):
    rows = [{**row(i, i*.1, height=2.+i*.5), "status": "evaluated"} for i in range(count)]
    features = [feature(i*.11) for i in range(count)]
    tables = [[{"candidate_id": i, "energy_eV": i*.1, "status": "evaluated"} for i in range(count)],
              [{"candidate_id": i, "energy_eV": -10. if i == count-1 else i*.1, "status": "evaluated"}
               for i in range(count)]]
    return rows, features, tables


@pytest.mark.parametrize("limit", [1, 2, 4, 20])
def test_secondary_winner_outside_primary_window_is_retained_within_shared_budget(limit):
    rows, features, tables = pool()
    plan = search_plan(rows, features, limit, .1, model_tables=tables)
    selected = {rows[i]["candidate_id"] for i in plan["indices"]}
    assert 0 in selected and len(selected) <= limit
    if limit >= 2:
        assert 29 in selected
        assert plan["reasons"][29] == "secondary_model_low_energy"
    else:
        assert plan["secondary_winner_disposition"][0]["disposition"] == "budget_limited"
    assert not plan["calibrated_uncertainty"]


def test_model_offsets_and_input_order_do_not_change_selection():
    rows, features, tables = pool()
    before = multimodel_plan(rows, features, tables, 5, .2)
    shifted = deepcopy(tables)
    for mi, table in enumerate(shifted):
        for item in table:
            item["energy_eV"] += (-10000 if mi else 5000)
    after = multimodel_plan(rows[::-1], features[::-1], shifted, 5, .2)
    assert [rows[i]["candidate_id"] for i in before["indices"]] == [rows[::-1][i]["candidate_id"] for i in after["indices"]]
    assert before["channel_counts"] == after["channel_counts"]


def test_similar_secondary_winner_is_covered_without_recommending_duplicate_group():
    rows, features, tables = pool(3)
    rows[2]["geometry_summary"] = deepcopy(rows[0]["geometry_summary"])
    features[2] = features[0]
    plan = multimodel_plan(rows, features, tables, 3, .1)
    selected = {rows[i]["candidate_id"] for i in plan["indices"]}
    assert not {0, 2} <= selected
    assert plan["secondary_winner_disposition"][0]["disposition"] == "similar_group_already_selected"
    assert len({plan["selection_details"][i]["similarity_group_id"] for i in plan["indices"]}) == len(selected)


def test_partial_or_failed_model_does_not_invent_disagreement_or_remove_geometry():
    rows, features, tables = pool(4)
    tables[1] = [{"candidate_id": 3, "status": "evaluated", "energy_eV": -10.},
                 {"candidate_id": 2, "status": "failed"}]
    rows[-2].update(status="failed", energy_eV=None)
    plan = multimodel_plan(rows, features, tables, 4, .5, exploration_ids={2})
    assert 3 in plan["indices"]
    assert 2 in plan["indices"]
    assert not plan["model_agreement"]["calibrated_uncertainty"]
    assert plan["channel_counts"].get("model_rank_disagreement", 0) == 0


def test_unknown_prediction_near_selected_geometry_is_grouped_without_fake_energy():
    rows, features, tables = pool(4)
    rows[2].update(status="failed", energy_eV=None, geometry_summary=deepcopy(rows[0]["geometry_summary"]))
    features[2] = features[0]
    plan = multimodel_plan(rows, features, tables, 4, .5, exploration_ids={2})
    assert not {0, 2} <= set(plan["indices"])
    group = next(g for g in plan["groups"] if any(m["candidate_id"] == 2 for m in g["members"]))
    assert next(m for m in group["members"] if m["candidate_id"] == 2)["energy_eV"] is None


def test_unavailable_second_model_preserves_single_model_policy():
    rows, features, tables = pool(4)
    tables[1] = [{"candidate_id": i, "status": "failed"} for i in range(4)]
    assert multimodel_plan(rows, features, tables, 3, .2) == search_plan(rows, features, 3, .2)


def test_single_point_model_winner_does_not_depend_on_geometry_exploration_switch():
    rows, features, tables = pool()
    plan = search_plan(rows, features, 2, 0., model_tables=tables)
    assert plan["indices"] == [0, 29]


def test_channels_keep_independent_geometry_and_report_selected_reasons():
    rows, features, tables = pool()
    plan = multimodel_plan(rows, features, tables, 4, .25, exploration_ids={20})
    assert 20 in plan["indices"]
    assert plan["reasons"][20] == "independent_geometry_exploration"
    assert len(plan["indices"]) == sum(plan["channel_counts"].values()) <= 4
    assert len({plan["selection_details"][i]["similarity_group_id"] for i in plan["indices"]}) == len(plan["indices"])


def test_joint_selection_honors_cancellation():
    rows, features, tables = pool()
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        multimodel_plan(rows, features, tables, 4, .2, cancel_event=cancel)


def test_already_computed_tables_do_not_get_mutated():
    rows, features, tables = pool(4)
    before = deepcopy((rows, tables))
    multimodel_plan(rows, features, tables, 4, .2)
    assert (rows, tables) == before
    assert np.isfinite(features[0]["vectors"]).all()


@pytest.mark.parametrize("mode", ["single_point", "screen_relax"])
def test_both_workflows_keep_secondary_winner_outside_primary_energy_window(tmp_path, mode):
    pytest.importorskip("dscribe")
    from adsorption_support.refinement import refine_result
    from adsorption_support.result_selection import load_run, export_selected
    from adsorption_support.result_catalog import view_rows
    from adsorption_support.tests.test_single_point import geometric_run, options, CoordinateScore
    source = geometric_run(tmp_path/'source')
    root = Path(source['output'])
    originals = [json.loads(line) for line in (root/'candidate_ledger.jsonl').read_text(encoding='utf-8').splitlines()]
    originals = [row for row in originals if row.get('file')]
    def axis(row):
        return np.diff(np.asarray(row['coords']), axis=0)[0]
    target = max(originals, key=lambda row: np.linalg.norm(axis(row)-axis(originals[0])))['candidate_id']
    assert target != originals[0]['candidate_id']
    def identify(coords):
        return min(originals, key=lambda row: np.linalg.norm(np.asarray(row['coords'])-coords))['candidate_id']
    @contextmanager
    def factory(config):
        secondary = config['path'] == 'secondary-injection'
        class Scores(CoordinateScore):
            def calculate(self, *args, **kwargs):
                super().calculate(*args, **kwargs)
                cid = identify(self.atoms.positions[self.atoms.get_tags() == 2])
                self.results['energy'] = (-10. if cid == target else 10.) if secondary else (40. if cid == target else 0.)
                self.results['forces'][:] = 0.
        yield Scores()
    config = {**options(), 'model_mode': mode, 'bypass_fraction': 0., 'descriptor_budget': 20,
        'relaxation_budget': 12, 'selection_budget': 2, 'relaxation': {'max_steps': 1},
        'grouping': {'energy_window_eV': .5},
        'models': [{'kind': 'mace', 'path': 'test-injection'}, {'kind': 'mace', 'path': 'secondary-injection'}]}
    before = {path: path.read_bytes() for path in map(Path, source['files'])}
    record = refine_result(root, config, calculator_factory=factory)
    assert record['status'] == 'completed', record.get('error')
    selected = next(row for row in record['recommended'] if row['candidate_id'] == target)
    assert selected['selection_channel'] == 'secondary_model_low_energy'
    assert selected['relative_primary_model_energy_eV'] > .5
    assert len(record['recommended']) <= 2
    assert record['counts']['model_relaxation_attempts'] <= 12
    assert before == {path: path.read_bytes() for path in before}
    catalog, rows, _ = load_run(root)
    recommendations = view_rows(rows, 'recommended', active=catalog['active_refinement'])
    exported = export_selected(root, recommendations, tmp_path/'export')
    _, copied, _ = load_run(exported['output'])
    assert any(row.get('selection_reason') == 'secondary_model_low_energy' for row in copied)
