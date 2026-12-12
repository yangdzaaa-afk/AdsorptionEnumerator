"""Independent mechanics and admission counterexamples, not ML accuracy tests."""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
from pymatgen.core import Lattice, Structure
import pytest

from adsorption_support.backend_config import BackendOptions
from adsorption_support.endpoint_review import review_endpoint
from adsorption_support.refinement import refine_result
from adsorption_support.result_catalog import screening_summary, view_rows
from adsorption_support.result_selection import export_selected, load_run
from adsorption_support.staged_screening import resume_result, shortlist
from adsorption_support.tests.test_single_point import CoordinateScore, geometric_run, options


@pytest.fixture
def requires_real_soap():
    # The injected ASE engines below still use actual SOAP for selection.
    pytest.importorskip("dscribe", reason="真实 SOAP 集成测试需要 requirements-backend.txt")


@contextmanager
def stable_model(config):
    class Stable(CoordinateScore):
        def calculate(self, *args, **kwargs):
            super().calculate(*args, **kwargs)
            self.results['forces'][:] = 0
    yield Stable()


def settings():
    return {**options(), 'model_mode': 'screen_relax', 'relaxation_budget': 3,
            'descriptor_budget': 20, 'relaxation': {'max_steps': 2, 'fmax': .1}}


@pytest.mark.usefixtures("requires_real_soap")
def test_staged_end_to_end_preserves_originals_and_exports_reviewed_endpoints(tmp_path):
    result = geometric_run(tmp_path / 'source')
    before = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in result['files']}
    record = refine_result(result['output'], settings(), calculator_factory=stable_model)
    assert record['status'] == 'completed', record.get('error')
    assert 0 < record['counts']['model_relaxation_attempts'] <= 3
    assert record['counts']['model_single_point_successes'] == len(before)
    assert record['recommended']
    assert all(r['state'] == 'pre_relaxed' and r['numerical_converged'] and r['review']['passed']
               for r in record['recommended'])
    assert len({r['similarity_group_id'] for r in record['recommended']}) == len(record['recommended'])
    assert before == {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in before}
    catalog, rows, _ = load_run(result['output'])
    assert not catalog.get('catalog_warnings')
    assert len(catalog['refinement_runs']) == 1  # internal single-point stage stays private
    recommended = view_rows(rows, 'recommended', active=catalog['active_refinement'])
    assert len(recommended) == len(record['recommended'])
    assert all(r['endpoint_review']['passed'] and r['selection_explanation'] for r in recommended)
    assert '实际终点分组' in '\n'.join(screening_summary(catalog, rows))
    groups = view_rows(rows, 'groups', active=catalog['active_refinement'])
    assert len(groups) == record['counts']['similarity_groups']
    from adsorption_support.terminal_results import ResultBrowser
    browser = ResultBrowser(result['output'], write=lambda text: None)
    group = recommended[0]['similarity_group_id']
    browser.command('group ' + group)
    assert browser.visible() and all(r['structure_state'] == 'pre_relaxed' for r in browser.visible())
    export = export_selected(result['output'], recommended, tmp_path / 'export')
    _, copied, _ = load_run(export['output'])
    assert len(copied) == len(recommended)
    assert all(r['endpoint_review']['passed'] for r in copied)


@pytest.mark.usefixtures("requires_real_soap")
def test_unconverged_endpoints_do_not_fill_recommendations(tmp_path):
    from adsorption_support.tests.test_single_point import model_factory
    result = geometric_run(tmp_path / 'source')
    config = settings()
    config['relaxation'] = {'max_steps': 0, 'fmax': .1}
    record = refine_result(result['output'], config, calculator_factory=model_factory)
    assert record['status'] == 'no_qualified_endpoints', record.get('error')
    assert not record['recommended']
    assert record['counts']['review_endpoints'] > 0
    catalog, rows, _ = load_run(result['output'])
    assert view_rows(rows, 'review', active=catalog['active_refinement'])
    assert '本轮尚无合格推荐' in '\n'.join(screening_summary(catalog, rows))


def stopped_run(tmp_path):
    result = geometric_run(tmp_path / 'source')
    cancel = threading.Event()
    def log(message):
        if message.startswith('终点记录 '):
            cancel.set()
    record = refine_result(result['output'], settings(), calculator_factory=stable_model, cancel_event=cancel, log=log)
    assert record['status'] == 'cancelled', record.get('error')
    assert len(record['candidates']) == 1
    return result, record


@pytest.mark.usefixtures("requires_real_soap")
def test_resume_reuses_completed_stages_and_keeps_round_and_source_identity(tmp_path):
    result, partial = stopped_run(tmp_path)
    old = partial['candidates'][0]
    old_bytes = (Path(partial['manifest']).parent / old['file']).read_bytes()
    loaded = []
    @contextmanager
    def tracked(config):
        loaded.append(config)
        with stable_model(config) as calculator:
            yield calculator
    resumed = resume_result(result['output'], calculator_factory=tracked)
    assert resumed['status'] == 'completed', resumed.get('error')
    assert resumed['manifest'] == partial['manifest']
    assert len(loaded) == 1  # pending relaxation only; no full-pool scoring again
    assert (Path(resumed['manifest']).parent / old['file']).read_bytes() == old_bytes
    assert len({r['candidate_id'] for r in resumed['candidates']}) == len(resumed['candidates'])
    with pytest.raises(ValueError, match='没有可续接'):
        resume_result(result['output'], calculator_factory=tracked)


@pytest.mark.parametrize('change', ['source', 'ledger', 'weight', 'endpoint', 'settings'])
@pytest.mark.usefixtures("requires_real_soap")
def test_resume_rejects_stale_inputs_or_outputs(tmp_path, change):
    result, partial = stopped_run(tmp_path)
    root, path = Path(result['output']), Path(partial['manifest'])
    if change == 'source':
        source = Path(result['files'][0])
        source.write_text(source.read_text(encoding="utf-8") + '\n', encoding="utf-8")
    elif change == 'ledger':
        ledger = root / 'candidate_ledger.jsonl'
        ledger.write_text(ledger.read_text(encoding="utf-8") + '\n', encoding="utf-8")
    elif change == 'weight':
        weight = tmp_path / 'weight.model'
        weight.write_text('changed', encoding="utf-8")
        partial['settings']['models'][0]['path'] = str(weight)
        path.write_text(json.dumps(partial), encoding="utf-8")
    elif change == 'settings':
        partial['settings']['relaxation']['fmax'] = .2
        path.write_text(json.dumps(partial), encoding="utf-8")
    else:
        endpoint = path.parent / partial['candidates'][0]['file']
        endpoint.write_text(endpoint.read_text(encoding="utf-8") + '\n', encoding="utf-8")
    if change == 'endpoint':
        record = resume_result(root, calculator_factory=stable_model)
        assert record['status'] == 'failed' and '结构被修改' in record['error']
    else:
        with pytest.raises((ValueError, json.JSONDecodeError)):
            resume_result(root, calculator_factory=stable_model)


def test_final_frame_identity_contact_and_fixed_layer_counterexamples():
    slab = Structure(Lattice.orthorhombic(8, 8, 20), ['Cu'], [[0, 0, 5]], coords_are_cartesian=True,
                     site_properties={'selective_dynamics': [[False] * 3]})
    symbols = ['N', 'O', 'H']
    initial = [[0, 0, 7], [1.2, 0, 7], [0, 0, 8]]
    bonds = [{'i': 0, 'j': 1}, {'i': 0, 'j': 2}]
    policy = BackendOptions().admission
    positions = np.vstack((slab.cart_coords, initial))
    assert review_endpoint(slab, initial, symbols, positions, bonds, policy)['passed']
    # H switches N -> O in the last frame; no persistent trajectory event exists.
    transferred = positions.copy()
    transferred[-1] = [1.2, 0, 8]
    review = review_endpoint(slab, initial, symbols, transferred, bonds, policy)
    assert 'molecular_connectivity_changed' in review['findings']
    # A nearby H cannot stand in for a required N/O anchor.
    distant = positions.copy()
    distant[1:3, 2] += 3
    distant[-1] = [0, 0, 6.5]
    strict = {**policy, 'contact_mode': 'anchors', 'anchor_elements': ['N', 'O'], 'contact_radius_ratio': 1.2}
    assert 'required_surface_contact_missing' in review_endpoint(slab, initial, symbols, distant, bonds, strict)['findings']
    moved = positions.copy()
    moved[0, 0] += .01
    assert 'fixed_layer_moved' in review_endpoint(slab, initial, symbols, moved, bonds, policy)['findings']
    weak = positions.copy()
    weak[1:, 2] += .5
    assert review_endpoint(slab, initial, symbols, weak, bonds, policy)['passed']


def test_shortlist_keeps_model_winners_and_high_energy_geometric_exploration():
    from adsorption_support.tests.test_selection_groups import feature, row
    rows = [dict(row(i, energy=float(i)), coords=[[0, 0, 2]]) for i in range(5)]
    features = [feature(i * .2) for i in range(5)]
    tables = [[{'candidate_id': r['candidate_id'], 'energy_eV': r['energy_eV'], 'status': 'evaluated'} for r in rows],
              [{'candidate_id': r['candidate_id'], 'energy_eV': -r['energy_eV'], 'status': 'evaluated'} for r in rows]]
    chosen, agreement = shortlist(rows, features, tables, 3)
    assert {0, 4} <= {r['candidate_id'] for r in chosen}
    assert len(chosen) == 3 and not agreement['calibrated_uncertainty']
    changed = deepcopy(rows)
    for r in changed:
        r['binding_mode'] = 'arbitrary_generation_label'
    assert [r['candidate_id'] for r in shortlist(changed, features, tables, 3)[0]] == [r['candidate_id'] for r in chosen]


def test_secondary_pool_reaches_a_distinct_geometry_outside_the_primary_prefix():
    from adsorption_support.staged_screening import _secondary_pool
    from adsorption_support.tests.test_selection_groups import row
    rows = [row(i, float(i)) for i in range(12)]
    rows[-1]["geometry_summary"]["side"] = "bottom"
    result = _secondary_pool(rows, 6, [3], None)
    ids = [r["candidate_id"] for r in result]
    assert len(set(ids)) == len(ids) == 6
    assert ids[0] == 3 and 0 in ids and 11 in ids
    assert _secondary_pool(rows[::-1], 6, [3], None) == result


def test_secondary_winner_outside_initial_descriptors_can_use_a_slot_without_growing_pool():
    from adsorption_support.staged_screening import _secondary_pool, _reviewed_ids
    from adsorption_support.tests.test_selection_groups import row
    rows = [row(i, float(i)) for i in range(5)]
    rows[-1]["energy_eV"] = None
    initial = [0, 1, 2, 3]
    channels = []
    review = _secondary_pool(rows, 2, [], None, descriptor_ids=initial, channels=channels)
    assert [r["candidate_id"] for r in review] == [0, 4]
    assert channels[1]["channel"] == "outside_geometry"
    tables = [[dict(rows[0], status="evaluated")],
              [dict(rows[4], status="evaluated", energy_eV=-1.), dict(rows[3], status="failed")]]
    assert _reviewed_ids(initial, [2], tables, 3) == [0, 4, 2]
    assert _reviewed_ids(initial, [2], tables, 1) == [0]


@pytest.mark.usefixtures("requires_real_soap")
def test_staged_review_reaches_outside_descriptors_but_caps_selected_soap(tmp_path):
    result = geometric_run(tmp_path / "source")
    config = {**settings(), "relaxation_budget": 2, "descriptor_budget": 2,
              "models": [*settings()["models"], {"kind": "mace", "path": "different-model"}]}
    record = refine_result(result["output"], config, calculator_factory=stable_model)
    assert record["status"] == "completed", record.get("error")
    audit = record["secondary_pool"]
    assert audit["eligible_geometries"] > 2
    assert audit["outside_ids"] and len(audit["ordered_candidate_ids"]) <= 6
    assert set(audit["outside_ids"]).isdisjoint(audit["initial_descriptor_ids"])
    assert len(audit["final_descriptor_ids"]) <= 2
    assert any(r["status"] == "evaluated" and r["candidate_id"] in audit["outside_ids"]
               for r in audit["review_tables"][0])


def test_energy_first_only_for_admitted_unrestricted_endpoints():
    from adsorption_support.geometry import SamplingOptions
    from adsorption_support.staged_screening import _global_endpoint_search
    from adsorption_support.selection_groups import search_plan
    from adsorption_support.tests.test_selection_groups import row, feature
    admission = BackendOptions().admission
    assert _global_endpoint_search(SamplingOptions(), admission)
    assert not _global_endpoint_search(SamplingOptions(), {**admission, "contact_mode": "anchors"})
    for change in ({"required_anchor_indices": (1,)}, {"selected_site_ids": ("site",)},
                   {"binding_kinds": ("single",)}, {"surface_region_indices": (2,)}):
        assert not _global_endpoint_search(SamplingOptions(**change), admission)
    rows = [dict(row(1, 0.), status="evaluated", contact_status="contact_preserved"),
            dict(row(2, -2.), status="evaluated", contact_status="contact_lost")]
    features = [feature(0), feature(.5)]
    assert search_plan(rows, features, 1, 0.)["indices"] == [0]
    assert search_plan(rows, features, 1, 0., prefer_target_contacts=False)["indices"] == [1]
    tables = [[{"candidate_id": 1, "energy_eV": 0., "status": "evaluated"},
               {"candidate_id": 2, "energy_eV": -2., "status": "evaluated"}]]
    plan = search_plan(rows, features, 1, 0., model_tables=tables*2, prefer_target_contacts=False)
    assert plan["indices"] == [1]


def test_admission_config_validation_and_staged_controls():
    from adsorption_support.workflow import screening_plan_text
    from adsorption_support.workflow_controls import fields, from_values
    config = settings()
    assert from_values(fields(config, enabled=True))['model_mode'] == 'screen_relax'
    assert '代表预优化' in screening_plan_text({'backend': config})
    with pytest.raises(ValueError, match='anchor_elements'):
        BackendOptions.from_dict({'admission': {'contact_mode': 'anchors'}})
    with pytest.raises(ValueError, match='有限正数'):
        BackendOptions.from_dict({'admission': {'contact_radius_ratio': float('nan')}})


@pytest.mark.usefixtures("requires_real_soap")
def test_secondary_model_failure_is_partial_evidence_and_does_not_remove_valid_primary_endpoints(tmp_path):
    result = geometric_run(tmp_path / 'source')
    config = settings()
    config['models'] = [*config['models'], {**config['models'][0], 'name': 'unavailable'}]
    @contextmanager
    def factory(model):
        if model.get('name') == 'unavailable':
            raise ValueError('independent model cannot load')
        with stable_model(model) as calculator:
            yield calculator
    record = refine_result(result['output'], config, calculator_factory=factory)
    assert record['status'] == 'completed_with_errors', record.get('error')
    assert record['recommended']
    assert record['model_agreement']['status'] == 'partial'
    tables = json.loads((Path(result['output']) / record['endpoint_scores']).read_text(encoding="utf-8"))
    assert all(r['status'] == 'failed' for r in tables[1])


@pytest.mark.usefixtures("requires_real_soap")
def test_endpoint_force_evidence_survives_catalog_and_independent_export(tmp_path):
    result = geometric_run(tmp_path / 'source')
    config = settings()
    config['models'] = [*config['models'], {'kind': 'mace', 'path': 'independent-injected-model'}]
    config['relaxation']['identity_guard'] = True
    record = refine_result(result['output'], config, calculator_factory=stable_model)
    assert record['status'] == 'completed', record.get('error')
    assert record['recommended']
    assert all(item['secondary_force_evidence'] and not item['qualification']['DFT_validated']
               for item in record['recommended'])
    catalog, rows, _ = load_run(result['output'])
    recommended = view_rows(rows, 'recommended', active=catalog['active_refinement'])
    assert all(row['secondary_force_evidence'][0]['active_max_eV_per_angstrom'] == 0. for row in recommended)
    exported = export_selected(result['output'], recommended, tmp_path/'export')
    _, copied, _ = load_run(exported['output'])
    assert [row['secondary_force_evidence'] for row in copied] == [row['secondary_force_evidence'] for row in recommended]


@pytest.mark.usefixtures("requires_real_soap")
def test_stopping_new_round_preserves_previous_active_recommendations(tmp_path):
    result = geometric_run(tmp_path / 'source')
    complete = refine_result(result['output'], settings(), calculator_factory=stable_model)
    metadata_path = Path(result['output']) / 'metadata.json'
    old_active = json.loads(metadata_path.read_text(encoding="utf-8"))['backend_refinement']
    cancel = threading.Event()
    cancel.set()
    stopped = refine_result(result['output'], settings(), cancel_event=cancel, calculator_factory=stable_model)
    assert stopped['status'] == 'cancelled'
    assert json.loads(metadata_path.read_text(encoding="utf-8"))['backend_refinement'] == old_active
    assert complete['status'] == 'completed'


def test_actual_contact_roles_prevent_collapsing_distinct_binding_motifs():
    from adsorption_support.selection_groups import grouped_plan
    from adsorption_support.tests.test_selection_groups import feature, row
    a, b = row(1), row(2, .01)
    a['geometry_summary']['contact_signature'] = [[0, 'Ag']]
    b['geometry_summary']['contact_signature'] = [[1, 'Ag']]
    plan = grouped_plan([a, b], [feature(0), feature(0)], 20, 0)
    assert plan['group_count'] == 2
    assert '原子角色' in plan['selection_details'][0]['selection_explanation']


@pytest.mark.usefixtures("requires_real_soap")
def test_terminal_resume_command_uses_callback_and_keeps_checked_state(tmp_path):
    from adsorption_support.terminal_results import ResultBrowser
    result, partial = stopped_run(tmp_path)
    messages = []
    def callback(output, source):
        return resume_result(output, source, calculator_factory=stable_model)
    browser = ResultBrowser(result['output'], write=messages.append, resume_callback=callback)
    browser.command('resume')
    assert any('分阶段续接：已完成' in m for m in messages)
    catalog, _, _ = load_run(result['output'])
    assert catalog['active_refinement'] == Path(partial['manifest']).parent.name
