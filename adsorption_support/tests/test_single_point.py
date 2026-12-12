"""All accepted candidates are scored; the selected originals stay byte exact."""

from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import threading

from ase.calculators.calculator import Calculator, all_changes
import numpy as np
import pytest

from adsorption_support.refinement import refine_result
from adsorption_support.backend_config import BackendOptions
from adsorption_support.result_catalog import screening_summary, view_rows
from adsorption_support.result_selection import export_selected, load_run
from adsorption_support.single_point import descriptor_ids, recommendation_plan
from adsorption_support.single_point import reselect_result


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def requires_real_soap():
    # Injecting an energy calculator does not inject a SOAP implementation.
    pytest.importorskip("dscribe", reason="真实 SOAP 集成测试需要 requirements-backend.txt")


@pytest.fixture(autouse=True)
def independent_mechanics_routing(monkeypatch):
    # These tests intentionally reuse nonphysical injected scores with no
    # checkpoint. Applicability itself is exercised in test_model_routing.
    from adsorption_support import model_routing
    original = model_routing.route_options
    def route(run, settings, **kwargs):
        if settings.models and all(m['path'] in {'test-injection', 'different-model'} for m in settings.models):
            kwargs['injected'] = True
        return original(run, settings, **kwargs)
    monkeypatch.setattr(model_routing, 'route_options', route)


class CoordinateScore(Calculator):
    implemented_properties = ['energy', 'forces']
    model_info = {'name': 'nonphysical-coordinate-test', 'qualified': False}

    def calculate(self, atoms=None, properties=('energy',), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        # Independent mechanics probe, not a chemical scoring reference.
        weights = np.arange(1, len(self.atoms) + 1)[:, None]
        assert 2 in self.atoms.get_tags()
        self.results = {'energy': float((self.atoms.positions * weights).sum()),
                        'forces': np.full((len(self.atoms), 3), -1.)}


@contextmanager
def model_factory(config):
    yield CoordinateScore()


def geometric_run(tmp_path):
    spec = importlib.util.spec_from_file_location('single_point_program', ROOT / 'adsorption-C.py')
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    return program.generate(ROOT / 'adsorption_support/examples/POSCAR_Cu111', 'name:CO', tmp_path,
        offline=True, make_plot=False, site_types=['ontop'],
        options={'conformers': 1, 'off_symmetry': 0, 'free_orientations': 0,
                 'max_denticity': 1, 'binding_kinds': ['single'], 'distance_scales': [1.],
                 'azimuths': [0, 90], 'tilts': [0, 45], 'rolls': [0], 'budget_per_stratum': 4},
        backend={'site_backends': ['native'], 'postprocess': False})


def options():
    return {'site_backends': ['native'], 'model_mode': 'single_point', 'selection_budget': 2,
            'relaxation_budget': 1, 'descriptor_budget': 2,
            'models': [{'kind': 'mace', 'path': 'test-injection'}],
            'grouping': {'energy_window_eV': 1000.}}


def test_scores_full_pool_beyond_descriptor_cap_and_exports_exact_sources(tmp_path):
    pytest.importorskip('dscribe')
    result = geometric_run(tmp_path / 'source')
    files = [Path(path) for path in result['files']]
    assert len(files) > 2
    before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    log = []
    record = refine_result(result['output'], options(), log=log.append, calculator_factory=model_factory)
    assert record['status'] == 'completed', record.get('error')
    assert record['counts']['model_single_point_successes'] == len(files)
    assert record['counts']['descriptor_candidates'] == 2
    assert record['counts']['model_relaxation_attempts'] == 0
    assert record['counts']['model_energy_force_evaluations'] == len(files)
    assert record['screening_basis'] == 'ML_single_point_and_SOAP_diversity'
    assert not record['coordinates_changed']
    assert not list(Path(result['output']).glob('refinement_*/pre_relaxed'))
    minimum = min(row['energy_eV'] for row in record['candidates'])
    assert record['recommended'][0]['primary_model_energy_eV'] == minimum
    directory = Path(record['manifest']).parent
    for row in record['recommended']:
        assert (directory / row['file']).read_bytes() == (Path(result['output']) / row['source_file']).read_bytes()
        assert row['state'] == 'original_scored' and row['numerical_converged'] is None
    assert before == {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    catalog, rows, _ = load_run(result['output'])
    assert not catalog.get('catalog_warnings')
    assert len(view_rows(rows, 'endpoints')) == 0
    recommended = view_rows(rows, 'recommended', active=catalog['active_refinement'])
    assert len(recommended) == 2
    assert [str(row['candidate_id']) for row in recommended] == [str(row['candidate_id']) for row in record['recommended']]
    assert all(row['model_status'] == 'single_point_evaluated' for row in recommended)
    assert '单点' in '\n'.join(screening_summary(catalog, rows))
    exported = export_selected(result['output'], recommended, tmp_path / 'bundle', layout='directories')
    copied, exported_rows, _ = load_run(exported['output'])
    assert len(exported_rows) == 2 and not copied.get('catalog_warnings')
    assert all(row['model_mode'] == 'single_point' for row in exported_rows)
    assert all(row['model_mode'] == 'single_point' for row in view_rows(exported_rows, 'all'))
    assert 'ML 单点进度' in '\n'.join(log)


def test_cancel_preserves_partial_score_ledger_and_originals(tmp_path):
    result = geometric_run(tmp_path / 'source')
    cancel = threading.Event()
    @contextmanager
    def factory(config):
        class Cancelling(CoordinateScore):
            def calculate(self, *args, **kwargs):
                super().calculate(*args, **kwargs)
                cancel.set()
        yield Cancelling()
    record = refine_result(result['output'], options(), cancel_event=cancel, calculator_factory=factory)
    assert record['status'] == 'cancelled'
    assert record['counts']['model_single_point_successes'] == 1
    assert not record['recommended']
    saved = Path(record['manifest']).parent / record['score_ledger']
    assert len(saved.read_text(encoding="utf-8").splitlines()) == 1
    assert all(Path(path).is_file() for path in result['files'])


def test_failed_model_scores_return_explicit_geometry_fallback(tmp_path):
    result = geometric_run(tmp_path / 'source')
    @contextmanager
    def factory(config):
        class Failing(CoordinateScore):
            def calculate(self, *args, **kwargs):
                raise ValueError('intentional failure')
        yield Failing()
    record = refine_result(result['output'], options(), calculator_factory=factory)
    assert record['status'] == 'completed_with_errors' and record['recommended']
    assert all(row['primary_model_energy_eV'] is None and row['prediction_status'] == 'failed' for row in record['recommended'])
    assert record['counts']['model_single_point_failures'] == len(result['files'])
    assert record['counts']['model_energy_force_evaluations'] == 0


@pytest.mark.usefixtures("requires_real_soap")
def test_round_specific_energies_do_not_mix(tmp_path):
    result = geometric_run(tmp_path / 'source')
    first = refine_result(result['output'], options(), calculator_factory=model_factory)
    @contextmanager
    def offset_factory(config):
        class Offset(CoordinateScore):
            def calculate(self, *args, **kwargs):
                super().calculate(*args, **kwargs)
                self.results['energy'] += 100
        yield Offset()
    second = refine_result(result['output'], options(), calculator_factory=offset_factory)
    assert first['status'] == second['status'] == 'completed'
    catalog, rows, _ = load_run(result['output'])
    older = view_rows(rows, 'recommended', refinement=Path(first['manifest']).parent.name,
                      active=catalog['active_refinement'])
    newer = view_rows(rows, 'recommended', active=catalog['active_refinement'])
    assert len(older) == len(newer) == 2
    before = {str(row['candidate_id']): row['model_energy_eV'] for row in older}
    for row in newer:
        assert row['model_energy_eV'] == pytest.approx(before[str(row['candidate_id'])] + 100)


@pytest.mark.usefixtures("requires_real_soap")
def test_secondary_failure_is_recorded_without_mislabeling_primary_scores(tmp_path):
    result = geometric_run(tmp_path / 'source')
    settings = options()
    settings['models'] *= 2
    calls = []
    @contextmanager
    def factory(config):
        calls.append(config)
        class Failing(CoordinateScore):
            def calculate(self, *args, **kwargs):
                raise ValueError('secondary intentionally failed')
        yield CoordinateScore() if len(calls) == 1 else Failing()
    record = refine_result(result['output'], settings, calculator_factory=factory)
    assert record['status'] == 'completed_with_errors'
    assert len(record['recommended']) == 2
    assert record['counts']['model_single_point_failures'] == 0
    assert all(row['status'] == 'failed' for row in record['secondary_evaluations'][0]['evaluations'])


def test_single_point_mode_validation_and_current_default():
    assert BackendOptions.from_dict({}).model_mode == 'screen_relax'
    assert BackendOptions.from_dict({'model_mode': 'single_point', 'descriptor_budget': 20}).model_mode == 'single_point'
    with pytest.raises(ValueError, match='model_mode'):
        BackendOptions.from_dict({'model_mode': 'unknown'})


@pytest.mark.usefixtures("requires_real_soap")
def test_no_model_stays_geometry_only_even_with_single_point_mode(tmp_path):
    result = geometric_run(tmp_path / 'source')
    record = refine_result(result['output'], {**options(), 'models': []})
    assert record['status'] == 'completed'
    assert record['screening_basis'] == 'SOAP_geometry_diversity_only'
    catalog, rows, _ = load_run(result['output'])
    summary = '\n'.join(screening_summary(catalog, rows))
    assert 'ML 未启用' in summary
    assert '已计算单点' not in summary


@pytest.mark.parametrize("goal", ["training_data", "structure_search"])
def test_geometry_only_has_no_model_or_descriptor_claims(tmp_path, goal):
    result = geometric_run(tmp_path / "source")
    log = []
    record = refine_result(result["output"], {**options(), "models": [], "research_goal": goal,
                           "screening_strategy": "geometry"}, log=log.append)
    assert record["status"] == "completed", record.get("error")
    assert record["screening_basis"] == ("training_geometry_diversity" if goal == "training_data"
                                         else "geometry_diversity")
    assert record["counts"]["descriptor_candidates"] == 0 and record["descriptor_candidate_ids"] == []
    assert record["selection_pool_count"] == 2
    assert record["counts"]["model_energy_force_evaluations"] == 0
    catalog, rows, _ = load_run(result["output"])
    text = "\n".join(log + screening_summary(catalog, rows))
    assert "几何核对 " in text and "能量和力未知" in text
    assert not any(word in text for word in ("SOAP", "ML 单点", "正在加载", "组代表"))


def test_energy_not_generation_id_drives_minimum_with_diverse_coverage():
    rows = [{'candidate_id': i, 'binding_mode': 'single' if i < 4 else 'ring',
             'energy_eV': energy, 'status': 'evaluated', 'contact_class': 'a' if i < 4 else 'b'}
            for i, energy in ((1, 9.), (2, 8.), (3, -4.), (4, 1.), (5, 2.))]
    features = [{'vectors': np.array([[np.cos(i), np.sin(i)]]), 'labels': [('adsorbate', 'C')]}
                for i in range(len(rows))]
    assert 3 in descriptor_ids(rows, 2) and 4 in descriptor_ids(rows, 2)
    plan = recommendation_plan(rows, features, 3, .1)
    assert rows[plan['indices'][0]]['candidate_id'] == 3
    assert plan['indices'] == [2]
    assert plan['unfilled_slots'] == 2
    assert not plan['uncovered_classes']
    assert json.dumps(plan)


@pytest.mark.usefixtures("requires_real_soap")
def test_reselection_checks_all_source_hashes_and_never_loads_model(tmp_path, monkeypatch):
    result = geometric_run(tmp_path/'source')
    original = refine_result(result['output'], options(), calculator_factory=model_factory)
    source = Path(result['output'])
    before = {name: (source/name).read_bytes() for name in [Path(p).name for p in result['files']]}
    old_backend = Path(original['manifest']).read_bytes()
    def forbidden(*args, **kwargs):
        raise AssertionError('reselection must not instantiate an ML calculator')
    monkeypatch.setattr('adsorption_support.single_point.LocalModelCalculator', forbidden)
    record = reselect_result(source)
    assert record['status'] == 'completed', record.get('error')
    assert record['counts']['model_energy_force_evaluations'] == 0
    assert record['counts']['model_single_point_reused'] == len(result['files'])
    assert record['counts']['model_single_point_attempts'] == 0
    assert Path(original['manifest']).read_bytes() == old_backend
    assert all((source/name).read_bytes() == content for name,content in before.items())
    catalog, rows, _ = load_run(source)
    recommended = view_rows(rows, 'recommended', active=catalog['active_refinement'])
    assert recommended and all(row.get('selection_explanation') for row in recommended)
    groups = view_rows(rows, 'groups', active=catalog['active_refinement'])
    assert len(groups) == record['final_selection']['group_count']
    assert '复用既有' in '\n'.join(screening_summary(catalog,rows))
    from adsorption_support.terminal_results import ResultBrowser
    messages=[]
    browser=ResultBrowser(source, write=messages.append)
    browser.command('group '+recommended[0]['similarity_group_id'])
    assert browser.visible() and all(row['similarity_group_id']==recommended[0]['similarity_group_id'] for row in browser.visible())


@pytest.mark.usefixtures("requires_real_soap")
def test_reselection_refuses_changed_inputs_and_keeps_active_round(tmp_path):
    result = geometric_run(tmp_path/'source')
    old = refine_result(result['output'], options(), calculator_factory=model_factory)
    root = Path(result['output'])
    metadata = json.loads((root/'metadata.json').read_text(encoding="utf-8"))
    path = Path(result['files'][0])
    path.write_text(path.read_text(encoding="utf-8")+'\n', encoding="utf-8")
    record = reselect_result(root)
    assert record['status'] == 'failed' and '拒绝复用' in record['error']
    assert record['counts']['model_energy_force_evaluations'] == 0
    assert json.loads((root/'metadata.json').read_text(encoding="utf-8"))['backend_refinement'] == metadata['backend_refinement']
    assert Path(old['manifest']).is_file()


@pytest.mark.usefixtures("requires_real_soap")
def test_reselection_rejects_different_model_configuration(tmp_path):
    result = geometric_run(tmp_path/'source')
    refine_result(result['output'], options(), calculator_factory=model_factory)
    changed=options()
    changed['models']=[{'kind':'mace','path':'different-model'}]
    with pytest.raises(ValueError, match='模型配置已改变'):
        reselect_result(result['output'], changed)


@pytest.mark.usefixtures("requires_real_soap")
def test_reselection_rejects_ledger_coordinate_drift_without_replacing_active_round(tmp_path):
    result=geometric_run(tmp_path/'source')
    refine_result(result['output'],options(),calculator_factory=model_factory)
    root=Path(result['output'])
    metadata=json.loads((root/'metadata.json').read_text(encoding="utf-8"))
    ledger=root/'candidate_ledger.jsonl'
    records=[json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    candidate=next(row for row in records if row.get('file') and row.get('reason') is None)
    candidate['coords'][0][2]+=.2
    ledger.write_text(''.join(json.dumps(row)+'\n' for row in records), encoding="utf-8")
    record=reselect_result(root)
    assert record['status']=='failed' and '台账坐标' in record['error']
    assert json.loads((root/'metadata.json').read_text(encoding="utf-8"))['backend_refinement']==metadata['backend_refinement']
