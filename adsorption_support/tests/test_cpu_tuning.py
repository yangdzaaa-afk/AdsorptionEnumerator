"""CPU policy measures real work, chooses the knee and respects node load."""

import json
from types import SimpleNamespace

from ase import Atoms
from ase.calculators.calculator import Calculator as ASECalculator
from ase.calculators.mixing import SumCalculator
import numpy as np

from adsorption_support.cpu_tuning import cache_key, efficient_threads, probe_counts, tune
from adsorption_support.model_worker import clear_calculator_cache
from adsorption_support.models import LocalModelCalculator
from adsorption_support.runtime_budget import RuntimeBudget
from adsorption_support.tests.test_energy import HarmonicCalculator


def test_knee_chooses_fewer_cores_within_ten_percent_of_fastest():
    rows = [{"threads": n, "median_seconds": seconds} for n, seconds in
            ((1, 3.2), (2, 2.7), (4, 1.9), (8, 1.55), (10, 1.5))]
    assert efficient_threads(rows) == 8
    assert efficient_threads([{"threads": 1, "median_seconds": 1.},
                              {"threads": 8, "median_seconds": 1.05}]) == 1
    assert probe_counts(6) == [1, 2, 4, 6]


def test_node_load_reduces_cpu_cap_without_changing_memory(monkeypatch, tmp_path):
    budget = RuntimeBudget(20, cpu_max=10, directory=tmp_path)
    budget.cpu_pool = list(range(10))
    monkeypatch.setattr("adsorption_support.runtime_budget.os.cpu_count", lambda: 32)
    monkeypatch.setattr(budget, "snapshot", lambda: {"cpu_percent_one_core": 100.})
    monkeypatch.setattr("adsorption_support.runtime_budget.os.getloadavg", lambda: (2., 2., 2.), raising=False)
    assert budget.available_cpu_budget() == 10
    monkeypatch.setattr("adsorption_support.runtime_budget.os.getloadavg", lambda: (29., 29., 29.), raising=False)
    assert budget.available_cpu_budget() == 1
    assert budget.limit == 20 * 10**9


def test_probe_invalidates_caches_in_all_mixed_calculator_components():
    class Counting(HarmonicCalculator):
        def calculate(self, *args, **kwargs):
            self.calls = getattr(self, "calls", 0) + 1
            super().calculate(*args, **kwargs)
    first, second = Counting([[0, 0, 0]]), Counting([[0, 0, 0]])
    atoms = Atoms('H', positions=[[0, 0, 1]], calculator=SumCalculator([first, second]))
    for _ in range(3):
        clear_calculator_cache(atoms.calc)
        assert atoms.get_potential_energy() == 1.
    assert first.calls == second.calls == 3


def test_tuner_reuses_applicable_cache_and_short_tasks_skip_probes(tmp_path):
    request = {"action": "evaluate", "symbols": ['Cu', 'C', 'O'],
               "cell": np.eye(3).tolist(), "pbc": [True] * 3, "positions": [[0, 0, 0]] * 3}
    model = {"checkpoint_sha256": 'a' * 64, "head_or_task": 'omat_pbe', "dtype": 'float64'}
    responses = []
    calculator = SimpleNamespace(model_info=model, set_threads=responses.append,
                                 _request=lambda payload: responses.append(payload) or {'energy': 0., 'forces': []})
    budget = RuntimeBudget(20, directory=tmp_path)
    budget.available_cpu_budget = lambda: 4
    tune(calculator, request, budget)
    assert calculator.tuning['reason'] == 'small_work_budget_or_node_busy'
    assert responses == [1, request]
    directory = tmp_path / 'thread-tuning'
    directory.mkdir()
    cached = {'policy': 'login-adaptive-cpu-1', 'selected_threads': 8, 'tested_cap': 10}
    (directory / (cache_key(model, request) + '.json')).write_text(json.dumps(cached), encoding="utf-8")
    responses.clear()
    tune(calculator, request, budget)
    assert responses == [4, request]
    assert calculator.tuning['cache_hit'] and calculator.tuning['selected_threads'] == 8
    assert budget.selected_threads == 4


def test_real_work_probes_choose_knee_and_cache_it(tmp_path, monkeypatch):
    clock = [0.]
    monkeypatch.setattr('adsorption_support.cpu_tuning.time.monotonic', lambda: clock[0])
    model = {"checkpoint_sha256": 'b' * 64, "dtype": 'float64'}
    request = {"action": "evaluate", "symbols": ['Cu'], "cell": np.eye(3).tolist(),
               "pbc": [True] * 3, "positions": [[0, 0, 0]]}
    class Calculator:
        def __init__(self):
            self.model_info, self.calls, self.current_threads = model, 0, 1
            self.requests = []
        def set_threads(self, value):
            self.current_threads = value
        def _request(self, payload):
            self.requests.append(payload)
            self.calls += 1
            clock[0] += {1: 1., 2: .6, 4: .58}[self.current_threads]
            return {'energy': -1., 'forces': [[0., 0., 0.]]}
    budget = RuntimeBudget(20, directory=tmp_path)
    budget.expected_evaluations = 1000
    budget.available_cpu_budget = lambda: 4
    first = Calculator()
    tune(first, request, budget)
    assert first.tuning['selected_threads'] == first.current_threads == 2
    assert first.calls == 12 and all(row['recompute'] for row in first.requests)
    second = Calculator()
    tune(second, request, budget)
    assert second.current_threads == 2 and second.calls == 1
    assert second.tuning['cache_hit']


def test_cpu_probes_share_the_single_point_hard_budget(tmp_path):
    from adsorption_support.runtime_budget import ModelEvaluationBudget
    allowance = ModelEvaluationBudget(3)
    assert allowance.claim("primary")
    class Calculator:
        calls = 0
        current_threads = 1
        model_info = {"checkpoint_sha256": "c" * 64, "dtype": "float64"}
        single_point_evaluation_budget = allowance
        def set_threads(self, value):
            self.current_threads = value
        def _request(self, payload):
            self.calls += 1
            return {"energy": -1., "forces": [[0., 0., 0.]]}
    budget = RuntimeBudget(20, directory=tmp_path)
    budget.expected_evaluations = 1000
    budget.available_cpu_budget = lambda: 4
    calculator = Calculator()
    result = tune(calculator, {"action": "evaluate", "symbols": ["Cu"], "cell": np.eye(3).tolist(),
                              "pbc": [True]*3, "positions": [[0., 0., 0.]]}, budget)
    assert calculator.calls == allowance.used == 3
    assert allowance.channels == {"primary": 1, "cpu_tuning": 2}
    assert result["energy"] == -1.


def test_busy_node_restores_measured_optimal_without_reprobing(monkeypatch):
    clock = [100.]
    cap = [2]
    monkeypatch.setattr('adsorption_support.models.time.monotonic', lambda: clock[0])
    budget = SimpleNamespace(cpu_max=10, expected_evaluations=1000, selected_threads=8,
                             available_cpu_budget=lambda: cap[0], log=lambda text: None)
    monkeypatch.setattr('adsorption_support.models.current_budget', lambda: budget)
    calculator = LocalModelCalculator.__new__(LocalModelCalculator)
    ASECalculator.__init__(calculator)
    calculator.config, calculator.model_info = {'device': 'cpu'}, {}
    calculator.calls, calculator.current_threads = 0, 8
    calculator.last_thread_check, calculator.last_tuning_time = 0., 0.
    calculator.tuning = {'selected_threads': 8, 'tested_cap': 10}
    requests = []
    def request(payload):
        requests.append(payload['action'])
        return {'threads': payload['threads']} if payload['action'] == 'set_threads' else {'energy': -1., 'forces': [[0., 0., 0.]]}
    calculator._request = request
    atoms = Atoms('H', positions=[[0, 0, 0]])
    calculator.calculate(atoms)
    assert calculator.current_threads == budget.selected_threads == 2
    clock[0], cap[0] = 120., 10
    calculator.calculate(atoms)
    assert calculator.current_threads == budget.selected_threads == 8
    assert requests == ['set_threads', 'evaluate', 'set_threads', 'evaluate']


def test_initial_busy_node_can_reprobe_when_resources_recover(monkeypatch):
    monkeypatch.setattr('adsorption_support.models.time.monotonic', lambda: 200.)
    budget = SimpleNamespace(cpu_max=10, expected_evaluations=1000, selected_threads=1,
                             available_cpu_budget=lambda: 10, log=lambda text: None)
    monkeypatch.setattr('adsorption_support.models.current_budget', lambda: budget)
    calculator = LocalModelCalculator.__new__(LocalModelCalculator)
    ASECalculator.__init__(calculator)
    calculator.config, calculator.model_info = {'device': 'cpu'}, {}
    calculator.calls, calculator.current_threads = 20, 1
    calculator.last_thread_check, calculator.last_tuning_time = 0., 0.
    calculator.tuning = {'selected_threads': 1, 'tested_cap': 1}
    called = []
    def reprobe(instance, payload, active_budget):
        called.append(payload)
        instance.tuning = {'selected_threads': 8, 'tested_cap': 10}
        active_budget.selected_threads = 8
        return {'energy': -1., 'forces': [[0., 0., 0.]]}
    monkeypatch.setattr('adsorption_support.cpu_tuning.tune', reprobe)
    calculator.calculate(Atoms('H', positions=[[0, 0, 0]]))
    assert len(called) == 1 and calculator.tuning['selected_threads'] == 8
    assert calculator.model_info['cpu_tuning_history'] == [{'selected_threads': 1, 'tested_cap': 1}]
