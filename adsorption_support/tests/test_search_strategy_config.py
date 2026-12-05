"""The opt-in search strategy survives every public, headless configuration path."""

from copy import deepcopy
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from adsorption_support.geometry import SEARCH_STRATEGIES, SamplingOptions, resolve_search_strategy
from adsorption_support.task_store import cli_argv
from adsorption_support.terminal_ui import TerminalApp
from adsorption_support.workflow import PRESET_VERSION, recommended_settings, workflow_text


@pytest.fixture
def program():
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("search_strategy_program", root / "adsorption-C.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_old_and_new_partial_configs_keep_the_stable_scientific_defaults():
    options = SamplingOptions.from_dict({"conformers": 1})
    assert options.search_strategy == "stratified"
    assert options.distance_policy == "auto" and options.distance_scales == (.85, 1., 1.15)
    assert options.pipeline == "periodic_contact_v3"
    assert SamplingOptions("periodic_contact_v3", 3).conformers == 3
    assert asdict(options)["search_strategy"] == "stratified"


@pytest.mark.parametrize("strategy", SEARCH_STRATEGIES)
@pytest.mark.parametrize("chinese", [False, True])
def test_known_strategy_names_and_labels_have_one_canonical_value(strategy, chinese):
    value = SEARCH_STRATEGIES[strategy] if chinese else strategy
    saved = {"search_strategy": value}
    assert SamplingOptions.from_dict(saved).search_strategy == strategy
    assert saved == {"search_strategy": value}


@pytest.mark.parametrize("value", [None, True, 0, [], {}, "", "random", "Adaptive"])
def test_explicit_invalid_strategy_never_becomes_a_default(value):
    with pytest.raises(ValueError, match="search_strategy"):
        SamplingOptions.from_dict({"search_strategy": value})
    with pytest.raises(ValueError, match="search_strategy"):
        cli_argv({"options": {"search_strategy": value}})


def test_legacy_grid_cannot_silently_run_the_adaptive_strategy():
    values = {"pipeline": "legacy_grid_v2", "search_strategy": "adaptive"}
    with pytest.raises(ValueError, match="legacy_grid_v2.*adaptive"):
        SamplingOptions.from_dict(values)
    with pytest.raises(ValueError, match="legacy_grid_v2.*adaptive"):
        cli_argv({"options": values})
    assert SamplingOptions.from_dict({"pipeline": "legacy_grid_v2"}).search_strategy == "stratified"


@pytest.mark.parametrize("strategy", SEARCH_STRATEGIES)
@pytest.mark.parametrize("nested", [False, True])
def test_cli_replay_restores_flat_chinese_and_nested_machine_settings(program, strategy, nested):
    options = {"search_strategy": strategy if nested else SEARCH_STRATEGIES[strategy]}
    saved = {"options": options} if nested else options
    before = deepcopy(saved)
    argv = cli_argv(saved)
    assert argv[argv.index("--search-strategy") + 1] == strategy
    replay = program.cli_settings(program.parser().parse_args(argv[2:]))
    assert replay["options"]["search_strategy"] == strategy
    assert saved == before


def test_cli_default_is_explicit_and_nested_values_keep_precedence(program):
    saved = program.cli_settings(program.parser().parse_args(["--cli", "smiles:O"]))
    assert saved["options"]["search_strategy"] == "stratified"
    argv = cli_argv({"options": {"conformers": 1}})
    assert argv[argv.index("--search-strategy") + 1] == "stratified"
    assert resolve_search_strategy({"search_strategy": "adaptive", "options": {"search_strategy": "stratified"}}) == "stratified"
    with pytest.raises(SystemExit):
        program.parser().parse_args(["--search-strategy", "not-a-strategy"])


@pytest.mark.parametrize("strategy", [None, "adaptive", SEARCH_STRATEGIES["adaptive"]])
@pytest.mark.parametrize("nested", [False, True])
def test_terminal_reopen_uses_recorded_strategy_and_resets_missing_old_field(strategy, nested):
    app = SimpleNamespace(config={"poscar": "current/POSCAR", "height": 2., "seed": 7,
                                  "repeat": [1, 1, 1], "offline": True, "make_plot": False,
                                  "options": asdict(SamplingOptions(search_strategy="adaptive"))})
    options = {"conformers": 1}
    if strategy is not None:
        options["search_strategy"] = strategy
    saved = {"options": options} if nested else options
    before = deepcopy(saved)
    TerminalApp.adopt(app, saved)
    assert app.config["options"]["search_strategy"] == ("stratified" if strategy is None else "adaptive")
    assert saved == before


def test_invalid_strategy_reopen_preserves_the_active_terminal_task():
    app = SimpleNamespace(config={"poscar": "user/POSCAR", "options": asdict(SamplingOptions())})
    before = deepcopy(app.config)
    with pytest.raises(ValueError, match="legacy_grid_v2.*adaptive"):
        TerminalApp.adopt(app, {"poscar": "other/POSCAR", "options": {
            "pipeline": "legacy_grid_v2", "search_strategy": "adaptive"}})
    assert app.config == before


def _terminal(program, tmp_path, *, pipeline="periodic_contact_v3", strategy="stratified", answers=()):
    initial = program.cli_settings(program.parser().parse_args([
        "--tui", "--pipeline", pipeline, "--search-strategy", strategy]))
    answers = iter(answers)
    prompts = []

    def read(prompt):
        prompts.append(prompt)
        return next(answers)

    app = TerminalApp(lambda **_: None, lambda *_, **__: None, lambda _: "", initial,
                      store_path=tmp_path / "tasks.json", read=read, write=lambda _: None)
    return app, prompts


def test_terminal_draft_roundtrip_keeps_the_opt_in_strategy(program, tmp_path):
    app, _ = _terminal(program, tmp_path, strategy="adaptive")
    try:
        app.save_draft()
        saved = json.loads(app.draft_path.read_text(encoding="utf-8"))["settings"]
        app.config["options"]["search_strategy"] = "stratified"
        app.adopt(saved)
        assert app.config["options"]["search_strategy"] == "adaptive"
    finally:
        app._temporary.cleanup()


@pytest.mark.parametrize("advanced,count", [("n", 7), ("y", 18)])
def test_old_terminal_advanced_answer_sequences_do_not_gain_a_required_prompt(program, tmp_path, advanced, count):
    app, prompts = _terminal(program, tmp_path, answers=[""] * 6 + [advanced] + [""] * (count - 7))
    try:
        app.sampling_step()
        assert len(prompts) == count
        assert app.config["options"]["search_strategy"] == "stratified"
    finally:
        app._temporary.cleanup()


def test_terminal_strategy_is_an_optional_branch_in_existing_advanced_parameters(program, tmp_path):
    app, prompts = _terminal(program, tmp_path, answers=[""] * 6 + ["s", "2"])
    try:
        app.sampling_step()
        assert app.config["options"]["search_strategy"] == "adaptive"
        assert len(prompts) == 8
    finally:
        app._temporary.cleanup()


def test_terminal_legacy_pipeline_is_preserved_and_invalid_opt_in_is_rejected(program, tmp_path):
    app, _ = _terminal(program, tmp_path, pipeline="legacy_grid_v2", answers=[""] * 6 + ["s", "2"])
    try:
        assert app.config["options"]["pipeline"] == "legacy_grid_v2"
        with pytest.raises(ValueError, match="legacy_grid_v2.*adaptive"):
            app.sampling_step()
        assert app.config["options"]["search_strategy"] == "stratified"
        app.adopt({"options": {"pipeline": "legacy_grid_v2"}})
        assert app.config["options"]["pipeline"] == "legacy_grid_v2"
    finally:
        app._temporary.cleanup()


def test_workflow_notice_changes_only_for_explicit_adaptive_and_baseline_is_unchanged():
    stable = "周期几何 → CHON 匹配 → 严格去重 → SOAP/模型后处理：未启用 → 柔性扭转：未启用"
    assert workflow_text({}) == stable
    assert workflow_text({"options": {"search_strategy": "stratified"}}) == stable
    assert workflow_text({"options": {"search_strategy": "adaptive"}}) == stable + " → 渐进预算＋参考姿态/Sobol取向（实验）；不代表低能收敛"
    assert PRESET_VERSION == "balanced-offline-3.9.3"
    config = recommended_settings({"backend": None})
    assert config["options"]["search_strategy"] == "stratified"
    assert recommended_settings({"options": {"search_strategy": "adaptive"}, "backend": None})["options"]["search_strategy"] == "adaptive"
