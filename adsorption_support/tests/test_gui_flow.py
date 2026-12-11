"""Pre-run review, explicit trials and targeted recovery without native Tk."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from adsorption_support.gui import (
    AdsorptionApp, generation_summary, small_trial_config, zero_result_recovery,
)


def config():
    return {
        "poscar": "/surface/POSCAR", "adsorbate": "name:CO2", "output": "/output",
        "repeat": (2, 2, 1), "offline": True, "seed": 91,
        "options": {
            "pipeline": "periodic_contact_v3", "surface_side": "bottom",
            "surface_region_indices": (8, 9), "surface_region_rule": "any",
            "anchors": "2,3", "required_anchor_indices": (2, 3),
            "binding_kinds": ("cross_center",), "distance_scales": (0.85, 1, 1.15),
            "conformers": 12, "budget_per_stratum": 24, "max_candidates": 200000,
            "off_symmetry": 2, "free_orientations": 4,
        },
    }


def test_summary_explains_side_region_contacts_and_budget_without_promising_files():
    text = generation_summary(config(), identity={"formula": "CO2"}, counts={"sites": 54, "conformers": 3})
    assert "下表面" in text and "8,9" in text and "至少一个配位中心" in text
    assert "双齿跨两个中心" in text and "CO2" in text
    assert "54" in text and "内部构象 3" in text and "共 3 层" in text
    assert "原子间距离" in text and "非法向高度" in text
    assert "总起点预算上限 200000" in text and "不能预先保证" in text


def test_trial_is_explicit_bounded_and_preserves_region_and_chemical_choices():
    full = config()
    before = deepcopy(full)
    trial = small_trial_config(full)
    assert full == before
    assert trial["options"]["conformers"] == 2
    assert trial["options"]["budget_per_stratum"] == 2
    assert trial["options"]["max_candidates"] == 100
    for name in ("surface_region_indices", "surface_region_rule", "anchors",
                 "required_anchor_indices", "binding_kinds", "distance_scales"):
        assert trial["options"][name] == full["options"][name]
    trial["options"]["conformers"] = 1
    assert full["options"]["conformers"] == 12


def test_trial_never_increases_smaller_user_budgets():
    full = config()
    full["options"].update(conformers=1, budget_per_stratum=1, max_candidates=25,
                           off_symmetry=0, free_orientations=0)
    assert small_trial_config(full) == full


def test_trial_start_passes_actual_snapshot_and_original_settings_separately():
    full = config()
    snapshot = {"task_name": "CO2研究", **full["options"]}
    calls = []
    summary = []
    app = SimpleNamespace(
        running=False, _selection_busy=False, _closing=False, resolver_callback=None,
        collect_config=lambda: full, _settings_snapshot=lambda: snapshot,
        summary_text=SimpleNamespace(set=summary.append),
        _begin_task=lambda actual, **kwargs: calls.append((actual, kwargs)),
    )
    AdsorptionApp.start_small_trial(app)
    actual, kwargs = calls[0]
    assert actual["options"]["max_candidates"] == 100
    assert kwargs["submitted_settings"]["conformers"] == 2
    assert kwargs["submitted_settings"]["max_candidates"] == 100
    assert kwargs["trial_full_settings"]["max_candidates"] == 200000
    assert snapshot["conformers"] == 12
    assert "小规模试跑" in kwargs["submitted_settings"]["task_name"]
    assert "完整设置保留" in summary[0]


@pytest.mark.parametrize(("stats", "message", "expected"), [
    ({"periodic_collision": 80, "collision": 30}, "", "repeat"),
    ({"collision": 90, "periodic_collision": 1}, "", "distance_scales"),
    ({"below_surface": 15}, "", "distance_scales"),
    ({}, "指定选区未生成起点", "surface_region_indices"),
    ({}, "total budget below number of strata", "surface_region_indices"),
    ({}, "严重周期副本重叠", "repeat"),
    ({"invalid": "bad"}, "", "surface_region_indices"),
])
def test_zero_result_chooses_relevant_next_setting(stats, message, expected):
    target, explanation = zero_result_recovery(stats, message)
    assert target == expected
    assert explanation


def test_zero_result_actions_are_hidden_again_for_success():
    actions = []
    texts = []
    button = {}
    app = SimpleNamespace(
        recovery_bar=SimpleNamespace(grid=lambda: actions.append("show"), grid_remove=lambda: actions.append("hide")),
        recovery_text=SimpleNamespace(set=texts.append),
        recovery_button=SimpleNamespace(configure=button.update),
        return_to_generation_setting=actions.append,
    )
    AdsorptionApp._show_recovery_actions(app, {"status": "no_valid_candidates", "periodic_collision": 12})
    assert "12" in texts[0]
    assert button["text"] == "检查面内扩胞"
    button["command"]()
    AdsorptionApp._show_recovery_actions(app, {}, "输出目录无法写入", field="output")
    assert texts[-1] == "输出目录无法写入"
    assert button["text"] == "更改输出目录"
    button["command"]()
    AdsorptionApp._show_recovery_actions(app, {"status": "completed"})
    assert actions == ["show", "repeat", "show", "output", "hide"]


def test_return_to_relevant_tab_keeps_other_values_untouched():
    selected = []
    app = SimpleNamespace(
        running=False, _closing=False, basic_tab="basic", enumeration_tab="sampling",
        notebook=SimpleNamespace(select=selected.append), _entries={},
        status=SimpleNamespace(set=lambda _text: None),
    )
    AdsorptionApp.return_to_generation_setting(app, "distance_scales")
    AdsorptionApp.return_to_generation_setting(app, "surface_region_indices")
    assert selected == ["sampling", "basic"]
