"""New partial inputs, historical records and replay share distance semantics."""

from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from adsorption_support.contact_distances import POLICIES, resolve_distance_policy
from adsorption_support.geometry import SamplingOptions
from adsorption_support.task_store import cli_argv
from adsorption_support.terminal_ui import TerminalApp


@pytest.mark.parametrize("options,expected", [
    ({}, "auto"),
    ({"conformers": 1}, "auto"),
    ({"distance_scales": [1.]}, "legacy"),
    ({"distance_policy": "auto", "distance_scales": [1.]}, "auto"),
    ({"distance_policy": POLICIES["legacy"]}, "legacy"),
])
def test_partial_input_and_cli_replay_select_the_same_distance_policy(options, expected):
    before = deepcopy(options)
    assert SamplingOptions.from_dict(options).distance_policy == expected
    argv = cli_argv({"options": options})
    assert argv[argv.index("--distance-policy") + 1] == expected
    assert options == before


def test_history_context_is_explicit_and_does_not_replace_declared_new_policy():
    assert resolve_distance_policy({"conformers": 1}) == "auto"
    assert resolve_distance_policy({"conformers": 1}, historical=True) == "legacy"
    assert resolve_distance_policy({"options": {"distance_policy": "auto"}}, historical=True) == "auto"
    assert resolve_distance_policy({"distance_policy": "legacy", "options": {"distance_policy": "auto"}}) == "auto"


@pytest.mark.parametrize("value", [None, [], "invalid"])
def test_bad_explicit_policy_is_not_treated_as_a_missing_history_field(value):
    with pytest.raises(ValueError, match="distance_policy"):
        resolve_distance_policy({"distance_policy": value}, historical=True)


def terminal():
    return SimpleNamespace(config={"poscar": "current/POSCAR", "height": 2., "seed": 7,
                                  "repeat": [1, 1, 1], "offline": True, "make_plot": False,
                                  "options": asdict(SamplingOptions(distance_policy="auto", anchors="3"))})


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("policy", [None, "auto", POLICIES["legacy"]])
def test_terminal_adopts_both_flat_and_nested_sampling_records(nested, policy):
    saved = {"distance_scales": [1.], "conformers": 2, "anchors": "heavy"}
    if policy is not None:
        saved["distance_policy"] = policy
    settings = {"poscar": "saved/POSCAR", **({"options": saved} if nested else saved)}
    before = deepcopy(settings)
    app = terminal()
    TerminalApp.adopt(app, settings)
    assert app.config["poscar"] == "saved/POSCAR"
    assert app.config["options"]["distance_policy"] == ("auto" if policy == "auto" else "legacy")
    assert app.config["options"]["distance_scales"] == (1.,)
    assert app.config["options"]["conformers"] == 2
    assert app.config["options"]["anchors"] == "heavy"
    assert settings == before


def test_flat_desktop_history_values_are_usable_without_importing_gui():
    settings = {"poscar": "saved/POSCAR", "height": "2.5", "seed": "19", "repeat": "2, 3, 1",
                "distance_policy": POLICIES["legacy"], "distance_scales": "1.0", "conformers": "2",
                "pipeline": "周期接触与分层采样 v3", "surface_side": "下表面",
                "geometry_mode": "自动检查真空表面", "chemistry_policy": "CHON 完整分子化学分析",
                "surface_region_rule": "全部中心都在选区内", "binding_kinds": "single free",
                "azimuths": "0, 90", "tilts": "0, 45", "rolls": "0", "heights": "",
                "molecular_charge": "", "molecular_multiplicity": ""}
    app = terminal()
    TerminalApp.adopt(app, settings)
    options = app.config["options"]
    assert options["distance_policy"] == "legacy" and options["distance_scales"] == (1.,)
    assert options["surface_side"] == "bottom" and options["surface_region_rule"] == "all"
    assert options["chemistry_policy"] == "chon" and options["geometry_mode"] == "slab"
    assert options["heights"] == (2.5,)
    assert options["molecular_charge"] is None and options["molecular_multiplicity"] is None
    assert app.config["seed"] == 19 and app.config["repeat"] == [2, 3, 1]


def test_terminal_history_without_any_policy_or_scales_does_not_inherit_current_auto():
    app = terminal()
    TerminalApp.adopt(app, {"poscar": "old/POSCAR", "options": {"conformers": 1}})
    assert app.config["options"]["distance_policy"] == "legacy"


def test_nested_sampling_options_keep_precedence_over_flat_snapshot_fields():
    app = terminal()
    TerminalApp.adopt(app, {"distance_policy": "legacy", "distance_scales": [1.],
                            "options": {"distance_policy": "auto", "distance_scales": [.9, 1.1]}})
    assert app.config["options"]["distance_policy"] == "auto"
    assert app.config["options"]["distance_scales"] == (.9, 1.1)
