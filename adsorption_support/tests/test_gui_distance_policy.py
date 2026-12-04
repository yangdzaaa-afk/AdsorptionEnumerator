"""Distance policy can be selected in Chinese and old settings retain legacy."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from adsorption_support.contact_distances import POLICIES
from adsorption_support.gui import AdsorptionApp, DEFAULTS, InputError, parse_settings
from adsorption_support.task_store import cli_argv


@pytest.mark.parametrize("policy", ["auto", "legacy"])
def test_chinese_distance_choice_parses_and_replays_as_machine_value(tmp_path, policy):
    source = tmp_path / "POSCAR"
    source.write_text("input existence is enough for settings validation", encoding="utf-8")
    values = {**DEFAULTS, "poscar": str(source), "adsorbate": "smiles:O",
              "output": str(tmp_path / "results"), "distance_policy": POLICIES[policy]}
    config = parse_settings(values)
    assert config["options"]["distance_policy"] == policy
    args = cli_argv(values)
    assert args[args.index("--distance-policy") + 1] == policy


def test_old_snapshot_selects_legacy_instead_of_leaving_new_ui_default():
    variable = Mock()
    app = SimpleNamespace(values={"distance_policy": variable}, site_values={}, binding_values={}, result=True)
    AdsorptionApp._apply_settings_values(app, {"distance_scales": [1.]})
    variable.set.assert_called_once_with(POLICIES["legacy"])
    variable.reset_mock()
    AdsorptionApp._apply_settings_values(app, {"distance_policy": "auto"})
    variable.set.assert_called_once_with(POLICIES["auto"])


def test_invalid_distance_policy_cannot_silently_use_another_rule(tmp_path):
    source = tmp_path / "POSCAR"
    source.touch()
    with pytest.raises(InputError, match="距离策略"):
        parse_settings({**DEFAULTS, "poscar": str(source), "output": str(tmp_path / "out"),
                        "adsorbate": "O", "distance_policy": "unknown"})
