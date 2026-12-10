"""The current distance policy roundtrips through desktop and CLI."""


import pytest

from adsorption_support.contact_distances import POLICIES
from adsorption_support.gui import DEFAULTS, InputError, parse_settings
from adsorption_support.task_store import cli_argv


@pytest.mark.parametrize("policy", ["auto"])
def test_chinese_distance_choice_parses_and_replays_as_machine_value(tmp_path, policy):
    source = tmp_path / "POSCAR"
    source.write_text("input existence is enough for settings validation", encoding="utf-8")
    values = {**DEFAULTS, "poscar": str(source), "adsorbate": "smiles:O",
              "output": str(tmp_path / "results"), "distance_policy": POLICIES[policy]}
    config = parse_settings(values)
    assert config["options"]["distance_policy"] == policy
    args = cli_argv(values)
    assert args[args.index("--distance-policy") + 1] == policy


def test_invalid_distance_policy_cannot_silently_use_another_rule(tmp_path):
    source = tmp_path / "POSCAR"
    source.touch()
    with pytest.raises(InputError, match="距离策略"):
        parse_settings({**DEFAULTS, "poscar": str(source), "output": str(tmp_path / "out"),
                        "adsorbate": "O", "distance_policy": "unknown"})
