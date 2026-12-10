"""Current defaults, CLI replay and terminal snapshots share contact rules."""
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from adsorption_support.contact_distances import POLICIES, resolve_distance_policy
from adsorption_support.geometry import SamplingOptions
from adsorption_support.task_store import cli_argv
from adsorption_support.terminal_ui import TerminalApp


@pytest.mark.parametrize("options", [{}, {"conformers": 1}, {"distance_scales": [1.]},
                                      {"distance_policy": POLICIES["auto"]}])
def test_partial_input_and_cli_replay_share_current_distance_policy(options):
    before = deepcopy(options)
    assert SamplingOptions.from_dict(options).distance_policy == "auto"
    argv = cli_argv({"options": options})
    assert argv[argv.index("--distance-policy") + 1] == "auto"
    assert options == before


@pytest.mark.parametrize("policy", [None, [], "invalid", "legacy"])
def test_unsupported_explicit_policy_is_rejected(policy):
    with pytest.raises(ValueError, match="distance_policy"):
        resolve_distance_policy({"distance_policy": policy})


@pytest.mark.parametrize("nested", [False, True])
def test_terminal_current_flat_and_nested_snapshots_use_identical_defaults(nested):
    values = {"distance_scales": [1.], "conformers": 2, "anchors": "heavy"}
    settings = {"poscar": "saved/POSCAR", **({"options": values} if nested else values)}
    before = deepcopy(settings)
    app = SimpleNamespace(config={"poscar": "current/POSCAR", "seed": 7, "repeat": [1, 1, 1],
        "offline": True, "make_plot": False, "options": asdict(SamplingOptions(anchors="3"))})
    TerminalApp.adopt(app, settings)
    assert app.config["options"] == asdict(SamplingOptions.from_dict(values))
    assert settings == before
