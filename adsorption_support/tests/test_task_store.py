"""Settings reuse never carries atom ids across molecule/surface identities."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shlex
import threading
from unittest.mock import patch

import pytest

from adsorption_support.task_store import (
    TaskStore, cli_argv, cli_command, compare_settings, default_task_name,
    file_label, reuse_settings,
)
from adsorption_support.tasks import run_queue


def settings(tmp_path):
    return {"poscar": str(tmp_path / "Cu_111" / "POSCAR"), "adsorbate": "CO2", "output": str(tmp_path / "results"),
            "height": 2., "site_types": ["ontop"], "repeat": [1, 1, 1], "offline": True,
            "seed": 61453, "optimize": False, "make_plot": False,
            "options": {"surface_side": "bottom", "anchors": "1,3", "required_anchor_indices": [1, 3],
                        "surface_region_indices": [35, 36], "surface_region_rule": "all",
                        "molecular_charge": -1, "molecular_multiplicity": 2,
                        "binding_kinds": ["cross_center"], "reference_geometry": False}}


def test_store_read_is_side_effect_free_and_saved_defaults_presets_and_recent_tasks_roundtrip(tmp_path):
    store = TaskStore(tmp_path / "用户 设置" / "tasks.json")
    assert store.load()["recent_tasks"] == []
    assert not store.path.exists()
    source = settings(tmp_path)
    original = deepcopy(source)
    store.save_defaults(source)
    store.save_preset("氧化物 双齿", source)
    store.remember_run(tmp_path / "first", settings=source)
    store.remember_run(tmp_path / "second", name="第二个任务", settings=source)
    store.remember_run(tmp_path / "first", name="重新打开", settings=source)
    value = store.load()
    assert value["defaults"] == source
    assert store.load_preset("氧化物 双齿") == source
    assert [item["name"] for item in value["recent_tasks"]] == ["重新打开", "第二个任务"]
    assert source == original
    with pytest.raises(KeyError):
        store.load_preset("not present")


def test_atomic_store_write_failure_keeps_old_json_and_removes_temporary(tmp_path):
    store = TaskStore(tmp_path / "tasks.json")
    store.save_defaults({"seed": 1})
    old = store.path.read_bytes()
    with patch("adsorption_support.task_store.os.replace", side_effect=OSError("disk failure")):
        with pytest.raises(OSError, match="disk failure"):
            store.save_defaults({"seed": 2})
    assert store.path.read_bytes() == old
    assert list(tmp_path.iterdir()) == [store.path]
    store.path.write_text("not JSON", encoding="utf-8")
    assert store.load()["store_error"]


def test_names_and_recent_limits_are_cross_platform_safe(tmp_path):
    values = settings(tmp_path)
    assert default_task_name(values) == "Cu_111 · CO2 · 下表面"
    assert file_label('a/b\\c:d*e?f"g<h>i|j') == "a_b_c_d_e_f_g_h_i_j"
    assert file_label("CON") == "task_CON"
    store = TaskStore(tmp_path / "store.json")
    for index in range(30):
        store.remember_run(tmp_path / str(index), name=str(index))
    assert len(store.load()["recent_tasks"]) == 20
    assert store.load()["recent_tasks"][0]["name"] == "29"


def test_changing_molecule_resets_only_molecular_identity_dependent_choices(tmp_path):
    old = settings(tmp_path)
    new = reuse_settings(old, change="molecule", value="name:CO")
    assert new["poscar"] == old["poscar"]
    assert new["adsorbate"] == "name:CO"
    assert new["options"]["anchors"] == "heavy"
    assert new["options"]["required_anchor_indices"] == []
    assert new["options"]["molecular_charge"] is None
    assert new["options"]["molecular_multiplicity"] is None
    assert new["options"]["surface_region_indices"] == [35, 36]
    assert new["options"]["surface_side"] == "bottom"
    assert old["options"]["anchors"] == "1,3"


def test_changing_surface_resets_only_region_ids_and_keeps_molecule(tmp_path):
    old = settings(tmp_path)
    new = reuse_settings(old, change="surface", value="new POSCAR")
    assert new["poscar"] == "new POSCAR"
    assert new["adsorbate"] == "CO2"
    assert new["options"]["required_anchor_indices"] == [1, 3]
    assert new["options"]["surface_region_indices"] == []
    assert new["options"]["surface_region_rule"] == "any"
    assert old["options"]["surface_region_indices"] == [35, 36]
    with pytest.raises(ValueError):
        reuse_settings(old, change="other")


def test_compare_flattens_effective_options_and_preserves_units_as_values(tmp_path):
    first = settings(tmp_path)
    second = deepcopy(first)
    second["options"]["molecular_charge"] = 0
    second["seed"] = 7
    assert compare_settings(first, second) == [
        {"field": "molecular_charge", "before": -1, "after": 0},
        {"field": "seed", "before": 61453, "after": 7},
    ]


def test_cli_uses_safe_tokens_and_matches_actual_parser_for_existing_fields(tmp_path):
    values = settings(tmp_path)
    values["adsorbate"] = 'smiles:C[O-]; echo "not shell"'
    for key in ("required_anchor_indices", "surface_region_indices", "surface_region_rule", "binding_kinds"):
        values["options"].pop(key)
    argv = cli_argv(values, script="/a path/adsorption-C.py", python="python 3")
    assert shlex.split(cli_command(values, script="/a path/adsorption-C.py", python="python 3", platform="posix")) == argv
    assert values["adsorbate"] in argv
    assert "--no-opt" in argv and "--resample-reference" in argv and "--no-plot" in argv
    script = Path(__file__).resolve().parents[2] / "adsorption-C.py"
    spec = importlib.util.spec_from_file_location("adsorption_cli_replay_settings", script)
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    args = program.parser().parse_args(argv[2:])
    assert args.adsorbate_option == values["adsorbate"]
    assert args.molecular_charge == -1
    assert args.repeat == [1, 1, 1]
    assert args.surface_side == "bottom"
    assert args.no_opt and args.no_plot and args.resample_reference
    assert cli_command(values, script="C:\\a path\\adsorption-C.py", platform="windows")


def test_queue_isolates_outputs_records_failures_and_continues_with_valid_inputs(tmp_path):
    values = settings(tmp_path)
    original = deepcopy(values)
    calls, updates = [], []

    def generate(**config):
        calls.append(config)
        Path(config["output"]).mkdir()
        (Path(config["output"]) / "POSCAR").write_bytes(b"complete candidate")
        if config["adsorbate"] == "bad input":
            raise ValueError("cannot resolve this molecule")
        return {"output": config["output"], "files": [str(Path(config["output"]) / "POSCAR")],
                "stats": {"status": "completed", "accepted": 1}}

    result = run_queue(["CO2", "bad input", {"adsorbate": "name:CO", "name": "同一名称", "settings": {"options": {"molecular_charge": 0}}}],
                       values, generate, on_update=updates.append)
    assert result["status"] == "completed_with_errors"
    assert [item["status"] for item in result["items"]] == ["completed", "failed", "completed"]
    assert "ValueError" in result["items"][1]["error"]
    assert len({call["output"] for call in calls}) == 3
    assert values == original
    assert calls[1]["options"]["required_anchor_indices"] == []
    assert calls[2]["options"]["molecular_charge"] == 0
    assert calls[2]["options"]["surface_region_indices"] == [35, 36]
    persisted = json.loads(Path(result["queue_record"]).read_text(encoding="utf-8"))
    assert persisted["status"] == "completed_with_errors"
    assert updates[0]["status"] == "running" and updates[-1]["status"] == "completed_with_errors"


def test_queue_cancel_keeps_partial_result_and_never_starts_remaining_inputs(tmp_path):
    event = threading.Event()
    calls = []

    def generate(**config):
        calls.append(config["adsorbate"])
        event.set()
        return {"output": config["output"], "files": ["partial.vasp"], "stats": {"status": "cancelled"}}

    result = run_queue(["CO2", "name:CO", "O2"], settings(tmp_path), generate, cancel_event=event)
    assert calls == ["CO2"]
    assert result["status"] == "cancelled"
    assert [item["status"] for item in result["items"]] == ["cancelled", "not_started", "not_started"]
    assert result["items"][0]["result"]["files"] == ["partial.vasp"]
    with pytest.raises(ValueError, match="至少"):
        run_queue([], settings(tmp_path), generate)
