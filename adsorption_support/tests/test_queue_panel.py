"""The batch UI previews the exact pairs and never generates from its UI thread."""

from copy import deepcopy
import threading
import time
import tkinter as tk

import pytest

from adsorption_support.queue_panel import QueuePanel, make_pairs, retry_pair
from adsorption_support.task_store import TaskStore


def settings(tmp_path):
    surface = tmp_path / "中文 表面"
    surface.write_text("POSCAR input", encoding="utf-8")
    return {"poscar": str(surface), "adsorbate": "CO2", "output": str(tmp_path / "结果"),
            "options": {"anchors": "1,3", "required_anchor_indices": [1, 3],
                        "surface_region_indices": [4], "molecular_charge": -1}}


def test_pairs_are_full_product_with_identifiable_names_and_no_input_mutation(tmp_path):
    source = settings(tmp_path)
    other = tmp_path / "Second POSCAR"
    other.write_text("input", encoding="utf-8")
    before = deepcopy(source)
    pairs = make_pairs("CO2\n\nname:CO\n", f"{source['poscar']}\n{other}", source)
    assert [(item["poscar"], item["adsorbate"]) for item in pairs] == [
        (source["poscar"], "CO2"), (source["poscar"], "name:CO"),
        (str(other), "CO2"), (str(other), "name:CO")]
    assert "CO2" in pairs[0]["name"]
    assert source == before


def test_empty_surface_list_reuses_current_surface_but_bad_inputs_are_explained(tmp_path):
    source = settings(tmp_path)
    assert make_pairs("O2", "", source)[0]["poscar"] == source["poscar"]
    with pytest.raises(ValueError, match="分子"):
        make_pairs("  ", "", source)
    with pytest.raises(ValueError, match="找不到基底"):
        make_pairs("CO2", str(tmp_path / "missing"), source)
    with pytest.raises(ValueError, match="POSCAR"):
        make_pairs("CO2", "", {})


def test_correcting_failed_molecule_resets_anchors_charge_and_keeps_region(tmp_path):
    source = settings(tmp_path)
    item = {"settings": source, "input": "CO2", "poscar": source["poscar"]}
    corrected = retry_pair(item, "name:CO")
    assert corrected["settings"]["options"]["anchors"] == "heavy"
    assert corrected["settings"]["options"]["required_anchor_indices"] == []
    assert corrected["settings"]["options"]["molecular_charge"] is None
    assert corrected["settings"]["options"]["surface_region_indices"] == [4]
    assert source["options"]["anchors"] == "1,3"
    assert retry_pair(item)["settings"] == source


@pytest.fixture
def root():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display is unavailable")
    root.withdraw()
    yield root
    try:
        root.destroy()
    except tk.TclError:
        pass


def finish(root, panel, timeout=5):
    deadline = time.monotonic() + timeout
    while panel._running and time.monotonic() < deadline:
        root.update()
        time.sleep(.005)
    root.update()
    assert not panel._running


def test_ui_prepares_without_running_then_continues_failure_and_opens_result(root, tmp_path):
    calls, opened = [], []
    ui_thread = threading.get_ident()

    def generate(**config):
        calls.append((config["adsorbate"], threading.get_ident()))
        if config["adsorbate"] == "bad":
            raise ValueError("解析失败")
        return {"output": config["output"], "stats": {"status": "completed", "accepted": 1}}

    panel = QueuePanel(root, settings(tmp_path), generate, on_open_result=opened.append,
                       store=TaskStore(tmp_path / "store.json"))
    panel.molecules.delete("1.0", "end")
    panel.molecules.insert("1.0", "bad\nname:CO")
    panel.prepare()
    assert len(panel.tree.get_children()) == 2 and not calls
    panel.start()
    finish(root, panel)
    assert [name for name, _ in calls] == ["bad", "name:CO"]
    assert all(thread != ui_thread for _, thread in calls)
    assert panel.items["1"]["status"] == "failed"
    assert panel.items["2"]["status"] == "completed"
    panel.tree.selection_set("2")
    panel.open_selected()
    assert opened == [panel.items["2"]["output"]]
    assert panel.store.load()["recent_tasks"][0]["output"] == opened[0]
    panel.destroy()


def test_changed_input_refreshes_review_list_before_second_click_runs(root, tmp_path):
    calls = []
    panel = QueuePanel(root, settings(tmp_path), lambda **config: calls.append(config),
                       store=TaskStore(tmp_path / "store.json"))
    panel.molecules.insert("end", "\nO2")
    panel.start()
    assert not calls and len(panel.pairs) == 2
    assert "核对" in panel.status.get()
    panel.destroy()


def test_selected_failed_item_can_be_corrected_and_rerun_alone(root, tmp_path):
    calls = []

    def generate(**config):
        calls.append(config)
        if config["adsorbate"] == "bad":
            raise ValueError("bad identifier")
        return {"output": config["output"], "stats": {"status": "completed"}}

    panel = QueuePanel(root, settings(tmp_path), generate, store=TaskStore(tmp_path / "store.json"))
    panel.molecules.delete("1.0", "end")
    panel.molecules.insert("1.0", "bad\nO2")
    panel.prepare()
    panel.start()
    finish(root, panel)
    old_output = calls[0]["output"]
    panel.tree.selection_set("1")
    panel._selected()
    panel.corrected.set("name:CO")
    panel.retry()
    finish(root, panel)
    assert [call["adsorbate"] for call in calls] == ["bad", "O2", "name:CO"]
    assert calls[-1]["options"]["required_anchor_indices"] == []
    assert calls[-1]["output"] != old_output
    assert len(panel.result["items"]) == 1
    panel.destroy()


def test_stop_keeps_current_partial_result_and_does_not_start_next_item(root, tmp_path):
    entered = threading.Event()

    def generate(**config):
        entered.set()
        config["cancel_event"].wait(3)
        return {"output": config["output"], "files": ["partial.vasp"], "stats": {"status": "cancelled"}}

    panel = QueuePanel(root, settings(tmp_path), generate, store=TaskStore(tmp_path / "store.json"))
    panel.molecules.insert("end", "\nO2")
    panel.prepare()
    panel.start()
    assert entered.wait(2)
    panel.stop()
    finish(root, panel)
    assert panel.result["status"] == "cancelled"
    assert [item["status"] for item in panel.result["items"]] == ["cancelled", "not_started"]
    assert panel.result["items"][0]["result"]["files"] == ["partial.vasp"]
    panel.destroy()
