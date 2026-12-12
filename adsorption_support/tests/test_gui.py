"""GUI regressions: pure input checks plus Tk smoke tests when a display exists.

Run with ``python -m pytest adsorption_support/tests/test_gui.py`` from Desktop.
The Tk fixture withdraws task-created windows and captures callback errors.
"""

import csv
import json
from pathlib import Path
import threading
import time
from types import ModuleType
from unittest.mock import Mock

import pytest

gui = pytest.importorskip("adsorption_support.gui", reason="Tkinter is unavailable")


@pytest.fixture
def settings(tmp_path):
    poscar = tmp_path / "POSCAR"
    poscar.write_text("GUI callback fixture; not used as a physical structure.\n", encoding="utf-8")
    values = dict(gui.DEFAULTS, poscar=str(poscar), output=str(tmp_path / "results"))
    for name in ("repeat", "azimuths", "tilts", "rolls", "distance_scales"):
        values[name] = gui._display(values[name])
    return values


def test_settings_preserve_enumeration_options_without_display(settings):
    settings.update(
        repeat="2,3,1",
        anchors="1,3",
        tilts="0,180",
        distance_scales=".9,1,1.1",
        collision_scale="1",
    )
    config = gui.parse_settings(settings)
    assert config["repeat"] == (2, 3, 1)
    assert config["options"]["anchors"] == "1,3"
    assert config["options"]["tilts"] == [0.0, 180.0]
    assert config["options"]["distance_scales"] == [.9, 1., 1.1]
    assert config["options"]["collision_scale"] == 1.0
    assert config["options"]["conformer_rmsd"] > 0
    assert config["options"]["similarity_tol"] == 0
    assert config["options"]["pipeline"] == "periodic_contact_v3"
    assert config["options"]["dedup_tol"] == 0.002
    assert config["options"]["conformer_policy"] == "auto_ensemble"
    assert config["options"]["energy_prune"] is False
    assert config["options"]["max_denticity"] == 2
    assert config["options"]["free_orientations"] == 4
    assert config["options"]["off_symmetry"] == 2
    assert config["options"]["budget_per_stratum"] == 24
    assert config["options"]["surface_side"] == "top"


def test_new_options_preserve_explicit_sampling_and_legacy_choices(settings):
    settings.update(
        pipeline="periodic_contact_v3", surface_side="both", conformer_policy="resample", energy_prune=True,
        distance_scales=(0.9, 1.1), free_orientations="0", off_symmetry="0", max_denticity="1", budget_per_stratum="7",
    )
    options = gui.parse_settings(settings)["options"]
    assert options["pipeline"] == "periodic_contact_v3"
    assert options["surface_side"] == "both"
    assert options["conformer_policy"] == "resample" and options["energy_prune"] is True
    assert options["distance_scales"] == [0.9, 1.1]
    assert options["free_orientations"] == options["off_symmetry"] == 0
    assert options["max_denticity"] == 1 and options["budget_per_stratum"] == 7


@pytest.mark.parametrize(("charge", "multiplicity", "expected"), [("", "", (None, None)), ("-1", "2", (-1, 2)), ("0", "3", (0, 3)), ("2", "1", (2, 1))])
def test_molecular_charge_and_multiplicity_are_independent_optional_fields(settings, charge, multiplicity, expected):
    settings.update(molecular_charge=charge, molecular_multiplicity=multiplicity)
    options = gui.parse_settings(settings)["options"]
    assert (options["molecular_charge"], options["molecular_multiplicity"]) == expected


@pytest.mark.parametrize(("field", "value"), [("molecular_charge", "0.5"), ("molecular_charge", "bad"), ("molecular_multiplicity", "0"), ("molecular_multiplicity", "-1"), ("molecular_multiplicity", "2.5")])
def test_molecular_identity_fields_reject_noninteger_or_nonpositive_spin(settings, field, value):
    settings[field] = value
    with pytest.raises(gui.InputError) as caught:
        gui.parse_settings(settings)
    assert caught.value.field == field


def test_zero_similarity_tolerance_disables_practical_grouping(settings):
    settings["similarity_tol"] = "0"
    assert gui.parse_settings(settings)["options"]["similarity_tol"] == 0


@pytest.mark.parametrize("filename", ["POSCAR", "CONTCAR", "POSCAR.relaxed", "surface.vasp", "表面结构"])
def test_surface_file_dialog_accepts_extensionless_names_without_native_filters(monkeypatch, tmp_path, filename):
    selected = tmp_path / filename
    selected.write_text("Selected file; parsing is handled by the structure reader.", encoding="utf-8")
    app = Mock()
    app.values = {"poscar": Mock()}
    dialog = Mock(return_value=str(selected))
    monkeypatch.setattr(gui.filedialog, "askopenfilename", dialog)

    gui.AdsorptionApp._browse_poscar(app)

    dialog.assert_called_once_with(parent=app.root, title="选择表面 POSCAR / CONTCAR / VASP 结构")
    assert "filetypes" not in dialog.call_args.kwargs
    app.values["poscar"].set.assert_called_once_with(str(selected))


def test_cancelling_surface_file_dialog_preserves_existing_selection(monkeypatch):
    app = Mock()
    app.values = {"poscar": Mock()}
    monkeypatch.setattr(gui.filedialog, "askopenfilename", Mock(return_value=""))

    gui.AdsorptionApp._browse_poscar(app)

    app.values["poscar"].set.assert_not_called()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tilts", "-0.1,90"),
        ("tilts", "90,180.1"),
        ("tilts", "nan"),
        ("collision_scale", "0"),
        ("collision_scale", "1.001"),
        ("conformer_rmsd", "0"),
        ("conformer_rmsd", "-0.1"),
        ("repeat", "1,1,2"),
        ("repeat", "1,1"),
        ("anchors", "1,1"),
        ("similarity_tol", "-0.01"),
        ("similarity_tol", "nan"),
        ("similarity_tol", "inf"),
        ("similarity_tol", "0.1,0.2"),
        ("pipeline", "unknown"),
        ("surface_side", "sideways"),
        ("distance_scales", "0,1"),
        ("distance_scales", "-0.1,1"),
        ("distance_scales", "nan,1"),
        ("distance_scales", "1,1"),
        ("free_orientations", "-1"),
        ("off_symmetry", "-1"),
        ("max_denticity", "0"),
        ("max_denticity", "3"),
        ("budget_per_stratum", "0"),
    ],
)
def test_invalid_values_identify_the_editable_field(settings, field, value):
    settings[field] = value
    with pytest.raises(gui.InputError) as caught:
        gui.parse_settings(settings)
    assert caught.value.field == field


@pytest.fixture
def tk_root(monkeypatch):
    """Skip only display-dependent tests on headless CI machines."""
    try:
        root = gui.tk.Tk()
    except gui.tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    class FakePreview(gui.ttk.Frame):
        def __init__(self, parent, **callbacks):
            super().__init__(parent)
            self.callbacks = callbacks
            self.loads = []
            self._path = None
            self.expanded = False
            self.message = None
            self.state = {}

        def load(self, path, metadata_path=None, camera_key=None, candidate=None):
            self._path = str(Path(path).resolve())
            self.loads.append((Path(path), metadata_path, camera_key, candidate))

        def clear(self, message=""):
            self._path = None
            self.message = message

        def set_expanded(self, value):
            self.expanded = value

        def set_comparing(self, value):
            self.comparing = value

        def get_state(self):
            return self.state

        def restore_state(self, state):
            self.state = state

        def highlight_contact(self, contact):
            self.contact = contact

        def select_site(self, site_id, selected_ids=None, **kwargs):
            self.site_id = site_id
            self.site_ids = selected_ids
            self.site_display = kwargs

        def set_site_pick_mode(self, mode):
            self.site_pick_mode = mode

        def close(self):
            pass

    monkeypatch.setattr(gui, "make_embedded_preview", lambda parent, **callbacks: FakePreview(parent, **callbacks))
    # These callbacks use a deliberately non-physical POSCAR stub. Physical
    # preflight and its button gate are covered in test_input_preflight.py.
    monkeypatch.setattr(gui.AdsorptionApp, "_surface_generation_state", lambda self:
                        ("ready", "测试回调结构") if Path(self.values["poscar"].get()).is_file()
                        else ("missing", "请选择有效的表面文件。"))
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    monkeypatch.setattr(
        gui.messagebox,
        "showerror",
        lambda _title, message, **_kwargs: pytest.fail(f"Unexpected GUI error: {message}"),
    )
    try:
        yield root
        root.update_idletasks()
    finally:
        if root.winfo_exists():
            for after_id in root.tk.splitlist(root.tk.call("after", "info")):
                # Widgets own their Tcl callback commands, including hover timers.
                root.tk.call("after", "cancel", after_id)
            root.destroy()
    assert not errors, f"Unexpected Tk callback errors: {errors}"


def _drain_until_finished(root, app):
    deadline = time.monotonic() + 5
    while (app.running or app._selection_busy) and time.monotonic() < deadline:
        root.update()
        time.sleep(0.01)
    assert not (app.running or app._selection_busy), "Background callback did not finish within five seconds"
    root.update()


def _result(tmp_path, *, status="completed", count=1):
    output = tmp_path / "run"
    output.mkdir(exist_ok=True)
    files = []
    rows = []
    for index in range(count):
        path = output / f"POSCAR_{index + 1:04d}"
        path.write_text("GUI result fixture\n", encoding="utf-8")
        files.append(str(path))
        rows.append({
            "file": path.name, "site_type": "ontop", "site_index": 3,
            "anchor_index": 1, "anchor_element": "C", "conformer_id": 2,
            "azimuth": 90.0, "tilt": 45.0, "roll": 180.0,
            "height": 2.0, "min_surface_distance": 2.03456,
        })
    manifest = output / "manifest.csv"
    with manifest.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "file", "site_type", "site_index", "anchor_index", "anchor_element", "conformer_id",
            "azimuth", "tilt", "roll", "height", "min_surface_distance",
        ])
        writer.writeheader()
        writer.writerows(rows)
    return {
        "files": files,
        "csv": str(manifest),
        "xlsx": None,
        "metadata": str(output / "metadata.json"),
        "output": str(output),
        "stats": {"status": status, "attempted": 2, "accepted": count, "duplicate": 2 - count, "estimated_total": 2},
    }


def test_construct_ui_without_starting_a_worker(tk_root, settings):
    callback_calls = []
    app = gui.create_app(tk_root, lambda **_kwargs: callback_calls.append(True), settings)
    tk_root.update_idletasks()
    assert [app.notebook.tab(tab, "text") for tab in app.notebook.tabs()] == [
        "基底与位点", "吸附物", "生成与筛选", "结果与导出"]
    assert app.worker is None
    assert not callback_calls
    assert app.collect_config()["options"]["anchors"] == "heavy"


def test_preparation_shows_inputs_and_preview_before_advanced_settings(tk_root, settings):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    tk_root.geometry("820x690+30+30")
    tk_root.deiconify()
    tk_root.update()
    for name in ("poscar", "surface_side"):
        widget = app._entries[name]
        assert widget.winfo_ismapped()
        assert widget.winfo_rooty() + widget.winfo_height() <= tk_root.winfo_rooty() + tk_root.winfo_height()
    assert app.input_preview.winfo_ismapped()
    assert app.input_preview.winfo_height() >= 240
    app.notebook.select(app.basic_tab)
    tk_root.update()
    assert app._entries["adsorbate"].winfo_ismapped()
    assert app._molecule_editor.canvas.winfo_ismapped()
    assert not app._entries["pipeline"].winfo_viewable()
    assert not app.region_options.winfo_ismapped()
    assert not app.co_choices.winfo_ismapped()
    assert not app.component_area.winfo_ismapped()
    assert app.next_molecule_button.winfo_ismapped()
    assert not app.cancel_button.winfo_ismapped()


def test_viewing_input_atoms_only_changes_scope_after_region_mode_is_open(tk_root, settings):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    app._input_preview_kind = "surface"
    app._input_display_context = {"kind": "surface", "input_indices": (1, 2)}
    app.values["surface_region_indices"].set("1")
    app._input_atom_picked({"poscar_index": 2})
    assert app.values["surface_region_indices"].get() == "1"
    app.region_options_open.set(True)
    app._input_atom_picked({"poscar_index": 2})
    assert app.values["surface_region_indices"].get() == "1,2"


def test_direct_input_replacement_clears_old_identity_dependent_selections(tk_root, settings, tmp_path):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    app.values["anchors"].set("1,3")
    app.values["required_anchor_indices"].set("1,3")
    app.values["molecular_charge"].set("-1")
    app.values["molecular_multiplicity"].set("2")
    app.values["surface_region_indices"].set("5")
    app.values["adsorbate"].set("name:water")
    assert app.values["anchors"].get() == "heavy"
    assert app.values["required_anchor_indices"].get() == ""
    assert app.values["molecular_charge"].get() == ""
    assert app.values["molecular_multiplicity"].get() == ""
    assert app.values["surface_region_indices"].get() == "5"
    app.values["poscar"].set(str(tmp_path / "另一个表面"))
    assert app.values["surface_region_indices"].get() == ""
    assert str(app.start_button.cget("state")) == "disabled"


def test_loading_saved_task_preserves_its_explicit_anchor_charge_and_region(tk_root, settings):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    restored = {**settings, "adsorbate": "smiles:[OH-]", "anchors": "1", "required_anchor_indices": [1],
                "molecular_charge": -1, "molecular_multiplicity": 1, "surface_region_indices": [2, 3]}
    app._apply_settings(restored)
    assert app.values["anchors"].get() == "1"
    assert app.values["required_anchor_indices"].get() == "1"
    assert app.values["molecular_charge"].get() == "-1"
    assert app.values["molecular_multiplicity"].get() == "1"
    assert app.values["surface_region_indices"].get() == "2,3"


def test_ambiguous_co_requires_explicit_species_choice_before_generation(tk_root, settings):
    calls = []
    app = gui.create_app(tk_root, lambda **_kwargs: calls.append(True), settings)
    app.values["adsorbate"].set("CO")
    assert str(app.start_button.cget("state")) == "disabled"
    app.start()
    assert not calls
    assert "甲醇" in app.status.get()
    app.values["adsorbate"].set("name:CO")
    assert str(app.start_button.cget("state")) == "normal"


def test_trial_and_queue_also_require_a_species_for_co(tk_root, settings):
    app = gui.create_app(tk_root, Mock(), settings, resolver_callback=Mock())
    app._begin_task = Mock()
    app.values["adsorbate"].set("CO")
    app.preview_molecule_input()
    assert app._identity_after_id is None
    assert "两种解释" in app.input_identity.get()
    assert "正在" not in app.molecule_preview.message
    app.start_small_trial()
    app._begin_task.assert_not_called()
    assert "name:CO" in app.status.get() and "smiles:CO" in app.status.get()
    with pytest.raises(gui.InputError, match="name:CO"):
        app._generate_queued(**app._settings_snapshot())
    app.generate_callback.assert_not_called()
    for text in ("name:CO", "smiles:CO"):
        assert gui.parse_settings(dict(settings, adsorbate=text))["adsorbate"] == text


def test_failed_molecule_has_a_repair_action_even_after_changing_tabs(tk_root, settings):
    app = gui.create_app(tk_root, Mock(), settings, resolver_callback=Mock())
    app.values["adsorbate"].set("O₂⁻")
    app.notebook.select(app.enumeration_tab)
    revision, key = app._identity_revision, app._identity_key()
    app._accept_identity_preview(revision, key, None, "无法确认完整分子")
    assert "disabled" in app.start_button.state()
    assert "分子身份未确认" in app.generation_inputs.get()
    assert app.generation_molecule_button.cget("text") == "修正吸附物"
    app.generation_molecule_button.invoke()
    assert app.notebook.select() == str(app.basic_tab)
    assert app.next_molecule_button.cget("text") == "修正吸附物"
    app.preview_molecule_input()
    assert "正在" not in app.molecule_preview.message
    app.start_small_trial()
    assert "无法确认完整分子" in app.status.get()
    app.values["adsorbate"].set("[OH-]")
    app._accept_identity_preview(revision, key, None, "过时的错误")
    assert "分子身份未确认" not in app.generation_inputs.get()
    assert app.generation_molecule_button.cget("text") == "查看吸附物"
    assert app.next_molecule_button.cget("text") == "生成设置 →"


def test_clean_launch_starts_with_file_choice_and_no_assumed_molecule(tk_root, settings, tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)
    app = gui.create_app(tk_root, lambda **_kwargs: {}, resolver_callback=Mock())
    assert app.values["poscar"].get() == app.values["adsorbate"].get() == ""
    assert app.next_substrate_button.cget("text") == "选择基底文件…"
    monkeypatch.setattr(gui.filedialog, "askopenfilename", lambda **kwargs: settings["poscar"])
    app.next_substrate_button.invoke()
    assert app.values["poscar"].get() == settings["poscar"]
    assert app.notebook.select() == str(app.site_tab)
    assert app.next_substrate_button.cget("text") == "吸附物 →"
    app.new_task()
    assert app.next_substrate_button.cget("text") == "选择基底文件…"
    assert "导入基底" in app.input_preview.message
    assert "正在" not in app.identity_text.get()


def test_clean_launch_keeps_an_existing_local_poscar(tk_root, settings, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = gui.create_app(tk_root, lambda **_kwargs: {})
    assert Path(app.values["poscar"].get()).resolve() == Path(settings["poscar"])
    assert app.values["adsorbate"].get() == ""


def test_footer_main_action_tracks_preparation_running_and_results(tk_root, settings):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    tk_root.deiconify()
    tk_root.update()
    assert app.next_substrate_button.winfo_ismapped()
    app.next_substrate_button.invoke()
    tk_root.update()
    assert app.next_molecule_button.winfo_ismapped()
    assert not app.start_button.winfo_ismapped()
    app.next_molecule_button.invoke()
    tk_root.update()
    assert app.start_button.winfo_ismapped()
    app.notebook.select(app.results_tab)
    tk_root.update()
    assert not app.start_button.winfo_ismapped()
    app._set_running(True)
    tk_root.update()
    assert app.cancel_button.winfo_ismapped()
    app._set_running(False)
    tk_root.update()
    assert not app.cancel_button.winfo_ismapped()
    assert app.back_to_setup_button.winfo_ismapped()


def test_loading_different_settings_keeps_comparison_against_generated_run(tk_root, settings, tmp_path, monkeypatch):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    result = _result(tmp_path)
    app._task_kind = "generate"
    app._submitted_settings = app._settings_snapshot()
    app._finished(result, [], False)
    app._apply_settings({**settings, "adsorbate": "name:water"})
    messages = []
    monkeypatch.setattr(gui.messagebox, "showinfo", lambda _title, text, **_kwargs: messages.append(text))
    app.status.set("已更新筛选")
    assert app.result_settings_button.winfo_manager() == "grid"
    app.result_settings_button.invoke()
    assert "name:water" in messages[0]
    assert app._run_settings_snapshot["adsorbate"] == "CO2"


def test_result_restored_with_new_draft_keeps_recorded_settings(tk_root, settings, tmp_path):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, {**settings, "max_candidates": 64})
    result = _result(tmp_path)
    recorded = {**app._settings_snapshot(), "max_candidates": 80}
    task = {"schema_version": gui.TASK_SETTINGS_VERSION, "settings": recorded}
    (Path(result["output"]) / "task_settings.json").write_text(json.dumps(task), encoding="utf-8")

    app._selection_task_done("restore", (result, [], {}), None)

    assert app.values["max_candidates"].get() == "64"
    assert app._run_settings_snapshot["max_candidates"] == "80"
    assert app.result_settings_button.winfo_manager() == "grid"
    app.values["max_candidates"].set("80")
    assert app.result_settings_button.winfo_manager() == ""


def test_new_task_clears_inputs_and_selections_without_removing_previous_files(tk_root, settings, tmp_path):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    result = _result(tmp_path)
    app._task_kind = "generate"
    app._finished(result, [], False)
    app.values["surface_region_indices"].set("1,2")
    app.values["required_anchor_indices"].set("1,3")
    app.new_task()
    assert not app.result
    assert app.values["poscar"].get() == app.values["adsorbate"].get() == ""
    assert app.values["surface_region_indices"].get() == app.values["required_anchor_indices"].get() == ""
    assert Path(result["files"][0]).is_file()


def test_clear_input_pick_respects_required_anchor_mode_and_undo(tk_root, settings):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    app._input_preview_kind = "molecule"
    app.values["anchors"].set("1,2")
    app.values["required_anchor_indices"].set("1,3")
    app.anchor_pick_mode.set("必须同时结合")

    app.clear_input_pick()

    assert app.values["anchors"].get() == "1,2"
    assert app.values["required_anchor_indices"].get() == ""
    app.undo_input_pick()
    assert app.values["required_anchor_indices"].get() == "1,3"


def test_close_releases_reference_comparison_window(tk_root, settings, monkeypatch):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    close_reference = Mock()
    monkeypatch.setattr(app, "_close_reference_window", close_reference)
    monkeypatch.setattr(app, "_maybe_finish_close", Mock())

    app.close()

    close_reference.assert_called_once_with(preserve_camera=False)


def test_identity_log_and_progress_are_visible_without_assuming_a_singlet(tk_root, settings):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    app._append_log("分子身份：O2；SMILES=[O][O]；电荷=0；多重度=3；来源=explicit reference")
    assert "多重度=3" in app.identity_text.get()
    app._update_progress(0, 20, {"identity": {"formula": "H2", "canonical_smiles": "[H][H]", "charge": 0, "multiplicity": None, "source": "unknown"}})
    assert "电荷=0" in app.identity_text.get()
    assert "多重度=未知" in app.identity_text.get()
    assert "[H][H]" in app.identity_text.get()


def test_worker_publishes_resolved_identity_before_candidate_generation(tk_root, settings, tmp_path):
    started = threading.Event()
    proceed = threading.Event()

    def generate(**kwargs):
        assert kwargs["options"]["molecular_charge"] == -1
        assert kwargs["options"]["molecular_multiplicity"] == 2
        kwargs["log"]("分子身份：OH；电荷=-1；多重度=2；来源=用户指定")
        started.set()
        assert proceed.wait(3)
        return {"files": [], "output": str(tmp_path), "stats": {"status": "no_valid_candidates"}}

    settings.update(molecular_charge="-1", molecular_multiplicity="2")
    app = gui.create_app(tk_root, generate, settings)
    app.start()
    assert started.wait(1)
    app._poll()
    assert "OH" in app.identity_text.get() and "用户指定" in app.identity_text.get()
    assert app.running  # The identity is visible before the candidate stage completes.
    proceed.set()
    _drain_until_finished(tk_root, app)


def test_pipeline_controls_explain_reference_geometry_and_keep_directed_angles(tk_root, settings):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    assert app.values["pipeline"].get() == gui.PIPELINES["periodic_contact_v3"]
    assert app.values["conformer_policy"].get() == "按柔性分配（保留参考）"
    assert app.collect_config()["optimize"] is True  # SMILES still needs generated 3D geometry.
    assert str(app._entries["pipeline"].cget("state")) == "readonly"
    assert str(app._entries["distance_scales"].cget("state")) == "normal"
    assert "height" not in app._entries
    assert "heights" not in app._entries
    assert str(app._entries["azimuths"].cget("state")) == "normal"
    assert str(app._entries["energy_window"].cget("state")) == "disabled"
    app.values["energy_prune"].set(True)
    assert str(app._entries["energy_window"].cget("state")) == "normal"
    app.values["pipeline"].set(gui.PIPELINES["periodic_contact_v3"])
    assert str(app._entries["distance_scales"].cget("state")) == "normal"
    assert app.collect_config()["options"]["pipeline"] == "periodic_contact_v3"
    app._set_running(True)
    assert all(str(widget.cget("state")) == "disabled" for widget in app._editable)
    app._set_running(False)
    assert str(app._entries["pipeline"].cget("state")) == "readonly"


def test_minimum_window_keeps_form_and_result_controls_within_width(tk_root, settings):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    tk_root.geometry("820x690+30+30")
    tk_root.deiconify()

    def check_controls(parent):
        for widget in parent.winfo_children():
            if widget.winfo_ismapped() and isinstance(widget, (gui.ttk.Entry, gui.ttk.Combobox, gui.ttk.Button)):
                right = widget.winfo_rootx() + widget.winfo_width()
                assert right <= tk_root.winfo_rootx() + tk_root.winfo_width() + 1
            check_controls(widget)

    for tab in (app.basic_tab, app.enumeration_tab, app.results_tab):
        app.notebook.select(tab)
        tk_root.update()
        check_controls(tab)
    tk_root.withdraw()


@pytest.mark.parametrize("enlarge_text", [False, True])
def test_compact_toolbars_keep_workbench_menu_and_ring_templates_visible(tk_root, settings, enlarge_text):
    from tkinter import font

    if enlarge_text:
        for name in font.names(tk_root):
            named_font = font.nametofont(name, tk_root)
            named_font.configure(size=round(named_font.cget("size") * 1.3))
    else:
        tk_root.tk.call("tk", "scaling", float(tk_root.tk.call("tk", "scaling")) * 1.35)
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    menu_button = app.preparation_task_menu.master
    editor = app._molecule_editor
    tk_root.deiconify()
    app.notebook.select(app.basic_tab)
    app.show_drawing()

    for width in (820, min(1240, tk_root.winfo_screenwidth() - 40), 820):
        tk_root.geometry(f"{width}x690+12+12")
        tk_root.update()
        for button in (*app.toolbar_buttons.values(), menu_button, *editor.ring_buttons.values()):
            assert button.winfo_viewable(), button.cget("text")
            assert button.winfo_width() >= button.winfo_reqwidth(), button.cget("text")
            # A hosted Windows desktop can return no window for screen coordinates.
            # Check the actual Tk stacking order, including the sibling row frames.
            parent = button.master
            assert 0 <= button.winfo_x() <= parent.winfo_width() - button.winfo_width()
            assert 0 <= button.winfo_y() <= parent.winfo_height() - button.winfo_height()
            siblings = parent.winfo_children()
            x = button.winfo_x() + button.winfo_width() // 2
            y = button.winfo_y() + button.winfo_height() // 2
            for other in siblings[siblings.index(button) + 1:]:
                if other.winfo_ismapped():
                    assert not (other.winfo_x() <= x < other.winfo_x() + other.winfo_width()
                                and other.winfo_y() <= y < other.winfo_y() + other.winfo_height()), button.cget("text")
    editor.status.set("电荷 -1，锚点 [1]\n" + "C" * 300)
    tk_root.update()
    assert editor.status_text.yview()[1] < 1
    assert editor.canvas.winfo_viewable() and editor.canvas.winfo_height() >= 100
    editor.status_text.yview_moveto(1)
    assert editor.status_text.yview()[1] == 1
    editor.status.set("已复制所选分子结构。")
    tk_root.update()
    assert editor.status_text.yview() == (0.0, 1.0)
    app.show_molecule_view()
    tk_root.update()
    anchor_mode = next(widget for widget in app._readonly
                       if str(widget.cget("textvariable")) == str(app.anchor_pick_mode))
    clear = next(widget for widget in anchor_mode.master.winfo_children() if isinstance(widget, gui.ttk.Button))
    assert clear.winfo_viewable() and clear.winfo_width() >= clear.winfo_reqwidth()


@pytest.mark.parametrize("scale", [1.0, 1.5])
def test_common_generation_controls_fit_when_resized(tk_root, settings, scale):
    tk_root.tk.call("tk", "scaling", scale)
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    output = app._entries["output"]
    browse, = [widget for widget in output.master.winfo_children() if isinstance(widget, gui.ttk.Button)]
    goals = [widget for widget in app._editable if isinstance(widget, gui.ttk.Radiobutton)
             and str(widget.cget("variable")) == str(app.values["research_goal"])]
    assert len(goals) == 2
    canvas = app._form_canvases[str(app.enumeration_tab)]
    controls = [*goals, browse, *(app._entries[key] for key in
                ("binding_kinds", "max_candidates", "conformer_policy", "model_mode", "model_enabled"))]
    tk_root.deiconify()
    app.notebook.select(app.enumeration_tab)
    for size in ("1240x840", "820x690", "1240x840"):
        tk_root.geometry(f"{size}+30+30")
        tk_root.update()
        for widget in controls:
            assert widget.winfo_viewable()
            assert widget.winfo_rootx() + widget.winfo_width() <= canvas.winfo_rootx() + canvas.winfo_width()
        for widget in (*goals, browse):
            assert widget.winfo_width() >= widget.winfo_reqwidth(), widget.cget("text")


@pytest.mark.parametrize("scale", [1.0, 1.25, 1.5])
@pytest.mark.parametrize("size", ["820x690", "1040x820"])
def test_result_layout_keeps_usable_table_and_preview_with_optional_panels(tk_root, settings, tmp_path, scale, size):
    tk_root.tk.call("tk", "scaling", scale)
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    result = _result(tmp_path, count=8)
    with Path(result["csv"]).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    app._task_kind = "open"
    app._finished(result, rows, False)
    tk_root.geometry(f"{size}+30+30")
    tk_root.deiconify()
    app.notebook.select(app.results_tab)
    tk_root.update()

    def assert_inside(widget, parent):
        assert widget.winfo_rootx() >= parent.winfo_rootx()
        assert widget.winfo_rooty() >= parent.winfo_rooty()
        assert widget.winfo_rootx() + widget.winfo_width() <= parent.winfo_rootx() + parent.winfo_width() + 1
        assert widget.winfo_rooty() + widget.winfo_height() <= parent.winfo_rooty() + parent.winfo_height() + 1

    # Being inside the root window alone previously hid a 1px-high table
    # and a 5px-high browser. Verify a useful viewport as well as bounds.
    assert app.tree.winfo_height() >= 80
    assert app.embedded_preview.winfo_height() >= 140
    assert app.embedded_preview.winfo_width() >= 280
    assert_inside(app.detail_text, app.table_frame)
    assert_inside(app.export_selected_button, tk_root)
    original_selection = app.tree.selection()
    assert tuple(app.tree.cget("displaycolumns"))[:2] == ("checked", "candidate")
    x, y, width, height = app.tree.bbox(original_selection[0], "checked")
    assert x + width <= app.tree.winfo_width()
    app.tree.event_generate("<Button-1>", x=x + width // 2, y=y + height // 2)
    assert len(app._checked_files) == 1

    app.show_stats.set(True)
    app._toggle_result_stats()
    tk_root.update()
    assert app.tree.winfo_height() >= 35
    assert app.embedded_preview.winfo_height() >= 100
    assert_inside(app.detail_text, app.table_frame)
    assert_inside(app.detail_text, tk_root)

    app.show_filters.set(True)
    app._toggle_result_filters()
    tk_root.update()
    assert app.filter_area.winfo_ismapped()
    assert app.tree.winfo_height() >= 35
    assert_inside(app.detail_text, app.table_frame)
    app.show_filters.set(False)
    app._toggle_result_filters()
    app.show_stats.set(False)
    app._toggle_result_stats()

    app.toggle_preview_size()
    tk_root.update()
    assert app.preview_detail_tabs.winfo_ismapped()
    assert app.embedded_preview.winfo_height() >= 180
    app._browser_key("Escape")
    tk_root.update()
    assert not app.preview_detail_tabs.winfo_ismapped()
    assert app.tree.selection() == original_selection
    assert app.tree.winfo_height() >= 80
    app.show_log.set(True)
    app._toggle_result_log()
    tk_root.update()
    assert app.log_text.winfo_ismapped()
    assert app.embedded_preview.winfo_height() >= 80
    assert_inside(app.log_text, tk_root)
    assert_inside(app.detail_text, app.table_frame)
    assert_inside(app.export_selected_button, tk_root)


def test_result_action_menu_preserves_count_labels_and_button_states(tk_root, settings, tmp_path):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    result = _result(tmp_path, count=2)
    with Path(result["csv"]).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    app._task_kind = "open"
    app._finished(result, rows, False)
    menu = app.result_actions_menu
    tk_root.tk.call(menu.cget("postcommand"))
    assert menu.entrycget(0, "label") == "勾选当前筛选的 2 个"
    menu.invoke(0)
    assert len(app._checked_files) == 2
    menu.invoke(1)
    assert not app._checked_files
    app.open_output_button.configure(state="disabled")
    tk_root.tk.call(menu.cget("postcommand"))
    assert menu.entrycget(3, "state") == "disabled"


def test_result_filter_scrolls_when_pointer_is_over_its_controls(tk_root, settings):
    tk_root.tk.call("tk", "scaling", 1.5)
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    tk_root.geometry("820x690+30+30")
    tk_root.deiconify()
    app.notebook.select(app.results_tab)
    tk_root.update()
    app.show_filters.set(True)
    app._toggle_result_filters()
    tk_root.update()
    filters = app.mode_combo.master
    canvas = filters.master
    label = next(widget for widget in filters.winfo_children() if isinstance(widget, gui.ttk.Label))
    assert canvas.yview()[1] < 1

    before = canvas.yview()
    label.event_generate("<Button-5>")
    tk_root.update()
    assert canvas.yview()[0] > before[0]
    before = canvas.yview()
    app.mode_combo.event_generate("<MouseWheel>", delta=-120)
    tk_root.update()
    assert canvas.yview()[0] > before[0]
    assert app.mode_filter.get() == "全部"


def test_minimum_result_window_keeps_real_preview_canvas_visible_after_escape(tk_root, settings, tmp_path, monkeypatch):
    from adsorption_support.embedded_viewer import EmbeddedPreview

    # Exercise the real preview's controls and Canvas; only omit the VTK
    # worker and structure parsing, which do not decide Tk layout.
    monkeypatch.setattr(EmbeddedPreview, "load", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(gui, "make_embedded_preview", EmbeddedPreview)
    tk_root.tk.call("tk", "scaling", 1.5)
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    result = _result(tmp_path, count=2)
    with Path(result["csv"]).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    app._task_kind = "open"
    app._finished(result, rows, False)
    tk_root.geometry("820x690+30+30")
    tk_root.deiconify()
    app.notebook.select(app.results_tab)
    tk_root.update()
    assert app.embedded_preview.canvas.winfo_height() >= 160
    assert app.embedded_preview.canvas.winfo_width() >= 280
    preview = app.embedded_preview
    toolbar, = preview.grid_slaves(row=2, column=0)

    def visible_controls():
        return [control for group in toolbar.winfo_children() for control in group.winfo_children()
                if isinstance(control, (gui.ttk.Button, gui.ttk.Menubutton, gui.ttk.Checkbutton)) and control.winfo_viewable()]

    views, display = visible_controls()
    assert (views.cget("text"), display.cget("text")) == ("视角", "显示")
    view_menu = views.nametowidget(str(views.cget("menu")))
    display_menu = display.nametowidget(str(display.cget("menu")))
    view_menu.invoke("侧视")
    assert preview.get_state()["view"] == "side"
    display_menu.invoke("编号")
    assert preview.get_state()["display"]["show_labels"]
    assert not preview.info.winfo_viewable()
    display_menu.invoke("结构与操作说明")
    tk_root.update()
    assert preview.info.winfo_viewable()
    display_menu.invoke("结构与操作说明")
    for sash in (260, 350):
        app.browser_split.sashpos(0, sash)
        tk_root.update()
        saved_sash = app.browser_split.sashpos(0)
        app.toggle_preview_size()
        tk_root.update()
        assert app.embedded_preview.canvas.winfo_height() >= 100
        app._browser_key("Escape")
        tk_root.update()
        assert app.embedded_preview.canvas.winfo_height() >= 160
        assert app.tree.winfo_height() >= 80
        assert abs(app.browser_split.sashpos(0) - saved_sash) <= 1
        assert app.preview_frame.winfo_rootx() >= app.table_frame.winfo_rootx() + app.table_frame.winfo_width()
        assert app.preview_frame.winfo_width() < app.browser_split.winfo_width()
        assert app.preview_frame.winfo_height() <= app.browser_split.winfo_height()
        right = preview.winfo_rootx() + preview.winfo_width()
        for control in visible_controls():
            assert control.winfo_width() >= control.winfo_reqwidth(), control.cget("text")
            assert control.winfo_rootx() + control.winfo_width() <= right, control.cget("text")
    tk_root.geometry("1240x840+30+30")
    tk_root.update()
    assert len(visible_controls()) == 9
    assert preview.get_state()["display"]["show_labels"]


def test_worker_progress_and_result_table_use_the_main_loop(tk_root, settings, tmp_path):
    main_thread = threading.get_ident()
    result = _result(tmp_path)
    callback_threads = []

    def generate(**kwargs):
        callback_threads.append(threading.get_ident())
        kwargs["log"]("Sample generation message")
        kwargs["progress"](2, 2, result["stats"])
        return result

    app = gui.create_app(tk_root, generate, settings)
    app.start()
    _drain_until_finished(tk_root, app)
    assert callback_threads and callback_threads[0] != main_thread
    assert app.stats_text["accepted"].get() == "1"
    assert app.stats_text["duplicate"].get() == "1"
    row = dict(zip(app.tree.cget("columns"), app.tree.item("0", "values")))
    assert row["file"] == "POSCAR_0001"
    assert (row["site"], row["site_index"], row["anchor"]) == ("ontop", "3", "1 (C)")
    assert (row["conformer"], row["azimuth"], row["tilt"], row["roll"], row["height"], row["distance"]) == ("2", "90.0", "45.0", "180.0", "2.00", "2.035")
    assert app.tree.cget("xscrollcommand")
    assert "生成完成" in app.status.get()
    assert Path(app.result["output"]).is_dir()


def test_inline_viewer_starts_on_first_row_keeps_surface_camera_and_supports_keyboard_selection(tk_root, settings, tmp_path):
    result = _result(tmp_path, count=2)
    # Update the fixture CSV with side and candidate identity for reload-safe rows.
    with Path(result["csv"]).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0].update(surface_side="top", candidate_id="1")
    rows[1].update(surface_side="top", candidate_id="2")
    with Path(result["csv"]).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    app = gui.create_app(tk_root, lambda **_kwargs: result, settings)
    app.start()
    _drain_until_finished(tk_root, app)
    time.sleep(0.1)
    tk_root.update()

    assert app.tree.selection() == ("0",)
    assert len(app.embedded_preview.loads) == 1
    assert app.embedded_preview.loads[-1][0].name == "POSCAR_0001"
    first_camera = app.embedded_preview.loads[-1][2]
    app._browser_key("Down")
    time.sleep(0.1)
    tk_root.update()
    assert app.tree.selection() == ("1",)
    assert app.embedded_preview.loads[-1][0].name == "POSCAR_0002"
    assert app.embedded_preview.loads[-1][2] == first_camera

    app._browser_key("space")
    assert app._checked_files == {"POSCAR_0002"}
    assert app.tree.set("1", "checked") == "☑"
    app._save_browser_state()
    saved = gui.load_browser_state(result["output"])
    assert saved["checked_files"] == ["POSCAR_0002"]
    assert saved["current_file"] == "POSCAR_0002"

    app.toggle_preview_size()
    assert app._expanded_preview and app.embedded_preview.expanded
    app._browser_key("Escape")
    assert not app._expanded_preview and not app.embedded_preview.expanded
    assert app.tree.selection() == ("1",)


def _read_rows_for_test(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_empty_screening_result_has_its_own_status(tk_root, settings, tmp_path):
    result = _result(tmp_path, status="no_valid_candidates", count=0)
    app = gui.create_app(tk_root, lambda **_kwargs: result, settings)
    app.start()
    _drain_until_finished(tk_root, app)
    assert "无通过筛选的构型" in app.status.get()
    assert "无通过筛选的构型" in app.progress_text.get()
    assert "生成完成" not in app.status.get()
    assert not app.tree.get_children()
    assert not app.running


def test_cancel_keeps_partial_results_visible(tk_root, settings, tmp_path):
    result = _result(tmp_path, status="cancelled", count=1)

    def generate(**kwargs):
        assert kwargs["cancel_event"].wait(3), "Cancel event was not delivered"
        return result

    app = gui.create_app(tk_root, generate, settings)
    app.start()
    app.cancel()
    _drain_until_finished(tk_root, app)
    assert app.cancel_event.is_set()
    assert app.status.get() == "已取消，保留 1 个构型。"
    assert len(app.tree.get_children()) == 1
    assert app.result["files"] == result["files"]


def test_backend_failure_before_a_round_is_written_exposes_retry(tk_root, settings, tmp_path, monkeypatch):
    result = _result(tmp_path)
    result["backend"] = {"status": "failed", "error": "本地模型加载失败"}
    retry = Mock()
    monkeypatch.setattr(gui.AdsorptionApp, "retry_backend", retry)
    app = gui.create_app(tk_root, lambda **_kwargs: result, settings)
    app.start()
    _drain_until_finished(tk_root, app)
    assert app.result["files"] == result["files"] and len(app.tree.get_children()) == 1
    assert "本地模型加载失败" in app.recovery_text.get()
    assert app.recovery_bar.winfo_manager() == "grid" and not app.catalog_bar.winfo_manager()
    assert app.recovery_button.cget("text") == "重试后处理"
    app.recovery_button.invoke()
    retry.assert_called_once_with()


def test_backend_recovery_targets_selected_checkpoint_and_keeps_live_checks(tk_root, settings, tmp_path, monkeypatch):
    from adsorption_support.backend_config import STAGED_SCREENING_VERSION
    from adsorption_support.result_selection import load_run
    from adsorption_support.tests.test_result_selection import make_run

    root, rows = make_run(tmp_path)
    completed, older, latest = "refinement_01", "refinement_02", "refinement_03"
    for round_id, status in ((completed, "completed"), (older, "cancelled"), (latest, "failed")):
        manifest = root / round_id / "backend.json"
        manifest.parent.mkdir()
        manifest.write_text(json.dumps({"version": STAGED_SCREENING_VERSION, "model_mode": "screen_relax",
                                        "status": status, "settings": {}, "input_identity": "0" * 64}), encoding="utf-8")
    metadata_path = root / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["backend_refinement"] = {"manifest": f"{completed}/backend.json", "status": "completed"}
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    resumed = []

    def resume(output, *, source_round, cancel_event, **_kwargs):
        resumed.append((Path(output), source_round))
        assert cancel_event.wait(4)

    monkeypatch.setattr("adsorption_support.staged_screening.resume_result", resume)
    app = gui.create_app(tk_root, lambda **_kwargs: None, settings)
    app._run_selection_task("open", lambda: load_run(root))
    _drain_until_finished(tk_root, app)
    assert app.result["active_refinement"] == completed
    assert latest in app.recovery_text.get()
    app.refinement_filter.set(completed)
    app._refinement_changed()
    assert not app.recovery_bar.winfo_manager()
    app.refinement_filter.set(older)
    app._refinement_changed()
    assert older in app.recovery_text.get()
    assert app.recovery_button.cget("text") == "继续此轮筛选"
    app.recovery_button.invoke()
    assert app.cancel_button.winfo_manager() == "pack"
    app._browser_key("space")
    app.note_text.set("恢复运行期间新增的备注")
    app.cancel_button.invoke()
    _drain_until_finished(tk_root, app)
    assert resumed == [(root.resolve(), f"{older}/backend.json")]
    assert app._checked_files == {rows[0]["file"]}
    assert app._notes[rows[0]["file"]] == "恢复运行期间新增的备注"
    assert app.refinement_filter.get() == older
    assert not app.cancel_button.winfo_manager()


def test_result_table_keeps_same_site_orientation_differences_visible(tk_root, settings):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    common = {"site_type": "bridge", "site_index": "8", "anchor_index": "2", "anchor_element": "O", "height": "1.8", "min_surface_distance": "1.802345"}
    app._result_rows = [
        dict(common, file="first.vasp", azimuth="0.0", tilt="45.0", roll="90.0"),
        dict(common, file="second.vasp", azimuth="90.0", tilt="135.0", roll="180.0"),
        {"file": "old_manifest.vasp", "site_type": "ontop", "anchor_index": 1},
    ]
    app._show_page(0)
    columns = app.tree.cget("columns")
    first = dict(zip(columns, app.tree.item("0", "values")))
    second = dict(zip(columns, app.tree.item("1", "values")))
    assert (first["site"], first["site_index"], first["anchor"]) == (second["site"], second["site_index"], second["anchor"]) == ("bridge", "8", "2 (O)")
    assert (first["azimuth"], first["tilt"], first["roll"]) == ("0.0", "45.0", "90.0")
    assert (second["azimuth"], second["tilt"], second["roll"]) == ("90.0", "135.0", "180.0")
    assert (first["height"], first["distance"]) == (second["height"], second["distance"]) == ("1.80", "1.802")
    old = dict(zip(columns, app.tree.item("2", "values")))
    assert old["file"] == "old_manifest.vasp" and old["site"] == "ontop" and old["anchor"] == "1"
    assert old["mode"] == old["contacts"] == "" and old["flags"] == "0"


def test_result_mode_and_environment_filters_preserve_members_and_contact_details(tk_root, settings, tmp_path):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    for filename in ("first.vasp", "second.vasp", "third.vasp"):
        (tmp_path / filename).write_text("fixture", encoding="utf-8")
    contacts = [
        {"molecule_index": 0, "surface_index": 0, "image": [0, 0, 0], "target_distance": 2.05, "interval": [1.8, 2.3], "contact_type": "covalent"},
        {"molecule_index": 0, "surface_index": 0, "image": [1, 0, 0], "target_distance": 2.05, "interval": [1.8, 2.3], "contact_type": "covalent"},
    ]
    app.result = {"output": str(tmp_path)}
    app._result_rows = [
        {"file": "first.vasp", "binding_mode": "single_bridge", "anchor_indices": "[1]", "local_environment": "Cu terrace", "expected_contacts": json.dumps(contacts), "flags": '["short_expected_contact","rare_environment"]', "placement_score": "0.123456", "repair_of": "candidate-1"},
        {"file": "second.vasp", "binding_mode": "chelating", "anchor_indices": "[1,3]", "local_environment": "Cu step", "expected_contacts": "[]", "flags": "[]"},
        {"file": "third.vasp", "binding_mode": "single_bridge", "anchor_indices": "[2]", "local_environment": "Cu step", "expected_contacts": "[]", "flags": "[]"},
    ]
    original = [dict(row) for row in app._result_rows]
    app._refresh_result_filters()
    app._show_page(0)
    columns = app.tree.cget("columns")
    first = dict(zip(columns, app.tree.item("0", "values")))
    assert first["mode"] == "single_bridge" and first["anchors"] == "[1]"
    assert first["contacts"] == "a1→s1[0,0,0] 2.05 Å; a1→s1[1,0,0] 2.05 Å"
    assert first["flags"] == "2" and first["score"] == "0.123"
    assert "single_bridge" in app.mode_combo.cget("values")
    assert "Cu step" in app.environment_combo.cget("values")
    app.tree.selection_set("0")
    app._selection_changed()
    assert "short_expected_contact" in app.result_detail.get()
    assert "candidate-1" in app.result_detail.get()
    assert '"image":[1,0,0]' in app.result_detail.get()

    app.mode_filter.set("single_bridge")
    app.environment_filter.set("Cu step")
    app._show_page(0)
    assert app.tree.get_children() == ("2",)
    app.tree.selection_set("2")
    assert app._selected_path() == tmp_path / "third.vasp"
    assert "显示 1 / 3" in app.page_text.get()
    assert app._result_rows == original  # Browsing neither merges nor deletes candidates.
    app.mode_filter.set("全部")
    app.environment_filter.set("全部")
    app._show_page(0)
    assert app.tree.get_children() == ("0", "1", "2")


def test_result_sorting_is_saved_and_reapplied_when_run_is_reopened(tk_root, settings, tmp_path):
    result = _result(tmp_path, count=3)
    rows = [
        {"file": "POSCAR_0001", "candidate_id": 1, "min_surface_distance": 2.4},
        {"file": "POSCAR_0002", "candidate_id": 2, "min_surface_distance": 1.8},
        {"file": "POSCAR_0003", "candidate_id": 3, "min_surface_distance": 2.1},
    ]
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    app.result = result
    app._result_rows = list(rows)
    app._show_page(0)

    app.sort_results("distance")
    assert [app._result_rows[index]["file"] for index in range(3)] == [
        "POSCAR_0002", "POSCAR_0003", "POSCAR_0001"
    ]
    app._save_browser_state()
    state = gui.load_browser_state(result["output"])
    assert state["sort_column"] == "distance"
    assert state["sort_reverse"] is False

    # Simulate reopening the same result directory, where manifest rows are
    # read in their original order.  _finished must restore the saved order.
    app._finished(result, list(reversed(rows)), False)
    assert [row["file"] for row in app._result_rows] == [
        "POSCAR_0002", "POSCAR_0003", "POSCAR_0001"
    ]


def test_v3_approximate_grouping_status_does_not_claim_member_deletion(tk_root, settings, tmp_path):
    result = _result(tmp_path)
    settings["similarity_tol"] = "0.2"
    app = gui.create_app(tk_root, lambda **_kwargs: result, settings)
    app.start()
    _drain_until_finished(tk_root, app)
    assert "保留 1 个构型" in app.status.get()
    assert "近似仅归组" in app.progress_text.get()
    assert "代表构型" not in app.status.get()


def test_preview_starts_clean_and_preserves_surface_geometry(tk_root, settings, tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("matplotlib")
    core = pytest.importorskip("pymatgen.core")
    vasp = pytest.importorskip("pymatgen.io.vasp.inputs")
    # Deliberately tilt the input cell: viewing coordinates must level the slab.
    angle = np.radians(35)
    rotation = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
    original_coords = np.array([[1, 1, 5], [5, 1, 5], [1, 5, 5], [5, 5, 5], [3, 3, 7], [1.8, 3, 7], [4.2, 3, 7]])
    structure = core.Structure(
        core.Lattice(np.diag([7, 7, 30]) @ rotation.T),
        ["Cu"] * 4 + ["C", "O", "O"],
        original_coords @ rotation.T,
        coords_are_cartesian=True,
    )
    path = tmp_path / "POSCAR_preview"
    vasp.Poscar(structure).write_file(path)
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"adsorbate_poscar_indices": [5, 6, 7]}), encoding="utf-8")
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    app.result = {"output": str(tmp_path), "metadata": str(metadata)}
    app._result_rows = [{"file": path.name, "anchor_index": 1, "anchor_poscar_index": 5, "site_type": "ontop"}]
    app._show_page(0)
    app.tree.selection_set("0")
    preview = app.open_preview(path)
    preview.withdraw()
    canvas = preview.figure_canvas
    canvas.draw()
    axes = preview.figure.axes[0]
    assert all(not variable.get() for variable in preview.preview_options.values())
    assert not axes._draw_grid
    assert all(not axis.pane.get_visible() and not axis.line.get_visible() for axis in (axes.xaxis, axes.yaxis, axes.zaxis))
    assert all(len(ticks) == 0 for ticks in (axes.get_xticks(), axes.get_yticks(), axes.get_zticks()))
    assert len(axes.lines) == 12 and all(not line.get_visible() for line in axes.lines)
    assert np.ptp(preview.preview_coordinates[:4, 2]) < 1e-8
    np.testing.assert_allclose(
        np.linalg.norm(preview.preview_coordinates[:, None] - preview.preview_coordinates, axis=-1),
        np.linalg.norm(original_coords[:, None] - original_coords, axis=-1),
        atol=1e-8,
    )
    limits = np.array([axes.get_xlim(), axes.get_ylim(), axes.get_zlim()])
    display_ranges = np.ptp(limits, axis=1)
    assert display_ranges[2] < 5  # Focus on atoms instead of the 30 Å vacuum cell.
    aspect_ratios = axes.get_box_aspect() / display_ranges
    np.testing.assert_allclose(aspect_ratios, [aspect_ratios[0]] * 3)
    renderer = canvas.get_renderer()
    assert axes.legend_.get_window_extent(renderer).x0 >= axes.get_window_extent(renderer).x1
    assert {"Adsorbate", "Binding atom"} <= set(axes.get_legend_handles_labels()[1])
    output = tmp_path / "preview.png"
    preview.save_preview_png(output)
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    for variable in preview.preview_options.values():
        variable.set(True)
    preview.refresh_preview()
    canvas.draw()
    assert axes._draw_grid
    assert all(line.get_visible() for line in axes.lines)
    assert all(len(ticks) > 0 for ticks in (axes.get_xticks(), axes.get_yticks(), axes.get_zticks()))
    assert axes.get_zlim()[1] - axes.get_zlim()[0] > 25
    assert all(not axis.pane.get_visible() for axis in (axes.xaxis, axes.yaxis, axes.zaxis))
    preview.destroy()
    tk_root.update()


def test_native_preview_passes_selected_structure_metadata_and_poscar_anchor(tk_root, settings, tmp_path, monkeypatch):
    directory = tmp_path / "run with 空格"
    directory.mkdir()
    path = directory / "POSCAR_0001"
    path.write_text("No viewer process will read this fixture.\n", encoding="utf-8")
    metadata = directory / "metadata.json"
    metadata.write_text("{}", encoding="utf-8")
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    app.result = {"output": str(directory), "metadata": str(metadata)}
    app._result_rows = [{"file": path.name, "site_type": "bridge", "anchor_index": 2, "anchor_poscar_index": 5}]
    app._show_page(0)
    app.tree.selection_set("0")
    original_find_spec = gui.importlib.util.find_spec
    monkeypatch.setattr(
        gui.importlib.util,
        "find_spec",
        lambda name, *args: object() if name in {"PySide6", "vtkmodules"} else original_find_spec(name, *args),
    )
    process = Mock()
    process.poll.return_value = None
    popen = Mock(return_value=process)
    monkeypatch.setattr(gui.subprocess, "Popen", popen)
    fallback = Mock()
    monkeypatch.setattr(app, "open_preview", fallback)

    app.preview_selected()

    popen.assert_called_once()
    command, = popen.call_args.args
    assert command == [
        gui.sys.executable, "-m", "adsorption_support.viewer",
        "--poscar", str(path.resolve()),
        "--metadata", str(metadata.resolve()),
        "--anchor", "5",  # Already the one-based index in the grouped POSCAR.
    ]
    kwargs = popen.call_args.kwargs
    assert Path(kwargs["cwd"]) == Path(gui.__file__).resolve().parent.parent
    assert kwargs["stderr"] == gui.subprocess.STDOUT
    assert not kwargs.get("shell", False)
    assert all(kwargs["env"][name] == "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"))
    assert kwargs["env"]["VTK_SMP_MAX_THREADS"] == "2"
    assert kwargs["env"] is not gui.os.environ
    log_path = Path(kwargs["stdout"].name)
    assert log_path.parent == path.parent
    assert log_path.name.startswith("viewer-") and log_path.suffix == ".log"
    assert log_path.is_file()
    assert kwargs["stdout"].closed  # Popen retains the descriptor in its own process.
    assert "球棍视图" in app.status.get()
    fallback.assert_not_called()


def test_native_preview_can_launch_without_metadata_or_anchor(tk_root, settings, tmp_path, monkeypatch):
    path = tmp_path / "POSCAR_no_metadata"
    path.write_text("No real process is launched.\n", encoding="utf-8")
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    process = Mock()
    process.poll.return_value = None
    popen = Mock(return_value=process)
    monkeypatch.setattr(gui.subprocess, "Popen", popen)

    assert app.open_native_preview(path) is process

    assert popen.call_args.args[0] == [gui.sys.executable, "-m", "adsorption_support.viewer", "--poscar", str(path.resolve())]
    assert Path(popen.call_args.kwargs["cwd"]) == Path(gui.__file__).resolve().parent.parent


@pytest.mark.parametrize("missing_package", ["PySide6", "vtkmodules"])
def test_preview_falls_back_when_native_dependency_is_missing(tk_root, settings, tmp_path, monkeypatch, missing_package):
    result = _result(tmp_path)
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    app.result = result
    app._result_rows = [{"file": "POSCAR_0001", "site_type": "ontop", "anchor_index": 1}]
    app._show_page(0)
    app.tree.selection_set("0")
    original_find_spec = gui.importlib.util.find_spec

    def find_spec(name, *args):
        if name in {"PySide6", "vtkmodules"}:
            return None if name == missing_package else object()
        return original_find_spec(name, *args)

    monkeypatch.setattr(gui.importlib.util, "find_spec", find_spec)
    fallback, native, popen = Mock(), Mock(), Mock()
    monkeypatch.setattr(app, "open_preview", fallback)
    monkeypatch.setattr(app, "open_native_preview", native)
    monkeypatch.setattr(gui.subprocess, "Popen", popen)

    app.preview_selected()

    fallback.assert_called_once_with(Path(result["output"]) / "POSCAR_0001")
    native.assert_not_called()
    popen.assert_not_called()
    assert "使用简化预览" in app.log_text.get("1.0", "end")


class _OwnedViewerProcess:
    """A controllable process; terminate/kill never affect the test machine."""

    def __init__(self):
        self.returncode = None
        self.terminate = Mock()
        self.kill = Mock()
        self.wait = Mock(side_effect=AssertionError("The GUI must never block in Popen.wait"))

    def poll(self):
        return self.returncode


@pytest.fixture
def owned_viewers(monkeypatch):
    processes = []

    def launch(*_args, **_kwargs):
        assert not any(process.poll() is None for process in processes), "Two native viewers overlapped"
        process = _OwnedViewerProcess()
        processes.append(process)
        return process

    popen = Mock(side_effect=launch)
    monkeypatch.setattr(gui.subprocess, "Popen", popen)
    return processes, popen


def test_native_viewer_reuses_same_request_and_keeps_only_latest_replacement(tk_root, settings, tmp_path, owned_viewers):
    processes, popen = owned_viewers
    paths = [tmp_path / f"POSCAR_{index}" for index in range(3)]
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    first = app.open_native_preview(paths[0])
    assert app.open_native_preview(paths[0]) is first
    popen.assert_called_once()
    first.terminate.assert_not_called()

    assert app.open_native_preview(paths[1]) is None
    assert app.open_native_preview(paths[2]) is None
    popen.assert_called_once()  # Replacement waits for the owned process to exit.
    first.terminate.assert_called_once()
    first.kill.assert_not_called()
    first.returncode = -15
    second = app._monitor_native_process()

    assert second is processes[1]
    assert popen.call_count == 2
    assert popen.call_args.args[0][-1] == str(paths[2].resolve())
    assert sum(process.poll() is None for process in processes) == 1
    first.wait.assert_not_called()


def test_stalled_native_viewer_is_killed_after_two_seconds_before_replacement(tk_root, settings, tmp_path, owned_viewers, monkeypatch):
    processes, popen = owned_viewers
    clock = [10.0]
    monkeypatch.setattr(gui.time, "monotonic", lambda: clock[0])
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    first = app.open_native_preview(tmp_path / "POSCAR_old")
    app.open_native_preview(tmp_path / "POSCAR_new")
    clock[0] = 11.99
    app._monitor_native_process()
    first.kill.assert_not_called()
    clock[0] = 12.01
    app._monitor_native_process()
    first.kill.assert_called_once()
    popen.assert_called_once()  # kill was sent, but poll has not confirmed exit.
    app._monitor_native_process()
    first.kill.assert_called_once()
    first.returncode = -9
    app._monitor_native_process()
    assert popen.call_count == 2
    assert sum(process.poll() is None for process in processes) == 1
    first.wait.assert_not_called()


def test_close_viewer_button_suppresses_expected_nonzero_exit(tk_root, settings, tmp_path, owned_viewers, monkeypatch):
    _processes, popen = owned_viewers
    error_dialog = Mock()
    monkeypatch.setattr(gui.messagebox, "showerror", error_dialog)
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    process = app.open_native_preview(tmp_path / "POSCAR_owned")
    assert str(app.close_viewer_button.cget("state")) == "normal"
    app.close_viewer_button.invoke()
    process.terminate.assert_called_once()
    process.returncode = -15
    app._monitor_native_process()
    app._monitor_native_process()
    assert app._native_process is None
    assert str(app.close_viewer_button.cget("state")) == "disabled"
    assert "已关闭" in app.status.get()
    error_dialog.assert_not_called()
    popen.assert_called_once()
    process.wait.assert_not_called()


def test_closing_gui_cancels_pending_preview_and_cleans_owned_timers(tk_root, settings, tmp_path, owned_viewers, monkeypatch):
    _processes, popen = owned_viewers
    clock = [1.0]
    monkeypatch.setattr(gui.time, "monotonic", lambda: clock[0])
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    process = app.open_native_preview(tmp_path / "POSCAR_old")
    app.open_native_preview(tmp_path / "POSCAR_pending")
    poll_id = app._poll_id
    # Keep this fixture's Tk root alive so its teardown can verify callback errors.
    with monkeypatch.context() as patch:
        destroy = Mock()
        patch.setattr(tk_root, "destroy", destroy)
        app.close()
        destroy.assert_not_called()
        assert app._native_pending is None
        process.terminate.assert_called_once()
        clock[0] = 3.1
        app._monitor_native_process()
        process.kill.assert_called_once()
        process.returncode = -9
        app._monitor_native_process()
        destroy.assert_called_once()
        assert app._destroyed
        assert app._native_poll_id is None
        assert poll_id not in tk_root.tk.splitlist(tk_root.tk.call("after", "info"))
    popen.assert_called_once()
    process.wait.assert_not_called()


def test_unexpected_viewer_failure_is_reported_only_once(tk_root, settings, tmp_path, owned_viewers, monkeypatch):
    error_dialog = Mock()
    monkeypatch.setattr(gui.messagebox, "showerror", error_dialog)
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    process = app.open_native_preview(tmp_path / "POSCAR_crash")
    process.returncode = 3
    app._monitor_native_process()
    app._monitor_native_process()
    error_dialog.assert_called_once()
    assert "退出码：3" in error_dialog.call_args.args[1]
    assert app._native_process is None


def test_closing_gui_waits_for_cancelled_generation_and_owned_viewer(tk_root, settings, tmp_path, owned_viewers, monkeypatch):
    app = gui.create_app(tk_root, lambda **_kwargs: {}, settings)
    process = app.open_native_preview(tmp_path / "POSCAR_owned")
    app._set_running(True)
    with monkeypatch.context() as patch:
        destroy = Mock()
        patch.setattr(tk_root, "destroy", destroy)
        app.close()
        assert app.cancel_event.is_set()
        process.terminate.assert_called_once()
        process.returncode = -15
        app._monitor_native_process()
        destroy.assert_not_called()  # The generation callback still has to finish.
        result = _result(tmp_path, status="cancelled", count=1)
        app._finished(result, [], True)
        destroy.assert_called_once()
        assert app._destroyed
        assert app._native_process is None
        assert app.task_store.load()["desktop"]["result"] == result["output"]


def _curation_source(tmp_path):
    source = tmp_path / "source existing results"
    source.mkdir()
    (source / "metadata.json").write_text('{"existing": true}\n', encoding="utf-8")
    (source / "POSCAR_keep").write_bytes(b"source structure must stay unchanged\n")
    return source


def _mock_curation_module(monkeypatch, callback):
    module = ModuleType("adsorption_support.curation")
    module.curate_run = callback
    monkeypatch.setitem(gui.sys.modules, "adsorption_support.curation", module)


def test_curate_existing_uses_background_queue_without_a_valid_poscar(tk_root, settings, tmp_path, monkeypatch):
    source = _curation_source(tmp_path)
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    result = _result(tmp_path)
    result["stats"]["similarity"] = 1
    main_thread = threading.get_ident()
    callback_calls = []

    def curate(source, tolerance=0.2, output=None, log=None, cancel_event=None, progress=None):
        callback_calls.append((threading.get_ident(), source, tolerance, output))
        assert not cancel_event.is_set()
        log("近似归组记录测试")
        progress(2, 2, result["stats"])
        return result

    _mock_curation_module(monkeypatch, curate)
    browse = Mock(return_value=str(source))
    monkeypatch.setattr(gui.filedialog, "askdirectory", browse)
    generate = Mock()
    settings["poscar"] = str(tmp_path / "no-such-POSCAR")
    settings["similarity_tol"] = "0.20"
    app = gui.create_app(tk_root, generate, settings)

    app.curate_button.invoke()
    _drain_until_finished(tk_root, app)

    assert len(callback_calls) == 1
    thread_id, passed_source, tolerance, output = callback_calls[0]
    assert thread_id != main_thread
    assert passed_source == str(source.resolve())
    assert tolerance == 0.2 and output is None
    assert browse.call_args.kwargs["mustexist"] is True
    assert app.stats_text["similarity"].get() == "1"
    assert app.status.get() == "精简完成，保留 1 个代表构型（近似归组 1 个）。"
    assert app.result is result
    assert app.tree.item("0", "values")[0] == "POSCAR_0001"
    assert "近似归组记录测试" in app.log_text.get("1.0", "end")
    assert {path.name: path.read_bytes() for path in source.iterdir()} == before
    generate.assert_not_called()


def test_curating_existing_results_can_cancel_and_prevents_duplicate_start(tk_root, settings, tmp_path, monkeypatch):
    source = _curation_source(tmp_path)
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    result = _result(tmp_path, status="cancelled", count=1)

    def curate(**kwargs):
        assert kwargs["cancel_event"].wait(3)
        return result

    _mock_curation_module(monkeypatch, curate)
    browse = Mock(return_value=str(source))
    monkeypatch.setattr(gui.filedialog, "askdirectory", browse)
    generate = Mock()
    settings["similarity_tol"] = "0.20"
    app = gui.create_app(tk_root, generate, settings)
    app.start_curation()
    assert app.running
    assert str(app.curate_button.cget("state")) == "disabled"
    app.start_curation()
    app.start()
    browse.assert_called_once()
    app.cancel()
    _drain_until_finished(tk_root, app)
    assert app.status.get() == "已取消，保留 1 个构型。"
    assert app.result["files"] == result["files"]
    assert {path.name: path.read_bytes() for path in source.iterdir()} == before
    assert str(app.curate_button.cget("state")) == "normal"
    generate.assert_not_called()


@pytest.mark.parametrize("tolerance", ["0", "-0.1", "nan", "bad"])
def test_existing_curation_requires_positive_finite_tolerance(tk_root, settings, tmp_path, monkeypatch, tolerance):
    source = _curation_source(tmp_path)
    monkeypatch.setattr(gui.filedialog, "askdirectory", Mock(return_value=str(source)))
    error = Mock()
    monkeypatch.setattr(gui.messagebox, "showerror", error)
    app = gui.create_app(tk_root, Mock(), settings)
    app.values["similarity_tol"].set(tolerance)
    app.start_curation()
    assert not app.running and app.worker is None
    error.assert_called_once()
    assert app.notebook.select() == str(app.enumeration_tab)
    assert (source / "metadata.json").is_file()


@pytest.mark.parametrize("selection", ["cancel", "without_metadata"])
def test_existing_curation_dialog_does_not_start_for_cancel_or_invalid_source(tk_root, settings, tmp_path, monkeypatch, selection):
    selected = "" if selection == "cancel" else str(tmp_path)
    monkeypatch.setattr(gui.filedialog, "askdirectory", Mock(return_value=selected))
    error = Mock()
    monkeypatch.setattr(gui.messagebox, "showerror", error)
    app = gui.create_app(tk_root, Mock(), settings)
    app.start_curation()
    assert not app.running and app.worker is None
    assert error.call_count == (0 if selection == "cancel" else 1)
