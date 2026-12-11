"""Workspaces bind to the same task settings and reveal input controls when needed."""

import pytest
from adsorption_support import gui, guided_setup
from adsorption_support.tests import test_gui as base


@pytest.fixture
def app(monkeypatch, tmp_path):
    defaults = base.settings.__wrapped__(tmp_path)
    for root in base.tk_root.__wrapped__(monkeypatch):
        instance = gui.create_app(root, lambda **kwargs: None, defaults)
        root.deiconify()
        root.update()
        yield instance


def test_reorganized_forms_keep_every_scientific_setting_unchanged(app):
    before = app.collect_config()
    for key in ("poscar", "adsorbate", "task_name", "output", "pipeline", "geometry_mode",
                "repeat", "molecular_charge", "molecular_multiplicity"):
        assert str(app._entries[key].cget("textvariable")) == str(app.values[key])
    for tab in app.notebook.tabs():
        app.notebook.select(tab)
        app.root.update()
    assert app.collect_config() == before
    assert not app._entries["pipeline"].winfo_ismapped()


def test_co_choices_disappear_after_user_explicitly_selects_the_species(app):
    app.notebook.select(app.basic_tab)
    app.values["adsorbate"].set("CO")
    app.root.update_idletasks()
    assert app.co_choices.winfo_ismapped()
    app.values["adsorbate"].set("name:CO")
    app.root.update_idletasks()
    assert not app.co_choices.winfo_ismapped()
    assert app.values["adsorbate"].get() == "name:CO"


def test_previous_cif_component_list_is_not_shown_for_a_different_input(app):
    app.notebook.select(app.basic_tab)
    app._component_path = "/data/中文 分子.cif"
    app._component_options = [{"component": 1}, {"component": 2}]
    app.values["adsorbate"].set(app._component_path)
    app.root.update_idletasks()
    assert app.component_area.winfo_ismapped()
    app.values["adsorbate"].set(app._component_path + "::component=2")
    app.root.update_idletasks()
    assert app.component_area.winfo_ismapped()
    app.values["adsorbate"].set("smiles:O")
    app.root.update_idletasks()
    assert not app.component_area.winfo_ismapped()


def test_revealing_region_options_keeps_selection_and_returns_to_substrate(app):
    app.values["surface_region_indices"].set("2,7")
    app.values["required_anchor_indices"].set("1,3")
    before = app._settings_snapshot()
    guided_setup.open_region_options(app)
    app.root.update_idletasks()
    assert app.region_options.winfo_ismapped()
    assert app.region_options_open.get()
    assert app.notebook.select() == str(app.site_tab)
    assert app._settings_snapshot() == before


def test_molecule_shortcuts_need_canvas_focus_and_keep_explicit_state(app):
    app.draw_molecule()
    root = app.root
    root.update()
    editor = app._molecule_editor
    record = {"symbol": "C", "x": 150, "y": 160, "charge": -1, "radicals": 1, "hydrogens": 0}
    editor.restore({"atoms": [record], "bonds": [], "anchors": [0]})
    editor.select({0})
    entry = app._entries["adsorbate"]
    entry.focus_force()
    root.update()
    entry.event_generate("<KeyPress-n>")
    root.update()
    assert editor.drawing["atoms"] == [record]
    editor.canvas.focus_force()
    root.update()
    editor.canvas.event_generate("<KeyPress-n>")
    root.update()
    assert editor.drawing["atoms"] == [{**record, "symbol": "N"}]
    assert editor.drawing["anchors"] == [0]
    editor.undo()
    assert editor.drawing["atoms"] == [record]
