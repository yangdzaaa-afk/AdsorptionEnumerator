"""Preparation contracts with fake widgets; no Tcl/Tk interpreter is created."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from adsorption_support import gui, guided_setup


class Variable:
    def __init__(self, _root=None, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class Widget:
    def __init__(self, parent=None, **options):
        self.parent = parent
        self.options = options
        self.visible = False
        self.bindings = {}
        self.commands = []

    def grid(self, **options):
        self.visible = True
        self.grid_options = options

    def grid_remove(self):
        self.visible = False

    def pack(self, **options):
        self.visible = True

    def columnconfigure(self, *_args, **_kwargs):
        pass

    def rowconfigure(self, *_args, **_kwargs):
        pass

    def bind(self, event, callback):
        self.bindings[event] = callback

    def configure(self, **options):
        self.options.update(options)

    def add_command(self, **options):
        self.commands.append(options)


class Preview(Widget):
    def __init__(self, parent=None, **options):
        super().__init__(parent, **options)
        self.canvas = Widget(self)
        self.info = Widget(self)


@pytest.fixture
def app(monkeypatch):
    for kind in ("Frame", "LabelFrame", "Label", "Entry", "Button", "Menubutton", "Combobox", "Radiobutton", "Checkbutton"):
        monkeypatch.setattr(guided_setup.ttk, kind, Widget)
    monkeypatch.setattr(guided_setup.tk, "Menu", Widget)
    monkeypatch.setattr(guided_setup.tk, "StringVar", Variable)
    monkeypatch.setattr(guided_setup.tk, "BooleanVar", Variable)
    monkeypatch.setattr(guided_setup.ttk, "Style", lambda *_args: Mock())
    monkeypatch.setattr(gui, "make_embedded_preview", Preview)
    values = {key: Variable(value=gui._display(value) if not isinstance(value, bool) else value)
              for key, value in gui.DEFAULTS.items()}
    value = SimpleNamespace(root=None, basic_form=Widget(), basic_tab=Widget(),
                            enumeration_tab=Widget(), notebook=Mock(), values=values,
                            _entries={}, _editable=[], _readonly=[], _legacy_widgets=[],
                            site_values={key: Variable(value=True) for key in ("ontop", "bridge", "hollow")},
                            identity_text=Variable(value="Full molecular source and identity"),
                            input_identity=Variable(value="CO₂ · 3 atoms"),
                            surface_check_text=Variable(value="Pending surface check"),
                            file_drop_text=Variable(value="Drop a file"),
                            effective_settings=Variable(value="Actual settings"),
                            effective_settings_short=Variable(value="Actual settings"),
                            _component_options=[], _component_path="")
    for name in ("open_existing", "run_example", "new_task", "reuse_task", "open_queue",
                 "save_settings", "load_settings", "_browse_poscar", "_browse_molecule",
                 "_choose_component", "preview_surface_input", "preview_molecule_input",
                 "_input_atom_picked", "_preview_error", "undo_input_pick", "clear_input_pick",
                 "return_to_generation_setting", "_browse_output", "open_recent",
                 "show_setting_changes", "copy_cli", "show_generation_summary",
                 "start_small_trial", "restore_full_settings", "show_surface_diagnostics",
                 "use_recommended_settings", "draw_molecule", "analyze_substrate_sites"):
        setattr(value, name, Mock())

    def entry(parent, _row, field, _label, _hint="", **_kwargs):
        widget = Widget(parent, textvariable=values[field])
        value._entries[field] = widget
        value._editable.append(widget)
        return widget

    def choice(parent, _row, field, _label, _choices):
        widget = entry(parent, _row, field, _label)
        value._readonly.append(widget)
        return widget

    value._entry = entry
    value._choice = choice
    return value


def snapshot(app):
    return deepcopy({key: variable.get() for key, variable in app.values.items()})


def test_reorganized_forms_keep_every_scientific_setting_unchanged(app):
    before = snapshot(app)
    guided_setup.build_preparation(app)
    guided_setup.build_advanced_inputs(app, Widget())
    assert snapshot(app) == before
    assert app._entries["poscar"].options["textvariable"] is app.values["poscar"]
    assert app._entries["adsorbate"].options["textvariable"] is app.values["adsorbate"]
    for field in ("task_name", "output", "pipeline", "geometry_mode", "repeat", "molecular_charge", "molecular_multiplicity", "height"):
        assert app._entries[field].options["textvariable"] is app.values[field]
    assert app.input_preview.canvas.options["width"] == 320
    assert app.input_preview.canvas.options["height"] == 300
    assert not app.region_options.visible
    assert not app.co_choices.visible
    assert not app.component_area.visible


def test_co_choices_disappear_after_user_explicitly_selects_the_species(app):
    guided_setup.build_preparation(app)
    app.values["adsorbate"].set("CO")
    guided_setup.refresh_input_context(app)
    assert app.co_choices.visible
    app.values["adsorbate"].set("name:CO")
    guided_setup.refresh_input_context(app)
    assert not app.co_choices.visible
    assert app.values["adsorbate"].get() == "name:CO"


def test_previous_cif_component_list_is_not_shown_for_a_different_input(app):
    guided_setup.build_preparation(app)
    app._component_path = "/data/中文 分子.cif"
    app._component_options = [{"component": 1}, {"component": 2}]
    app.values["adsorbate"].set(app._component_path)
    guided_setup.refresh_input_context(app)
    assert app.component_area.visible
    app.values["adsorbate"].set(app._component_path + "::component=2")
    guided_setup.refresh_input_context(app)
    assert app.component_area.visible
    app.values["adsorbate"].set("smiles:O")
    guided_setup.refresh_input_context(app)
    assert not app.component_area.visible


def test_revealing_region_options_keeps_selection_and_returns_to_preparation(app):
    guided_setup.build_preparation(app)
    app.values["surface_region_indices"].set("2,7")
    app.values["required_anchor_indices"].set("1,3")
    before = snapshot(app)
    guided_setup.open_region_options(app)
    assert app.region_options.visible
    assert app.region_options_open.get()
    app.notebook.select.assert_called_once_with(app.basic_tab)
    assert snapshot(app) == before
    guided_setup.refresh_input_context(app)
    assert "2,7" in app.selection_scope_text.get()
    assert "1,3" in app.selection_scope_text.get()


def test_legacy_height_is_available_only_for_the_selected_legacy_algorithm(app):
    guided_setup.build_preparation(app)
    guided_setup.build_advanced_inputs(app, Widget())
    assert not app.legacy_input_group.visible
    app.values["pipeline"].set("legacy_grid_v2")
    guided_setup.refresh_input_context(app)
    assert app.legacy_input_group.visible
    assert app.values["height"].get() == "2.0"
