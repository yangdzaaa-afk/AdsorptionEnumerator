"""Input selection/undo identity tests without a Tk or VTK interpreter."""

from unittest.mock import Mock

import pytest

from adsorption_support.gui import AdsorptionApp
from adsorption_support.input_selection import explicit_indices, mapped_input_index, selection_groups


class Value:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def application(kind="surface", mapping=(1, 2, 3)):
    app = object.__new__(AdsorptionApp)
    app.values = {name: Value(value) for name, value in {
        "poscar": "old POSCAR", "adsorbate": "name:CO2",
        "surface_region_indices": "", "anchors": "heavy", "required_anchor_indices": "",
        "molecular_charge": "", "molecular_multiplicity": "",
    }.items()}
    app._input_sources = {name: app.values[name].get() for name in ("poscar", "adsorbate")}
    app._applying_settings = False
    app._input_preview_kind = kind
    app._input_display_context = {"kind": kind, "input_indices": mapping}
    app._input_pick_undo = []
    app.region_options_open = Value(True)
    app.anchor_pick_mode = Value("允许结合（任选）")
    app.input_status = Value()
    app.status = Value()
    app.input_preview = Mock()
    app._molecule_editor = Mock()
    return app


def test_surface_selection_follows_explicit_mapping_after_reordering_and_expansion():
    context = {"kind": "surface", "input_indices": (7, 2, 7, 9, 2)}
    groups = selection_groups(context, {"surface_region_indices": "2,7"})
    assert groups == [{"kind": "surface_region", "indices": [1, 2, 3, 5]}]
    assert mapped_input_index(context, {"poscar_index": 5}) == 2


def test_molecule_required_anchors_have_priority_over_allowed_anchors():
    context = {"kind": "molecule", "input_indices": (3, 1, 4, 2)}
    groups = selection_groups(context, {"anchors": "1,2,3", "required_anchor_indices": "1,3"})
    assert groups == [{"kind": "allowed_anchor", "indices": [4]},
                      {"kind": "required_anchor", "indices": [1, 2]}]


@pytest.mark.parametrize("rule", ["heavy", "all", "HEAVY", ""])
def test_implicit_eligibility_rules_are_not_drawn_as_explicit_selections(rule):
    assert selection_groups({"kind": "molecule", "input_indices": (1, 2, 3)},
                            {"anchors": rule}) == []


@pytest.mark.parametrize("raw", ["1,x,3", "1,", "0", "-1", "1.5", "1,1", [True]])
def test_incomplete_or_invalid_index_text_does_not_create_partial_highlights(raw):
    assert explicit_indices(raw) is None
    assert selection_groups({"kind": "surface", "input_indices": (1, 2, 3)},
                            {"surface_region_indices": raw}) == []


def test_positive_indices_accept_the_same_common_integer_notation_as_the_editor():
    assert explicit_indices("01，+2 3") == (1, 2, 3)


def test_loading_scene_rejects_old_clicks_without_a_current_mapping():
    app = application()
    app._input_display_context = None
    app._input_atom_picked({"poscar_index": 2})
    assert app.values["surface_region_indices"].get() == ""
    assert not app._input_pick_undo
    assert "更新" in app.input_status.get()


def test_browsing_mode_does_not_mutate_the_selection():
    app = application(mapping=(8, 7, 6))
    app.region_options_open.set(False)
    app._input_atom_picked({"poscar_index": 2})
    assert app.values["surface_region_indices"].get() == ""
    assert "7" in app.input_status.get()


def test_pick_undo_and_clear_sync_the_entire_surface_group():
    app = application(mapping=(2, 1, 2, 1))
    app._input_atom_picked({"poscar_index": 3})
    assert app.values["surface_region_indices"].get() == "2"
    app.input_preview.set_selection.assert_called_with([{"kind": "surface_region", "indices": [1, 3]}])
    app.clear_input_pick()
    app.input_preview.set_selection.assert_called_with([])
    app.undo_input_pick()
    assert app.values["surface_region_indices"].get() == "2"
    app.input_preview.set_selection.assert_called_with([{"kind": "surface_region", "indices": [1, 3]}])


def test_third_required_anchor_is_rejected_without_mutating_or_adding_undo():
    app = application("molecule")
    app.anchor_pick_mode.set("必须同时结合")
    app.values["required_anchor_indices"].set("1,2")
    app._input_atom_picked({"poscar_index": 3})
    assert app.values["required_anchor_indices"].get() == "1,2"
    assert not app._input_pick_undo
    assert "2 个锚点" in app.input_status.get()
    app._input_atom_picked({"poscar_index": 2})
    assert app.values["required_anchor_indices"].get() == "1"


def test_surface_source_change_invalidates_only_surface_undo_identity():
    app = application()
    app.values["surface_region_indices"].set("2")
    app._input_pick_undo = [("surface_region_indices", "7"), ("anchors", "1,3")]
    app.values["poscar"].set("new POSCAR")
    app._input_source_changed("poscar")
    assert app.values["surface_region_indices"].get() == ""
    assert app._input_pick_undo == [("anchors", "1,3")]


def test_molecule_source_change_cannot_restore_previous_anchor_ids_with_undo():
    app = application("molecule")
    app._input_pick_undo = [("anchors", "3"), ("required_anchor_indices", "1,3"),
                            ("surface_region_indices", "5")]
    app.values["adsorbate"].set("name:water")
    app._input_source_changed("adsorbate")
    assert app._input_pick_undo == [("surface_region_indices", "5")]
    assert app.values["anchors"].get() == "heavy"
    assert app.values["required_anchor_indices"].get() == ""


def test_restoring_settings_preserves_values_but_invalidates_wrong_source_undo():
    app = application("molecule")
    app._applying_settings = True
    app._input_pick_undo = [("required_anchor_indices", "1,3")]
    app.values["adsorbate"].set("smiles:[OH-]")
    app.values["required_anchor_indices"].set("1")
    app.values["molecular_charge"].set("-1")
    app._input_source_changed("adsorbate")
    assert not app._input_pick_undo
    assert app.values["required_anchor_indices"].get() == "1"
    assert app.values["molecular_charge"].get() == "-1"


def test_empty_pick_and_old_preview_without_selection_api_are_harmless():
    app = application()
    app._input_atom_picked(None)
    app.input_preview = object()
    app._sync_input_selection()
