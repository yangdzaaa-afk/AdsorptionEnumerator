"""Surface identity, physical checks and readiness gates; no native Tk window."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Poscar

from adsorption_support import gui
from adsorption_support.input_preflight import prepare_surface_preview, surface_request_key


class Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def test_surface_check_key_tracks_file_changes_repeat_and_mode(tmp_path):
    path = tmp_path / "中文 无扩展名"
    path.write_text("first input", encoding="utf-8")
    original = surface_request_key(path, "1,1,1", "slab")
    assert original != surface_request_key(path, "2,2,1", "slab")
    assert original != surface_request_key(path, "1,1,1", "manual")
    path.write_text("changed input content", encoding="utf-8")
    assert original != surface_request_key(path, "1,1,1", "slab")


def test_expanded_preview_maps_every_written_atom_to_original_identity_and_constraints(tmp_path):
    example = Path(gui.__file__).parent / "examples/POSCAR_Cu111"
    slab = Poscar.from_file(example, check_for_potcar=False).structure
    slab.replace(1, "Ni")
    slab.replace(4, "Ag")
    flags = [[False] * 3 if index < 3 else [True] * 3 for index in range(len(slab))]
    slab.add_site_property("selective_dynamics", flags)
    source = tmp_path / "多元素 表面"
    Poscar(slab, sort_structure=False).write_file(source)
    result = prepare_surface_preview(source, (2, 2, 1), "slab", "bottom", tmp_path, 1)
    written = Poscar.from_file(result["path"], check_for_potcar=False).structure
    mapping = result["context"]["input_indices"]
    assert len(mapping) == len(written) == 4 * len(slab)
    assert result["check"]["ok"]
    for original in range(1, len(slab) + 1):
        assert mapping.count(original) == 4
    for index, original in enumerate(mapping):
        original -= 1
        assert written[index].specie == slab[original].specie
        assert np.array_equal(written[index].properties["selective_dynamics"], flags[original])
        delta = slab.lattice.get_fractional_coords(written[index].coords) - slab[original].frac_coords
        assert np.allclose(delta - np.round(delta), 0, atol=1e-8)


def test_bulk_stays_viewable_but_requires_explicit_manual_mode(tmp_path):
    slab = Structure(Lattice.cubic(3.6), ["Cu"] * 4,
                     [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    source = tmp_path / "bulk"
    Poscar(slab).write_file(source)
    rejected = prepare_surface_preview(source, (1, 1, 1), "slab", "top", tmp_path, 1)
    assert not rejected["check"]["ok"]
    assert "真空" in rejected["check"]["summary"]
    assert Path(rejected["path"]).is_file()
    assert not rejected["check"]["diagnostic"]["user_override"]
    explicit = prepare_surface_preview(source, (1, 1, 1), "manual", "top", tmp_path, 2)
    assert explicit["check"]["ok"]
    assert explicit["check"]["diagnostic"]["user_override"]
    assert "手动模式" in explicit["check"]["summary"]


def make_app(tmp_path):
    path = tmp_path / "surface"
    path.write_text("callback fixture", encoding="utf-8")
    app = SimpleNamespace(values={"poscar": Value(str(path)), "repeat": Value("1,1,1"),
                                  "geometry_mode": Value("slab"), "adsorbate": Value("name:CO2")},
                          _surface_validation={}, _surface_preview_revision=2, _closing=False,
                          _input_requested_kind="molecule", _refresh_start_state=Mock())
    app._surface_input_key = lambda: gui.AdsorptionApp._surface_input_key(app)
    return app


def test_late_surface_checks_cannot_authorize_a_different_input(tmp_path):
    app = make_app(tmp_path)
    key = app._surface_input_key()
    gui.AdsorptionApp._accept_surface_check(app, 1, key, {"ok": True})
    assert not app._surface_validation
    gui.AdsorptionApp._accept_surface_check(app, 2, key, {"ok": False, "summary": "invalid"})
    assert app._surface_validation["status"] == "error"
    assert app._input_requested_kind == "molecule"
    Path(app.values["poscar"].get()).write_text("different file contents", encoding="utf-8")
    gui.AdsorptionApp._accept_surface_check(app, 2, key, {"ok": True})
    assert app._surface_validation["status"] == "error"
    assert gui.AdsorptionApp._surface_generation_state(app)[0] == "pending"


@pytest.mark.parametrize("state", ["missing", "pending", "error", "ready"])
def test_start_button_requires_the_current_surface_to_pass(state):
    app = SimpleNamespace(resolver_callback=None, values={"adsorbate": Value("name:CO2")},
                          _surface_generation_state=lambda: (state, state),
                          _can_accept_drop=lambda: True, _molecule_issue=lambda: None,
                          _molecule_editor=SimpleNamespace(saving=False, _input_epoch=0,
                              _ketcher=SimpleNamespace(epoch=0, unreviewed=False)),
                          surface_check_text=Value(""), start_button=Mock(),
                          running=False, _selection_busy=False, _closing=False)
    gui.AdsorptionApp._refresh_start_state(app)
    assert app.start_button.configure.call_args.kwargs["state"] == ("normal" if state == "ready" else "disabled")


@pytest.mark.parametrize("state", ["pending", "error"])
def test_start_cannot_bypass_preflight_by_invoking_callback_directly(state):
    app = SimpleNamespace(_can_start_generation=lambda: True,
                          collect_config=lambda: {}, _surface_generation_state=lambda: (state, "check me"),
                          basic_tab="basic", notebook=Mock(), status=Value(""),
                          _queue_surface_preview=Mock(), _begin_task=Mock())
    gui.AdsorptionApp.start(app)
    app._begin_task.assert_not_called()
    assert app.status.get() == "check me"
    assert app._queue_surface_preview.call_count == (1 if state == "pending" else 0)


def test_only_latest_molecular_preview_can_set_hash_and_sdf_anchors(tmp_path):
    app = gui.AdsorptionApp.__new__(gui.AdsorptionApp)
    settings = dict(gui.DEFAULTS, poscar=str(Path(gui.__file__).parent / "examples/POSCAR_Cu111"),
                    adsorbate=str(tmp_path / "molecule.sdf"), output=str(tmp_path / "out"))
    for field in ("repeat", "azimuths", "tilts", "rolls", "distance_scales"):
        settings[field] = gui._display(settings[field])
    app.values = {k: Value(v) for k, v in settings.items()}
    app._identity_revision, app._closing = 2, False
    app._update_identity, app._update_molecule_action = Mock(), Mock()
    app._update_generation_inputs, app._refresh_start_state = Mock(), Mock()
    app.preview_molecule_input = Mock()
    app._apply_pending_site_scope = lambda: True
    app._settings_snapshot = lambda: {k: v.get() for k, v in app.values.items()}
    confirmed = {"path": settings["adsorbate"], "sha256": "a"*64, "size_bytes": 100}
    key = app._identity_key()
    app._accept_identity_preview(2, key, {"source_file_identity": confirmed, "sdf_anchors": [2]}, None)
    app._accept_identity_preview(1, key, {"source_file_identity": {}, "sdf_anchors": [1]}, None)
    app.preview_molecule_input.assert_called_once_with(show=False)
    app._surface_validation = {"status": "ready", "source_file_identity": {"sha256": "b"*64}}
    config = app.collect_config()
    assert config["confirmed_surface_file"] == app._surface_validation["source_file_identity"]
    assert config["confirmed_molecule_file"] == confirmed
    assert config["options"]["anchors"] == "2"
