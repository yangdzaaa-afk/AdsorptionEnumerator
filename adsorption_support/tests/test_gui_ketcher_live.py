"""Real macOS WebKit -> RDKit -> separate-process VTK synchronization."""

import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time

import pytest
from rdkit import Chem

from adsorption_support import gui
from adsorption_support.tests.test_gui_real_flow import wait_for
from adsorption_support.tk_lifecycle import MainThreadGC


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("clang"), reason="Native macOS WebKit host")
def test_live_2d_edits_input_replacement_invalid_drafts_and_anchor_round_trip(tmp_path):
    spec = importlib.util.spec_from_file_location("ae_linked_ui", Path(__file__).resolve().parents[2] / "adsorption-C.py")
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    failures = []
    with MainThreadGC() as guard:
        root = gui.tk.Tk()
        guard.attach(root)
        root.report_callback_exception = lambda *args: failures.append(str(args[1]))
        app = gui.create_app(root, program.generate, dict(gui.DEFAULTS, adsorbate="name:CO2", offline=True),
                             resolver_callback=program.resolve)
        root.geometry("1080x760")
        app.notebook.select(app.basic_tab)
        app.show_drawing()
        editor = app._molecule_editor
        panel = editor._ketcher

        def ready():
            return (not editor.busy and app._identity_ready_key == app._identity_key()
                    and app._input_contexts.get("molecule") and app.molecule_preview._image is not None)

        def draw(smiles):
            block = Chem.MolToMolBlock(Chem.MolFromSmiles(smiles), forceV3000=True)
            panel.view.evaluate("window.aeLoadKet(" + json.dumps(block) + ")")

        try:
            wait_for(root, lambda: panel.view is not None and panel.session.draft.is_file() and ready())
            draw("c1ccccc1")
            wait_for(root, lambda: app.values["adsorbate"].get().endswith(".mol") and ready())
            assert Chem.MolFromMolFile(app.values["adsorbate"].get()).GetNumAtoms() == 6
            assert not app.molecule_view_visible  # Auto-sync leaves the editing surface in place.
            app.preview_molecule_input()
            wait_for(root, lambda: app.molecule_view_visible and ready())
            mapping = app._input_contexts["molecule"]["input_indices"]
            app._input_atom_picked({"poscar_index": mapping.index(1) + 1}, "molecule")
            assert editor.drawing["anchors"] == [0]
            app.show_drawing()
            panel.review()
            wait_for(root, lambda: editor.checked_revision == editor.revision)
            assert editor.drawing["anchors"] == [0]

            # A new source updates both views. An independent draft remains recoverable.
            app.values["adsorbate"].set("name:CO2")
            wait_for(root, lambda: panel.source_payload is not None or panel.epoch == editor._input_epoch)
            if panel.source_payload is not None:
                panel.use_current_source()
            wait_for(root, lambda: len(editor.drawing["atoms"]) == 3 and ready())
            draw("[OH-]")
            app.preview_molecule_input()  # No separate "apply 2D" step is necessary.
            wait_for(root, lambda: app.values["molecular_charge"].get() == "-1" and ready())
            assert app.molecule_view_visible

            # Disconnected draft must clear the old geometry without deleting the draft.
            app.show_drawing()
            draw("C.O")
            wait_for(root, lambda: "连通" in editor.status.get() or "具体分子" in editor.status.get())
            assert not app._input_contexts.get("molecule")
            assert app.molecule_preview._image is None
            assert panel.session.draft.is_file()
            assert not app._can_start_generation()

            # Two quick edits must end at the latest molecule and charge.
            draw("CCCC")
            draw("[OH-]")
            end = time.monotonic() + 1
            while time.monotonic() < end:
                root.update()
                time.sleep(.01)
            try:
                wait_for(root, lambda: app.values["molecular_charge"].get() == "-1" and ready())
            except AssertionError as error:
                raise AssertionError((editor.status.get(), app.molecule_status.get(),
                    panel.dirty, editor.busy, editor.pending_operation,
                    panel.epoch, editor._input_epoch, panel.web_revision,
                    app._identity_ready_key, app._identity_key(), failures)) from error
            assert len(Chem.MolFromMolFile(app.values["adsorbate"].get(), removeHs=False).GetAtoms()) == 2
            assert not failures
        finally:
            panel.flushed = True
            app.close()
            if not app._destroyed:
                wait_for(root, lambda: app._destroyed)
