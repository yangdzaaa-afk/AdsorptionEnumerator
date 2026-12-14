"""Exercise a delivered bundle with its own interpreter and no external network.

Run core, model-load and GUI checks separately to keep Tk and VTK imports in
different processes. All generated files go to the supplied evidence directory.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


def offline():
    def audit(event, args):
        if event == "socket.connect":
            address = args[1]
            if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
                raise OSError("Bundle verification prohibits external network access")
        if event == "subprocess.Popen":
            executable = str(args[0])
            if Path(executable).name in {"clang", "cc", "pip", "pip3", "curl"}:
                raise OSError("Release attempted an install, download or compile")
    sys.addaudithook(audit)


def core(root, evidence):
    from adsorption_support.site_worker import _SitePackageAdapter
    sys.meta_path.insert(0, _SitePackageAdapter())
    modules = ["numpy", "scipy", "matplotlib", "pymatgen.core", "rdkit.Chem", "dscribe", "ase",
               "catkit.gen.adsorption", "acat.adsorption_sites", "autoadsorbate.autoadsorbate", "asap3",
               "vtkmodules.vtkRenderingOpenGL2", "PySide6.QtCore", "PySide6.QtWidgets",
               "tkinterdnd2", "xlsxwriter", "pubchempy", "dftd3.ase"]
    found = {}
    for name in modules:
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(root):
            raise AssertionError(f"External dependency leaked: {name}: {path}")
        found[name] = str(path.relative_to(root))
        print("IMPORT", name, flush=True)
    from adsorption_support.site_backends import enumerate_joint_sites
    from adsorption_support.surface_input import read_surface_structure
    slab = read_surface_structure(root / "adsorption_support/examples/POSCAR_Cu111")
    backends = {}
    for name in ("native", "pymatgen", "spatial", "voronoi", "catkit", "acat", "autoadsorbate"):
        records, info = enumerate_joint_sites(slab, backends=(name,), off_symmetry=0)
        if not records:
            raise AssertionError(f"Bundled site backend produced no sites: {name}")
        backends[name] = {"sites": len(records), "diagnostics": info["backends"][name]}
        print("SITES", name, len(records), flush=True)
    from ase import Atoms
    from dscribe.descriptors import SOAP
    descriptor = SOAP(species=["H", "O"], r_cut=3., n_max=2, l_max=2, periodic=False)
    values = descriptor.create(Atoms("OH2", positions=[[0, 0, 0], [.9, 0, 0], [0, .9, 0]]))
    assert values.shape[0] == 3
    import xlsxwriter
    with xlsxwriter.Workbook(evidence / "export-smoke.xlsx") as book:
        book.add_worksheet().write(0, 0, "随包导出核验")
    (evidence / "core.json").write_text(json.dumps({"imports": found, "backends": backends,
        "soap_shape": list(values.shape)}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def models(root, evidence):
    from adsorption_support.backend_config import load_backend_config
    from adsorption_support.model_worker import load_model
    config = load_backend_config(root / ".backends/backend-bundled-models.json")
    rows = []
    for model in config.models:
        _, identity = load_model(model)
        rows.append(identity)
        print("MODEL_LOADED", model["name"], flush=True)
    (evidence / "model-load.json").write_text(json.dumps({"models": rows, "inference_performed": False},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def gui_check(root, evidence):
    import tkinter as tk
    from rdkit import Chem
    from adsorption_support import gui, task_store
    from adsorption_support.tk_lifecycle import MainThreadGC
    original = task_store.TaskStore
    task_store.default_store_path = lambda: evidence / "tasks.json"
    gui.TaskStore = lambda: original(evidence / "tasks.json")
    spec = importlib.util.spec_from_file_location("bundled_program", root / "adsorption-C.py")
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    errors = []
    with MainThreadGC() as guard:
        window = tk.Tk()
        guard.attach(window)
        window.report_callback_exception = lambda *args: errors.append(str(args[1]))
        app = gui.create_app(window, program.generate, dict(gui.DEFAULTS, adsorbate="name:CO2", offline=True,
            poscar=str(root / "adsorption_support/examples/POSCAR_Cu111")), resolver_callback=program.resolve)
        window.geometry("1080x760")
        app.notebook.select(app.basic_tab)
        app.show_drawing()
        editor = app._molecule_editor
        panel = editor._ketcher

        def wait(predicate):
            deadline = time.monotonic() + 40
            while not predicate() and time.monotonic() < deadline:
                window.update()
                time.sleep(.01)
            assert predicate(), (editor.status.get(), app.molecule_status.get(), errors)

        try:
            wait(lambda: panel.view is not None and panel.session.draft.is_file())
            assert str(root / "native/editor.dylib") == panel.view.library._name
            block = Chem.MolToMolBlock(Chem.MolFromSmiles("c1ccc2ccccc2c1"), forceV3000=True)
            panel.view.evaluate("window.aeLoadKet(" + json.dumps(block) + ")")
            wait(lambda: app.values["adsorbate"].get().endswith(".mol") and not editor.busy
                 and app._identity_ready_key == app._identity_key() and app.molecule_preview._image is not None)
            assert Chem.MolFromMolFile(app.values["adsorbate"].get()).GetNumAtoms() == 10
            app.preview_molecule_input()
            wait(lambda: app.molecule_view_visible and app._input_contexts.get("molecule"))
            app.show_drawing()
            panel.view.library.ae_web_snapshot(panel.view.handle, os.fsencode(evidence / "workbench.png"))
            wait(lambda: (evidence / "workbench.png").is_file())
            assert not errors
            (evidence / "gui.json").write_text(json.dumps({"tk": window.tk.call("info", "patchlevel"),
                "native_host": "native/editor.dylib", "napthalene_to_3d": True,
                "offline": True, "callback_errors": errors}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print("GUI_OK", flush=True)
        finally:
            panel.flushed = True
            app.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("core", "models", "gui"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    assert Path(sys.executable).resolve().is_relative_to(root), "Use the bundled interpreter"
    sys.path.insert(0, str(root))
    os.environ.pop("PYTHONPATH", None)
    os.environ.pop("PYTHONHOME", None)
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    args.evidence.mkdir(parents=True, exist_ok=True)
    offline()
    {"core": core, "models": models, "gui": gui_check}[args.mode](root, args.evidence.resolve())


if __name__ == "__main__":
    main()
