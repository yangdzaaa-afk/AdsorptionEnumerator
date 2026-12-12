"""The Tk-facing viewport keeps VTK in a persistent independent process."""

import json
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys
import threading
import textwrap

import pytest

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Poscar


def _worker_events(process, events):
    for line in process.stdout:
        try:
            events.put(json.loads(line))
        except json.JSONDecodeError:
            continue


@pytest.mark.parametrize('remote',[False,True])
def test_worker_renders_and_restores_camera_for_same_surface_key(tmp_path,remote):
    structure = Structure(
        Lattice.orthorhombic(10, 10, 18),
        ["Cu", "Cu", "Cu", "Cu", "O", "C", "O"],
        [[2, 2, 3], [7, 2, 3], [2, 7, 3], [7, 7, 3],
         [4.2, 5, 6], [5, 5, 6], [5.8, 5, 6]],
        coords_are_cartesian=True,
    )
    poscar = tmp_path / "POSCAR 中文.vasp"
    Poscar(structure, sort_structure=False).write_file(poscar)
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({
        "adsorbate_poscar_indices": [5, 6, 7],
        "anchor_indices": [1, 3],
        "adsorbate_bonds": [{"i": 5, "j": 6, "order": 2},
                            {"i": 6, "j": 7, "order": 2}],
    }), encoding="utf-8")

    output = tmp_path / "worker-output"
    output.mkdir()
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", VTK_SMP_MAX_THREADS="2")
    environment['ADSORPTION_VIEWER_PROFILE']='remote'if remote else'local'
    worker_entry = textwrap.dedent("""
        import faulthandler
        from adsorption_support.preview_worker import main
        faulthandler.dump_traceback_later(12)
        raise SystemExit(main())
    """)
    process = subprocess.Popen(
        [sys.executable, "-c", worker_entry, str(output)],
        cwd=Path(__file__).resolve().parents[2], env=environment,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", bufsize=1,
    )
    events = queue.Queue()
    threading.Thread(target=_worker_events, args=(process, events), daemon=True).start()

    def request(payload, expected="frame"):
        process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        process.stdin.flush()
        while True:
            try:
                event = events.get(timeout=45)
            except queue.Empty:
                exit_before_timeout = process.poll()
                if exit_before_timeout is None:
                    process.terminate()
                    process.wait(timeout=5)
                stderr = process.stderr.read()
                pytest.fail(f"No {expected} for {payload['op']} (worker exit before timeout: {exit_before_timeout}): {stderr}")
            if event.get("request_id") == payload["request_id"]:
                assert event["event"] != "error", event
                if event["event"] == expected:
                    return event

    try:
        request({"op": "ping", "request_id": 0}, "pong")
        first = request({"op": "load", "request_id": 1, "revision": 1,
                         "path": str(poscar), "metadata_path": str(metadata),
                         "camera_key": "run|top", "size": [480, 360]})
        assert Path(first["path"]).is_file()
        png = Path(first["path"]).read_bytes()
        assert struct.unpack(">II", png[16:24]) == (480, 360)
        assert first["info"]["anchors"] == [5, 7]
        assert first["info"]["bond_source"]

        viewport_size = [1100, 460]
        resized = request({"op": "size", "request_id": 11, "revision": 1,
                           "size": viewport_size})
        if remote:
            viewport_size=resized['viewport_size']
            assert viewport_size[0]<=720 and viewport_size[1]<=540
        interacting = request({"op": "quality", "request_id": 12, "revision": 1,
                                "interacting": True})
        assert struct.unpack(">II", Path(interacting["path"]).read_bytes()[16:24]) == tuple(viewport_size)
        assert interacting["viewport_size"] == viewport_size
        assert interacting["render_size"][0] <= 650
        assert interacting["render_size"][1] <= 488
        if remote:
            assert interacting['render_size'][0]<=400 and interacting['render_size'][1]<=300
        assert interacting["render_size"][0] / interacting["render_size"][1] == pytest.approx(
            viewport_size[0] / viewport_size[1], rel=.004)
        assert interacting["camera"] == resized["camera"]
        request({"op": "quality", "request_id": 13, "revision": 1,
                 "interacting": False})
        request({"op": "size", "request_id": 14, "revision": 1, "size": [480, 360]})

        rotated = request({"op": "rotate", "request_id": 2, "revision": 1,
                           "dx": 38, "dy": 17})
        assert rotated["camera"] != first["camera"]

        restored = request({"op": "load", "request_id": 3, "revision": 2,
                            "path": str(poscar), "metadata_path": str(metadata),
                            "camera_key": "run|top", "size": [480, 360]})
        np.testing.assert_allclose(restored["camera"]["position"],
                                   rotated["camera"]["position"], atol=1e-10)
        np.testing.assert_allclose(restored["camera"]["focal_point"],
                                   rotated["camera"]["focal_point"], atol=1e-10)
        display = request({"op": "display", "request_id": 4, "revision": 2,
                           "display": {"show_labels": False, "show_contacts": True,
                                       "all_substrate": True}})
        assert display["display"] == {"show_labels": False, "show_contacts": True,
                                      "all_substrate": True, "show_cell": True}
        changed = request({"op": "load", "request_id": 5, "revision": 3,
                           "path": str(poscar), "metadata_path": str(metadata),
                           "camera_key": "run|bottom", "size": [480, 360]})
        assert changed["display"] == display["display"]
        np.testing.assert_allclose(changed["camera"]["position"], first["camera"]["position"])
        explicit_restore = request({"op": "restore_camera", "request_id": 6, "revision": 3,
                                    "camera": rotated["camera"]})
        np.testing.assert_allclose(explicit_restore["camera"]["position"], rotated["camera"]["position"])
        top = request({"op": "view", "request_id": 7, "revision": 3,
                       "view": "top", "target": "whole"})
        camera = top["camera"]
        focal = np.asarray(camera["focal_point"])
        direction = focal - np.asarray(camera["position"])
        direction /= np.linalg.norm(direction)
        right = np.cross(direction, camera["view_up"])
        right /= np.linalg.norm(right)
        up = np.cross(right, direction)
        delta = structure[4].coords - focal
        x = .5 + float(delta @ right) / (2 * camera["parallel_scale"] * 480 / 360)
        y = .5 - float(delta @ up) / (2 * camera["parallel_scale"])
        picked = request({"op": "pick", "request_id": 8, "revision": 3,
                          "x": x, "y": y}, "atom")
        assert picked["atom"]["poscar_index"] == 5
        assert picked["atom"]["molecule_index"] == 1
        assert picked["atom"]["role"] == "adsorbate"
        assert picked["atom"]["image"] == [0, 0, 0]
        # Tk can still be showing the previous frame while VTK processes a resize.
        request({"op": "size", "request_id": 81, "revision": 3, "size": [720, 144]})
        during_resize = request({"op": "pick", "request_id": 82, "revision": 3,
                                 "x": x, "y": y, "frame_size": [480, 360]}, "atom")
        assert during_resize["atom"] == picked["atom"]
        request({"op": "size", "request_id": 83, "revision": 3, "size": [480, 360]})
        contact_frame = request({"op": "highlight_contact", "request_id": 9, "revision": 3,
                                 "contact": {"molecule_poscar_index": 5, "surface_poscar_index": 1,
                                             "image": [0, 0, 0]}})
        atom_frame = request({"op": "highlight_atom", "request_id": 15, "revision": 3,
                              "atom": {"poscar_index": 5, "image": [0, 0, 0]}})
        assert atom_frame["highlight"] == {"atom": {"poscar_index": 5, "image": [0, 0, 0]},
                                           "contact": None}
        assert Path(atom_frame["path"]).read_bytes() != Path(contact_frame["path"]).read_bytes()
        rebuilt = request({"op": "display", "request_id": 16, "revision": 3,
                           "display": {"show_labels": True}})
        assert rebuilt["highlight"] == atom_frame["highlight"]
        cleared = request({"op": "highlight_atom", "request_id": 17, "revision": 3,
                           "atom": None})
        assert cleared["highlight"] == {"atom": None, "contact": None}
        snapshot = tmp_path / "截图 空格.png"
        exported = request({"op": "export", "request_id": 10, "revision": 3,
                            "path": str(snapshot)}, "exported")
        assert exported["path"] == str(snapshot)
        assert snapshot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert b"Description" in snapshot.read_bytes()
    finally:
        if process.poll() is None:
            process.stdin.write(json.dumps({"op": "close"}) + "\n")
            process.stdin.flush()
            process.stdin.close()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=5)


def test_actual_tk_viewport_lifecycle_state_and_latest_scene_are_isolated(tmp_path):
    """Tk and VTK use separate processes, including on macOS Cocoa."""
    structure = Structure(Lattice.orthorhombic(8, 8, 18), ["Cu", "O"],
                          [[4, 4, 3], [4, 4, 5]], coords_are_cartesian=True)
    path = tmp_path / "中文POSCAR.vasp"
    Poscar(structure, sort_structure=False).write_file(path)
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"adsorbate_poscar_indices": [2], "adsorbate_bonds": []}), encoding="utf-8")
    script = textwrap.dedent("""
        import json, pathlib, sys, time, tkinter as tk
        from adsorption_support.embedded_viewer import create_embedded_preview
        try:
            root = tk.Tk()
        except tk.TclError:
            raise SystemExit(77)
        root.geometry('840x640')
        states, atoms, errors, keys = [], [], [], []
        preview = create_embedded_preview(root, on_state=states.append,
                                          on_atom=atoms.append, on_error=errors.append,
                                          on_key=keys.append)
        preview.pack(fill='both', expand=True)
        assert 'vtkmodules' not in sys.modules
        preview.load(sys.argv[1], sys.argv[2], 'surface|top')
        deadline = time.monotonic() + 20
        while preview._image is None and time.monotonic() < deadline:
            root.update()
            time.sleep(.015)
        assert preview._image is not None, errors
        original_image = preview._image
        original_name = str(original_image)
        assert states and preview.get_state()['camera_key'] == 'surface|top'
        assert 'vtkmodules' not in sys.modules
        camera = preview.get_state()['cameras']['surface|top']
        preview.choose_view('top')
        deadline = time.monotonic() + 10
        while preview._request_pending and time.monotonic() < deadline:
            root.update()
            time.sleep(.015)
        assert preview._image is original_image and str(preview._image) == original_name
        preview.load(sys.argv[1], sys.argv[2], 'surface|top')
        while preview._request_pending and time.monotonic() < deadline:
            root.update()
            time.sleep(.015)
        assert not preview._message_visible
        assert preview._image is original_image
        preview.restore_state({'display': {'show_labels': False},
                               'cameras': {'surface|top': camera}})
        assert preview.get_state()['display']['show_labels'] is False
        preview.set_expanded(True)
        preview.highlight_contact({'molecule_poscar_index': 2,
                                   'surface_poscar_index': 1, 'image': [0,0,0]})
        preview.highlight_atom(2)
        preview.highlight_atom(None)
        root.update()
        client = preview._worker
        # Simulate an application shutdown cancelling parent-owned callbacks
        # before child destruction, the previous double-delete regression.
        for after_id in root.tk.splitlist(root.tk.call('after','info')):
            root.after_cancel(after_id)
        root.destroy()
        deadline = time.monotonic() + 4
        while (client.process.poll() is None or client.directory.exists()) and time.monotonic() < deadline:
            time.sleep(.02)
        assert client.process.poll() is not None
        assert not client.directory.exists()
        assert not errors, errors
        print(json.dumps({'states': len(states), 'isolated': True}))
    """)
    completed = subprocess.run([sys.executable, "-c", script, str(path), str(metadata)],
                                cwd=Path(__file__).resolve().parents[2], capture_output=True,
                                text=True, encoding="utf-8", timeout=35)
    if completed.returncode == 77:
        pytest.skip("Tk display unavailable")
    assert completed.returncode == 0, completed.stderr + completed.stdout
    assert json.loads(completed.stdout.strip())["isolated"] is True
