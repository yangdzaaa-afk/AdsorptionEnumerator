"""Persistent input atom sets; native VTK rendering stays in a child process."""

from collections import deque
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from adsorption_support.embedded_viewer import EmbeddedPreview, _WorkerClient
from adsorption_support.preview_worker import _Requests, normalize_selection


def test_selection_normalizes_indices_and_required_anchors_take_precedence():
    groups = [{"kind": "allowed_anchor", "indices": [1, 2, 3, 3, -1, True, 1.5, "4"]},
              {"kind": "required_anchor", "indices": [2, 4, 999]},
              {"kind": "surface_region", "indices": [5]},
              {"kind": "unknown", "indices": [1]}]
    assert normalize_selection(groups, atom_count=7) == [
        {"kind": "surface_region", "indices": [5]},
        {"kind": "allowed_anchor", "indices": [1, 3]},
        {"kind": "required_anchor", "indices": [2, 4]},
    ]


@pytest.mark.parametrize("comparing", [False, True])
def test_parent_load_keeps_selection_but_clear_drops_it_without_camera_persistence(tmp_path, comparing):
    preview = object.__new__(EmbeddedPreview)
    preview._closed = False
    preview._comparing = comparing
    preview._remote_preview = False
    preview._image = None
    preview._selection = []
    preview._revision = 0
    preview._worker = SimpleNamespace(process=SimpleNamespace(poll=lambda: None))
    preview._restore_next = {}
    camera = {"position": [0., 0., 10.]}
    preview._cameras = {"input|molecule": camera}
    preview._camera_key = None
    preview._view = "isometric"
    preview._focus = "whole"
    preview._message = Mock()
    preview.info_text = Mock()
    preview._last_preview_info = "锚点 #1"
    preview._send = Mock()
    preview._size = lambda: (320, 240)
    preview.display = {}
    preview.canvas = Mock()
    preview._canvas_image = 1
    groups = [{"kind": "required_anchor", "indices": [3, 1]}]
    preview.set_selection(groups)
    groups[0]["indices"].append(99)
    assert preview._selection == [{"kind": "required_anchor", "indices": [1, 3]}]
    preview.load(tmp_path / "POSCAR", camera_key="input|molecule")
    assert preview._send.call_args.kwargs["selection"] == preview._selection
    assert preview._send.call_args.kwargs["camera"] == (camera if comparing else None)
    assert "selection" not in preview.get_state()
    preview.clear()
    assert preview._selection == []
    assert preview._last_preview_info is None
    preview.info_text.set.assert_called_once()
    assert "锚点" not in preview.info_text.set.call_args.args[0]
    preview.load(tmp_path / "another-POSCAR")
    assert preview._send.call_args.kwargs["selection"] == []
    assert preview._send.call_args.kwargs["camera"] is None


def test_both_protocol_queues_keep_only_latest_selection_for_one_revision(monkeypatch):
    client = object.__new__(_WorkerClient)
    client.condition = threading.Condition()
    client.stopped = False
    client.outgoing = deque()
    requests = [{"op": "set_selection", "revision": 1, "groups": [{"indices": [index]}]}
                for index in range(1, 101)]
    requests.insert(30, {"op": "view", "revision": 1})
    for request in requests:
        client.send(deepcopy(request))
    assert [item["op"] for item in client.outgoing] == ["view", "set_selection"]
    assert client.outgoing[-1]["groups"] == [{"indices": [100]}]
    incoming = _Requests()
    monkeypatch.setattr(sys, "stdin", io.StringIO("".join(json.dumps(item) + "\n" for item in requests)))
    incoming.read_stdin()
    assert [item["op"] for item in incoming.commands] == ["view", "set_selection"]
    assert incoming.commands[-1]["groups"] == [{"indices": [100]}]


def test_repeated_equivalent_selection_does_not_send_redundant_render_requests():
    preview = object.__new__(EmbeddedPreview)
    preview._selection = []
    preview._send = Mock(return_value=7)
    first = [{"kind": "required_anchor", "indices": [3, 1]}]
    assert preview.set_selection(first) == 7
    for _ in range(1000):
        assert preview.set_selection([{"kind": "required_anchor", "indices": [1, 3, 1]}]) is None
    assert preview._send.call_count == 1
    assert preview.set_selection([]) == 7
    assert preview._send.call_count == 2
    assert preview.set_selection([]) is None


def _description(path):
    data = path.read_bytes()
    offset = 8
    while offset < len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        kind = data[offset + 4:offset + 8]
        content = data[offset + 8:offset + 8 + length]
        if kind == b"tEXt" and content.startswith(b"Description\0"):
            return json.loads(content.split(b"\0", 1)[1])
        offset += length + 12
    raise AssertionError("PNG did not record its preview selection")


def test_worker_keeps_sets_through_view_display_highlight_and_export_with_bounded_actors(tmp_path):
    pytest.importorskip("vtkmodules")
    poscar = tmp_path / "POSCAR"
    poscar.write_text("""selection workflow
1
12 0 0
0 12 0
0 0 24
Cu O
4 3
Cartesian
1 1 0
4 4 2
6 6 4
8 8 6
7 7 8
8 7 8
9 7 8
""", encoding="utf-8")
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"adsorbate_poscar_indices": [5, 6, 7],
                                    "adsorbate_bonds": [], "surface_side": "top"}), encoding="utf-8")
    directory = tmp_path / "worker"
    environment = os.environ.copy()
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", VTK_SMP_MAX_THREADS="2")
    process = subprocess.Popen([sys.executable, "-m", "adsorption_support.preview_worker", str(directory)],
                               cwd=Path(__file__).resolve().parents[2], env=environment,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, encoding="utf-8", bufsize=1)
    events = queue.Queue()

    def read():
        for line in process.stdout:
            try:
                events.put(json.loads(line))
            except json.JSONDecodeError:
                continue

    threading.Thread(target=read, daemon=True).start()
    serial = 0

    def request(operation, *, revision=1, expected="frame", **values):
        nonlocal serial
        serial += 1
        payload = {"op": operation, "revision": revision, "request_id": serial, **values}
        process.stdin.write(json.dumps(payload) + "\n")
        process.stdin.flush()
        while True:
            event = events.get(timeout=45)
            if event.get("request_id") == serial:
                assert event["event"] != "error", event
                if event["event"] == expected:
                    return event

    try:
        groups = [{"kind": "surface_region", "indices": [1, 3]},
                  {"kind": "allowed_anchor", "indices": [5, 6]},
                  {"kind": "required_anchor", "indices": [6, 7]}]
        selected = normalize_selection(groups)
        first = request("load", path=str(poscar), metadata_path=str(metadata),
                        selection=groups, size=[440, 330], display={"all_substrate": False})
        assert first["selection"] == selected
        assert first["info"]["selection_count"] == 5
        assert first["info"]["selection_visible_count"] == 4
        assert first["info"]["selection_actor_count"] == 3
        updated = request("display", display={"all_substrate": True, "show_labels": False})
        assert updated["selection"] == selected
        assert updated["info"]["selection_visible_count"] == 5
        assert updated["info"]["selection_actor_count"] == 3
        focused = request("view", target="whole", view="side")
        assert focused["selection"] == selected
        temporary = request("highlight_atom", atom={"poscar_index": 7, "image": [0, 0, 0]})
        assert temporary["selection"] == selected
        assert temporary["highlight"]["atom"]["poscar_index"] == 7
        # An old input request cannot overwrite a new scene's active set.
        process.stdin.write(json.dumps({"op": "set_selection", "revision": 0,
                                        "request_id": -1, "groups": []}) + "\n")
        process.stdin.flush()
        current = request("rotate", dx=12, dy=4)
        assert current["selection"] == selected
        output = tmp_path / "带选择的结构.png"
        request("export", path=str(output), expected="exported")
        description = _description(output)
        assert description["preview_selection"] == selected
        assert description["preview_selection_styles"]["surface_region"]["color"] == "#2563EB"
        cleared = request("set_selection", groups=[])
        assert cleared["selection"] == []
        assert cleared["info"]["selection_actor_count"] == 0
        assert cleared["highlight"]["atom"]["poscar_index"] == 7
        count = 2050
        large = tmp_path / "large-POSCAR"
        coordinates = "\n".join(f"{index % 50 * 2.6} {index // 50 * 2.6} 4" for index in range(count))
        large.write_text(f"large selection\n1\n130 0 0\n0 110 0\n0 0 24\nCu\n{count}\nCartesian\n{coordinates}\n", encoding="utf-8")
        large_metadata = tmp_path / "large-metadata.json"
        large_metadata.write_text(json.dumps({"adsorbate_poscar_indices": [], "adsorbate_bonds": [],
                                              "surface_side": "top"}), encoding="utf-8")
        big = request("load", revision=2, path=str(large), metadata_path=str(large_metadata),
                      selection=[{"kind": "surface_region", "indices": list(range(1, count + 1))}],
                      size=[440, 330])
        assert big["info"]["selection_count"] == count
        assert big["info"]["selection_visible_count"] == 2000
        assert big["info"]["selection_actor_count"] == 1
        request("clear", revision=3, expected="cleared")
        empty = request("load", revision=4, path=str(poscar), metadata_path=str(metadata), size=[440, 330])
        assert empty["selection"] == []
        assert empty["info"]["selection_actor_count"] == 0
    finally:
        if process.poll() is None:
            process.stdin.write(json.dumps({"op": "close"}) + "\n")
            process.stdin.flush()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=5)
