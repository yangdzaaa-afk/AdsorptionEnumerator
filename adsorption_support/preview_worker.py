"""Persistent, isolated VTK renderer for the Tk result-page preview.

The worker owns all VTK objects and communicates with the Tk process over
newline-delimited JSON. Frames are written to a private temporary directory;
the parent process owns cleanup of that directory after this process exits.
"""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback


SELECTION_STYLES = {
    "surface_region": {"color": "#2563EB", "label": "表面选区"},
    "allowed_anchor": {"color": "#D97706", "label": "允许结合"},
    "required_anchor": {"color": "#A21CAF", "label": "必须同时结合"},
}


def normalize_selection(groups, atom_count=None):
    """Return stable positive POSCAR indices, with required anchors winning."""
    if not isinstance(groups, (list, tuple)):
        return []
    members = {kind: set() for kind in SELECTION_STYLES}
    for group in groups:
        if not isinstance(group, dict) or group.get("kind") not in members:
            continue
        indices = group.get("indices", [])
        if not isinstance(indices, (list, tuple, set)):
            continue
        for value in indices:
            if isinstance(value, bool):
                continue
            try:
                index = int(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if (index > 0 and (atom_count is None or index <= atom_count)
                    and (not isinstance(value, float) or value == index)):
                members[group["kind"]].add(index)
    assigned = set()
    normalized = []
    for kind in reversed(SELECTION_STYLES):
        indices = members[kind] - assigned
        assigned.update(indices)
        if indices:
            normalized.append({"kind": kind, "indices": sorted(indices)})
    return list(reversed(normalized))


def _protocol_stream():
    """Reserve the original stdout pipe for JSON, even if VTK writes to fd 1."""
    fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    return os.fdopen(fd, "w", encoding="utf-8", buffering=1)


class _Requests:
    def __init__(self):
        self.condition = threading.Condition()
        self.latest_load = None
        self.commands = deque()
        self.closed = False

    def read_stdin(self):
        for line in sys.stdin:
            try:
                request = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(request, dict):
                continue
            with self.condition:
                operation = request.get("op")
                if operation == "close":
                    self.closed = True
                    self.condition.notify_all()
                    return
                if operation == "load":
                    self.latest_load = request
                    self.commands.clear()
                else:
                    # Mouse input is sampled by the parent at most 30 Hz.
                    # Bound pathological control bursts while preserving the
                    # newest resize/interaction state.
                    if operation in {"size", "quality", "set_selection"}:
                        self.commands = deque(
                            item for item in self.commands
                            if not (item.get("op") == operation
                                    and item.get("revision") == request.get("revision"))
                        )
                    elif (operation in {"rotate", "pan", "zoom"} and self.commands
                          and self.commands[-1].get("op") == operation
                          and self.commands[-1].get("revision") == request.get("revision")):
                        previous = self.commands.pop()
                        for component in ("dx", "dy"):
                            request[component] = previous.get(component, 0) + request.get(component, 0)
                        request["factor"] = previous.get("factor", 1) * request.get("factor", 1)
                    elif len(self.commands) >= 64:
                        self.commands.popleft()
                    self.commands.append(request)
                self.condition.notify_all()
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def next(self):
        with self.condition:
            while not self.closed and self.latest_load is None and not self.commands:
                self.condition.wait()
            if self.latest_load is not None:
                value, self.latest_load = self.latest_load, None
                return value
            if self.commands:
                return self.commands.popleft()
            return None

    def newer_load_exists(self, revision):
        with self.condition:
            return (self.latest_load is not None
                    and self.latest_load.get("revision", -1) > revision)


def _camera_state(camera):
    return {
        "position": camera.GetPosition(),
        "focal_point": camera.GetFocalPoint(),
        "view_up": camera.GetViewUp(),
        "parallel_scale": camera.GetParallelScale(),
        "parallel_projection": bool(camera.GetParallelProjection()),
        "view_angle": camera.GetViewAngle(),
    }


def _restore_camera(camera, state):
    import numpy as np
    vectors = [np.asarray(state[key], dtype=float) for key in
               ("position", "focal_point", "view_up")]
    if (any(value.shape != (3,) or not np.isfinite(value).all() for value in vectors)
            or np.linalg.norm(vectors[0] - vectors[1]) < 1e-8
            or np.linalg.norm(vectors[2]) < 1e-8
            or not 0 < float(state["parallel_scale"]) < 1e8
            or not 0 < float(state["view_angle"]) < 180):
        raise ValueError("无效的预览相机状态。")
    camera.SetPosition(*state["position"])
    camera.SetFocalPoint(*state["focal_point"])
    camera.SetViewUp(*state["view_up"])
    camera.SetParallelScale(float(state["parallel_scale"]))
    camera.SetParallelProjection(bool(state["parallel_projection"]))
    camera.SetViewAngle(float(state["view_angle"]))


def remote_preview():
    """Keep X11-forwarded previews within the existing remote display budget."""
    profile = os.environ.get("ADSORPTION_VIEWER_PROFILE")
    if profile in {"local", "remote"}:
        return profile == "remote"
    display = os.environ.get("DISPLAY", "")
    return sys.platform.startswith("linux") and display.startswith(("localhost:", "127.0.0.1:", "[::1]:"))


def _bounded_size(value, interacting=False, *, remote=None):
    width, height = value or (800, 600)
    width, height = max(64, int(width)), max(64, int(height))
    remote = remote_preview() if remote is None else remote
    maximum = ((400, 300) if interacting else (720, 540)) if remote else ((650, 488) if interacting else (1600, 1200))
    scale = min(1.0, maximum[0] / width, maximum[1] / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def _pointer_position(request, size, suffix=""):
    """Map a point from the displayed Tk frame to the current VTK window."""
    width, height = size
    frame_width, frame_height = request.get("frame_size", size)
    # The camera preserves vertical scale across resizes. Horizontal offsets
    # from the centre must therefore scale with height, even if width is fixed.
    offset = (float(request["x" + suffix]) - .5) * frame_width
    return width / 2 + offset * height / frame_height, (1 - float(request["y" + suffix])) * height


def _apply_camera_command(drawing, request, viewport_size=None):
    import numpy as np

    camera = drawing.renderer.GetActiveCamera()
    operation = request.get("op")
    if operation == "rotate":
        camera.Azimuth(-float(request.get("dx", 0)) * 0.55)
        camera.Elevation(float(request.get("dy", 0)) * 0.55)
        camera.OrthogonalizeViewUp()
    elif operation == "pan":
        dx, dy = float(request.get("dx", 0)), float(request.get("dy", 0))
        direction = np.asarray(camera.GetDirectionOfProjection())
        up = np.asarray(camera.GetViewUp())
        right = np.cross(direction, up)
        right /= np.linalg.norm(right)
        up = np.cross(right, direction)
        height = max(1, (viewport_size or drawing.window.GetSize())[1])
        if camera.GetParallelProjection():
            units = 2 * camera.GetParallelScale() / height
        else:
            units = (2 * camera.GetDistance()
                     * np.tan(np.deg2rad(camera.GetViewAngle()) / 2) / height)
        movement = (-dx * right + dy * up) * units
        camera.SetPosition(*(np.asarray(camera.GetPosition()) + movement))
        camera.SetFocalPoint(*(np.asarray(camera.GetFocalPoint()) + movement))
    elif operation == "zoom":
        factor = max(0.05, min(20.0, float(request.get("factor", 1.0))))
        if camera.GetParallelProjection():
            camera.SetParallelScale(max(0.02, camera.GetParallelScale() / factor))
        else:
            camera.Dolly(factor)
    drawing.renderer.ResetCameraClippingRange()


def _run(output_dir):
    protocol = _protocol_stream()
    # Initialize native libraries before the pipe reader starts blocking.
    # The Windows worker stalled loading NumPy with that reader already active.
    from adsorption_support.viewer import MolecularRenderer
    from adsorption_support.viewer_scene import build_scene
    from vtkmodules.vtkRenderingCore import vtkRenderWindow, vtkWindowToImageFilter
    from vtkmodules.vtkIOImage import vtkPNGWriter
    from vtkmodules.vtkImagingCore import vtkImageResize

    requests = _Requests()
    reader = threading.Thread(target=requests.read_stdin, name="preview-request-reader", daemon=True)
    reader.start()

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    drawing = None
    active_revision = -1
    camera_key = None
    camera_cache = {}
    display = {"show_labels": False, "all_substrate": True,
               "show_contacts": False, "show_cell": True}
    highlight_actors = []
    selection_actors = []
    active_selection = []
    visible_selection = []
    active_contact = None
    active_atom = None
    render_size = (800, 600)
    interacting = False
    remote_mode = remote_preview()
    frame_number = 0
    last_render = 0.0

    def send(event):
        protocol.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
        protocol.flush()

    def save_camera():
        if drawing is not None:
            key = camera_key
            if key is not None:
                camera_cache[key] = _camera_state(drawing.renderer.GetActiveCamera())
                if len(camera_cache) > 64:
                    del camera_cache[next(iter(camera_cache))]

    def apply_display():
        for field, value in display.items():
            setattr(drawing, field, bool(value))
        drawing.rebuild()
        apply_selection()

    def apply_selection():
        """One translucent glyph actor per category, independent of picking."""
        nonlocal selection_actors, visible_selection
        import numpy as np
        from vtkmodules.util.numpy_support import numpy_to_vtk
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkPolyData
        from vtkmodules.vtkFiltersSources import vtkSphereSource
        from vtkmodules.vtkRenderingCore import vtkActor, vtkGlyph3DMapper

        for actor in selection_actors:
            drawing.renderer.RemoveActor(actor)
        selection_actors = []
        visible_selection = []
        visible = set(drawing.visible_indices)
        for group in active_selection:
            indices = [index for index in group["indices"]
                       if 0 < index <= len(drawing.coords) and index - 1 in visible]
            visible_selection.append({"kind": group["kind"], "indices": indices})
            if not indices:
                continue
            zero_based = np.asarray(indices, dtype=int) - 1
            points = vtkPoints()
            points.SetData(numpy_to_vtk(drawing.coords[zero_based], deep=True))
            data = vtkPolyData()
            data.SetPoints(points)
            radii = numpy_to_vtk(np.asarray([drawing._atom_radius(index) * 1.32
                                            for index in zero_based]), deep=True)
            radii.SetName("selection_radius")
            data.GetPointData().AddArray(radii)
            sphere = vtkSphereSource()
            sphere.SetRadius(1)
            sphere.SetThetaResolution(16)
            sphere.SetPhiResolution(12)
            mapper = vtkGlyph3DMapper()
            mapper.SetInputData(data)
            mapper.SetSourceConnection(sphere.GetOutputPort())
            mapper.SetScaleArray("selection_radius")
            mapper.SetScaleModeToScaleByMagnitude()
            mapper.SetScaleFactor(1)
            mapper.OrientOff()
            mapper.ScalarVisibilityOff()
            actor = vtkActor()
            actor.SetMapper(mapper)
            actor.PickableOff()
            color = SELECTION_STYLES[group["kind"]]["color"].lstrip("#")
            actor.GetProperty().SetColor(*(int(color[index:index + 2], 16) / 255
                                           for index in (0, 2, 4)))
            actor.GetProperty().SetOpacity(.30)
            actor.GetProperty().SetAmbient(.8)
            actor.GetProperty().SetDiffuse(.2)
            drawing.renderer.AddActor(actor)
            selection_actors.append(actor)
        drawing.scene["preview_selection"] = active_selection
        drawing.scene["preview_selection_visible"] = visible_selection
        drawing.scene["preview_selection_styles"] = SELECTION_STYLES

    def highlight(contact, atom=None):
        nonlocal highlight_actors
        import numpy as np
        from vtkmodules.vtkFiltersSources import vtkSphereSource
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper
        for actor in highlight_actors:
            drawing.renderer.RemoveActor(actor)
        highlight_actors = []
        if isinstance(atom, dict):
            index = int(atom["poscar_index"]) - 1
            if not 0 <= index < len(drawing.coords):
                return
            image = np.asarray(atom.get("image", [0, 0, 0]), dtype=int)
            points = [(index, drawing.coords[index] + image @ np.asarray(drawing.scene["cell"]))]
        elif isinstance(contact, dict):
            first = contact.get("molecule_poscar_index", contact.get("i"))
            second = contact.get("surface_poscar_index", contact.get("j"))
            if first is None or second is None:
                return
            offset = 1 if "molecule_poscar_index" in contact else 0
            first, second = int(first) - offset, int(second) - offset
            if not 0 <= first < len(drawing.coords) or not 0 <= second < len(drawing.coords):
                return
            image = np.asarray(contact.get("image", [0, 0, 0]), dtype=int)
            start = drawing.coords[first]
            end = drawing.coords[second] + image @ np.asarray(drawing.scene["cell"])
            highlight_actors.append(drawing._tube(start, end, .055, (0.1, .65, .85), .8))
            points = [(first, start), (second, end)]
        else:
            return
        for index, point in points:
            source = vtkSphereSource()
            source.SetCenter(*point)
            source.SetRadius(drawing._atom_radius(index) * 1.18)
            source.SetThetaResolution(20)
            source.SetPhiResolution(14)
            mapper = vtkPolyDataMapper()
            mapper.SetInputConnection(source.GetOutputPort())
            actor = vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetRepresentationToWireframe()
            actor.GetProperty().SetColor(.05, .55, .85)
            actor.GetProperty().SetLineWidth(2)
            drawing.renderer.AddActor(actor)
            highlight_actors.append(actor)

    def render(revision, request_id):
        nonlocal frame_number, last_render
        if drawing is None:
            return
        # A Tk PhotoImage crosses X11 as pixels; cap remote traffic as well as
        # GPU work. Pointer deltas are coalesced without losing camera motion.
        delay = 1 / (8 if remote_mode else 28) - (time.monotonic() - last_render)
        if delay > 0:
            time.sleep(delay)
        width, height = _bounded_size(render_size, interacting, remote=remote_mode)
        drawing.window.SetSize(width, height)
        drawing.set_interaction_quality(interacting)
        drawing.renderer.ResetCameraClippingRange()
        drawing.position_molecule_labels()
        drawing.window.Render()
        frame_number += 1
        path = directory / f"frame-{frame_number:08d}.png"
        writer = vtkPNGWriter()
        writer.SetFileName(str(path))
        capture = vtkWindowToImageFilter()
        capture.SetInput(drawing.window)
        capture.SetInputBufferTypeToRGB()
        capture.ReadFrontBufferOff()
        capture.ShouldRerenderOff()
        capture.Update()
        if (width, height) != render_size:
            # Keep the displayed viewport and its aspect ratio stable during
            # interaction. Only GPU rendering uses fewer pixels; enlarging
            # the finished image is inexpensive and leaves normalized picks
            # in the same coordinate system as the settled full-size frame.
            resize = vtkImageResize()
            resize.SetInputConnection(capture.GetOutputPort())
            resize.SetResizeMethodToOutputDimensions()
            resize.SetOutputDimensions(*render_size, 1)
            resize.InterpolateOn()
            writer.SetInputConnection(resize.GetOutputPort())
        else:
            writer.SetInputConnection(capture.GetOutputPort())
        writer.Write()
        if not path.is_file() or path.stat().st_size == 0:
            raise OSError("VTK 没有生成有效的预览帧。")
        save_camera()
        last_render = time.monotonic()
        send({"event": "frame", "revision": revision,
              "request_id": request_id, "path": str(path),
              "camera": _camera_state(drawing.renderer.GetActiveCamera()),
              "camera_key": camera_key, "display": dict(display),
              "render_size": [width, height], "viewport_size": list(render_size),
              "highlight": {"atom": active_atom, "contact": active_contact},
              "selection": active_selection,
              "info": {"bond_source": drawing.scene.get("bond_source_label", "分子键来源未知"),
                       "anchors": [index + 1 for index in sorted(drawing.anchors)],
                       "periodic_images": len(drawing.image_spheres),
                       "site_count": len(drawing.scene.get("site_markers", [])),
                       "site_selected_count": len(drawing.selected_sites),
                       "site_visible_count": drawing.site_marker_count,
                       "selection": active_selection,
                       "selection_visible": visible_selection,
                       "selection_count": sum(len(group["indices"]) for group in active_selection),
                       "selection_visible_count": sum(len(group["indices"]) for group in visible_selection),
                       "selection_actor_count": len(selection_actors)}})
        (directory / f"frame-{frame_number - 64:08d}.png").unlink(missing_ok=True)

    try:
        while True:
            request = requests.next()
            if request is None:
                break
            operation = request.get("op")
            request_id = request.get("request_id")
            revision = int(request.get("revision", active_revision))
            if operation == "load":
                remote_mode = bool(request.get("remote_preview", remote_preview()))
                active_revision = revision
                scene = build_scene(Path(request["path"]),
                                    Path(request["metadata_path"])
                                    if request.get("metadata_path") else None,
                                    candidate=request.get("candidate"), center_adsorbate=True)
                if requests.newer_load_exists(revision):
                    send({"event": "superseded", "revision": revision,
                          "request_id": request_id})
                    continue
                if drawing is not None:
                    save_camera()
                    window = drawing.window
                    window.RemoveRenderer(drawing.renderer)
                else:
                    window = vtkRenderWindow()
                    window.SetOffScreenRendering(True)
                render_size = _bounded_size(request.get("size"), remote=remote_mode)
                window.SetSize(*render_size)
                drawing = MolecularRenderer(scene, window)
                highlight_actors = []
                selection_actors = []
                active_selection = normalize_selection(request.get("selection"), len(drawing.coords))
                active_contact = None
                active_atom = None
                if isinstance(request.get("display"), dict):
                    display.update({field: bool(request["display"][field]) for field in display
                                    if field in request["display"]})
                apply_display()
                camera_key = request.get("camera_key")
                if isinstance(request.get("camera"), dict) and camera_key is not None:
                    camera_cache[camera_key] = request["camera"]
                if camera_key is not None and camera_key in camera_cache:
                    _restore_camera(drawing.renderer.GetActiveCamera(), camera_cache[camera_key])
                elif not drawing.show_cell:
                    drawing.focus("whole")
                interacting = False
                if requests.newer_load_exists(revision):
                    drawing.window.Finalize()
                    drawing = None
                    send({"event": "superseded", "revision": revision,
                          "request_id": request_id})
                    continue
                render(revision, request_id)
                send({"event": "loaded", "revision": revision,
                      "request_id": request_id})
            elif operation == "clear":
                if drawing is not None:
                    save_camera()
                    drawing.window.Finalize()
                    drawing = None
                camera_key = None
                active_selection = []
                selection_actors = []
                visible_selection = []
                active_revision = revision
                send({"event": "cleared", "revision": revision,
                      "request_id": request_id})
            elif operation == "size":
                # Keep the requested settled resolution; interaction applies
                # only a temporary pixel cap during render().
                render_size = _bounded_size(request.get("size"), remote=remote_mode)
                if drawing is not None and revision == active_revision:
                    render(revision, request_id)
            elif operation == "quality":
                interacting = bool(request.get("interacting"))
                if drawing is not None and revision == active_revision:
                    render(revision, request_id)
            elif operation in {"rotate", "pan", "zoom"}:
                if drawing is not None and revision == active_revision:
                    _apply_camera_command(drawing, request, render_size)
                    if "interacting" in request:
                        interacting = bool(request["interacting"])
                    render(revision, request_id)
            elif operation == "display":
                display.update({field: bool(request.get("display", {}).get(field, display[field]))
                                for field in display})
                if drawing is not None and revision == active_revision:
                    apply_display()
                    highlight(active_contact, active_atom)
                    render(revision, request_id)
            elif operation == "view":
                if drawing is not None and revision == active_revision:
                    drawing.focus(request.get("target", "whole"), request.get("view", "isometric"))
                    if request.get("surface_side") == "bottom":
                        camera = drawing.renderer.GetActiveCamera()
                        point, focal = camera.GetPosition(), camera.GetFocalPoint()
                        camera.SetPosition(point[0], point[1], 2 * focal[2] - point[2])
                    render(revision, request_id)
            elif operation == "restore_camera":
                if drawing is not None and revision == active_revision:
                    _restore_camera(drawing.renderer.GetActiveCamera(), request["camera"])
                    render(revision, request_id)
            elif operation == "site_projection":
                if drawing is not None and revision == active_revision:
                    width, height = drawing.window.GetSize()
                    points = [(key, x / width, 1 - y / height) for key, x, y, _ in drawing.projected_sites()]
                    send({"event": "site_projection", "revision": revision, "request_id": request_id, "points": points})
            elif operation == "pick":
                if drawing is not None and revision == active_revision:
                    x, y = _pointer_position(request, drawing.window.GetSize())
                    site_id = None if request.get("target") == "atom" else drawing.pick_site(x, y)
                    if site_id is not None:
                        send({"event": "site", "revision": revision, "request_id": request_id, "site_id": site_id})
                        continue
                    index = drawing.pick(x, y)
                    atom = None
                    if index is not None:
                        glyph = drawing.last_pick_atom
                        molecule_map = drawing.scene.get("adsorbate_indices", [])
                        atom = {"poscar_index": index + 1,
                                "molecule_index": molecule_map.index(index) + 1 if index in molecule_map else None,
                                "role": "adsorbate" if index in molecule_map else "substrate",
                                "element": drawing.symbols[index], "image": glyph["image"],
                                "coordinate": glyph["coordinate"], "coordinate_frame": "surface_orthonormal"}
                    send({"event": "atom", "revision": revision,
                          "request_id": request_id, "atom": atom})
            elif operation == "box_sites":
                if drawing is not None and revision == active_revision:
                    size = drawing.window.GetSize()
                    site_ids = drawing.sites_in_box(*_pointer_position(request, size, "0"),
                                                  *_pointer_position(request, size, "1"))
                    send({"event": "sites", "revision": revision, "request_id": request_id, "site_ids": site_ids})
            elif operation == "highlight_contact":
                if drawing is not None and revision == active_revision:
                    active_contact = request.get("contact")
                    active_atom = None
                    highlight(active_contact)
                    render(revision, request_id)
            elif operation == "select_site":
                if drawing is not None and revision == active_revision:
                    drawing.selected_site = request.get("site_id")
                    if request.get("selected_ids") is not None:
                        drawing.selected_sites = set(request["selected_ids"])
                    drawing.visible_site_ids = set(request["visible_ids"]) if request.get("visible_ids") is not None else None
                    drawing.highlighted_site_ids = set(request.get("highlighted_ids", ()))
                    drawing.rebuild()
                    apply_selection()
                    render(revision, request_id)
            elif operation == "set_selection":
                if drawing is not None and revision == active_revision:
                    active_selection = normalize_selection(request.get("groups"), len(drawing.coords))
                    apply_selection()
                    render(revision, request_id)
            elif operation == "highlight_atom":
                if drawing is not None and revision == active_revision:
                    active_contact = None
                    active_atom = request.get("atom")
                    highlight(None, active_atom)
                    render(revision, request_id)
            elif operation == "export":
                if drawing is not None and revision == active_revision:
                    try:
                        drawing.export_png(request["path"])
                    except (OSError, ValueError) as error:
                        send({"event": "error", "revision": revision, "request_id": request_id,
                              "message": str(error)})
                    else:
                        send({"event": "exported", "revision": revision,
                              "request_id": request_id, "path": request["path"]})
            elif operation == "ping":
                send({"event": "pong", "revision": active_revision,
                      "request_id": request_id})
    except Exception as error:  # surface tracebacks in the worker stderr only
        traceback.print_exc(file=sys.stderr)
        send({"event": "error", "revision": active_revision,
              "request_id": locals().get("request_id"),
              "message": f"{type(error).__name__}: {error}"})
        return 1
    finally:
        if drawing is not None:
            drawing.window.Finalize()
        protocol.close()
    return 0


def main(argv=None):
    from .text_protocol import configure_utf8_stdio
    configure_utf8_stdio()
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        print("usage: preview_worker.py OUTPUT_DIRECTORY", file=sys.stderr)
        return 2
    return _run(argv[0])


if __name__ == "__main__":
    raise SystemExit(main())
