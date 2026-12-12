"""Native VTK ball-and-stick viewer embedded in a PySide6 window.

The Qt canvas displays real VTK offscreen-rendered pixels. Camera interaction,
depth shading, and picking all use the underlying VTK scene; Qt paint events
only blit the cached image, avoiding Cocoa/QVTK recursive repaint loops.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from vtkmodules.vtkCommonColor import vtkNamedColors
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.vtkIOImage import vtkPNGWriter
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkRenderingCore import (
    vtkBillboardTextActor3D,
    vtkRenderWindow,
    vtkTextRenderer,
    vtkWindowToImageFilter,
)
import vtkmodules.vtkRenderingFreeType  # noqa: F401 -- register text rendering
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401 -- register OpenGL renderer


def color_rgb(value):
    """Accept scene hex colours and RGB triples without changing their order."""
    if isinstance(value, str):
        value = value.removeprefix("#")
        if len(value) == 6:
            return tuple(int(value[index:index + 2], 16) / 255 for index in (0, 2, 4))
        return tuple(vtkNamedColors().GetColor3d(value))
    color = np.asarray(value, dtype=float)
    return tuple(color / 255 if color.max() > 1 else color)


def visible_atom_indices(scene, all_substrate=False, max_substrate=2000):
    """Keep the adsorbate and two layers on the candidate's actual contact side."""
    coords = np.asarray(scene["coords"], dtype=float)
    adsorbate = set(int(index) for index in scene["adsorbate_indices"])
    substrate = [index for index in range(len(coords)) if index not in adsorbate]
    if not substrate:
        return list(range(len(coords)))
    # All scene coordinates have already been projected into the surface frame.
    layer_tops = []
    for height in sorted((float(coords[index, 2]) for index in substrate), reverse=True):
        if not layer_tops or layer_tops[-1] - height > 0.45:
            layer_tops.append(height)
    top_cut = layer_tops[min(1, len(layer_tops) - 1)] - 0.45
    layer_bottoms = []
    for height in sorted(float(coords[index, 2]) for index in substrate):
        if not layer_bottoms or height - layer_bottoms[-1] > .45:
            layer_bottoms.append(height)
    bottom_cut = layer_bottoms[min(1, len(layer_bottoms) - 1)] + .45
    side = scene.get("surface_side")
    if side not in {"top", "bottom", "both"}:
        # Legacy callers may supply a scene directly without build_scene.
        midpoint = (layer_tops[0] + layer_bottoms[0]) / 2
        ads_heights = coords[sorted(adsorbate), 2] if adsorbate else [layer_tops[0]]
        sides = {"top" if height >= midpoint else "bottom" for height in ads_heights}
        side = "both" if len(sides) > 1 else next(iter(sides))
    visible = [index for index in substrate if all_substrate
               or (side in {"top", "both"} and coords[index, 2] >= top_cut)
               or (side in {"bottom", "both"} and coords[index, 2] <= bottom_cut)]
    required = {int(contact["j"]) for contact in scene.get("contacts", [])
                if "j" in contact and int(contact["j"]) in substrate}
    visible = sorted(set(visible) | required)
    if len(visible) > max_substrate:
        center = coords[sorted(adsorbate)].mean(axis=0) if adsorbate else coords.mean(axis=0)
        # Keep contact endpoints first, then nearest contextual atoms, within
        # the same rendering cap even for a malformed oversized contact list.
        distance = np.linalg.norm(coords[visible] - center, axis=1)
        order = np.lexsort((visible, distance, [index not in required for index in visible]))
        visible = [visible[index] for index in order[:max_substrate]]
    return sorted(set(visible) | adsorbate)


def parallel_bond_segments(start, end, order):
    """Return one/two/three visibly separated centre lines for a bond."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    vector = end - start
    length = np.linalg.norm(vector)
    if length < 1e-8:
        return []
    direction = vector / length
    side = np.cross(direction, [0, 0, 1])
    if np.linalg.norm(side) < 1e-6:
        side = np.cross(direction, [0, 1, 0])
    side /= np.linalg.norm(side)
    count = 3 if float(order) >= 2.5 else 2 if float(order) >= 1.5 else 1
    offsets = [0] if count == 1 else [-0.13, 0.13] if count == 2 else [-0.20, 0, 0.20]
    return [(start + offset * side, end + offset * side) for offset in offsets]


class MolecularRenderer:
    """Shared interactive/offscreen VTK scene; no Qt dependency in this class."""

    def __init__(self, scene, render_window=None, *, profile="desktop"):
        self.profile = profile
        self.scene = scene
        self.coords = np.asarray(scene["coords"], dtype=float)
        if self.coords.ndim != 2 or self.coords.shape[1] != 3 or not len(self.coords):
            raise ValueError("预览坐标必须是非空的 N×3 数组。")
        if not np.isfinite(self.coords).all():
            raise ValueError("预览坐标包含非有限数。")
        self.symbols = list(scene["symbols"])
        self.adsorbate = set(int(i) for i in scene["adsorbate_indices"])
        self.anchors = set(int(i) for i in scene.get("anchor_indices", []))
        self.radii = np.asarray(scene.get("radii", [0.76] * len(self.coords)), dtype=float)
        self.colors = [color_rgb(value) for value in scene.get(
            "colors", ["#6B7280"] * len(self.coords)
        )]
        self.window = render_window if render_window is not None else vtkRenderWindow()
        self.window.SetMultiSamples(0 if profile == "remote" else 8)
        self.window.SetAlphaBitPlanes(1)
        from .workbench_primitives import Scene
        self.workbench = Scene(self.window)
        self.renderer = self.workbench.renderer
        self.mode = "ball_stick"
        self.all_substrate = True
        self.show_cell = True
        self.show_contacts = False
        self.show_labels = False
        self.max_labels = 80
        self.label_indices = []
        self.atom_actor = None
        self.sphere_source = vtkSphereSource()
        self.sphere_source.SetRadius(1.0)
        self.sphere_source.SetThetaResolution(20 if profile == "remote" else 32)
        self.sphere_source.SetPhiResolution(16 if profile == "remote" else 24)
        self.draw_radii = {}
        self.interacting = False
        self.visible_indices = []
        self.image_spheres = []
        self.image_label_records = []
        self.glyph_atoms = []
        self.last_pick_atom = None
        self.bond_actor_count = 0
        self.contact_actor_count = 0
        self.selected_site = None
        self.selected_sites = set()
        self.visible_site_ids = None
        self.highlighted_site_ids = set()
        self.rebuild()
        self.renderer.GetActiveCamera().ParallelProjectionOn()
        self.focus("whole")

    def _tube(self, start, end, radius, color, opacity=1.0):
        # Batch equal materials through the exact Workbench tube pipeline.
        key = (radius, tuple(color), opacity)
        self._line_batches.setdefault(key, []).extend((start, end))

    def _flush_lines(self):
        for (radius, color, opacity), points in self._line_batches.items():
            actor = self.workbench.lines(np.asarray(points),
                np.arange(len(points)).reshape(-1, 2), color, radius)
            actor.GetProperty().SetOpacity(opacity)
        self._line_batches.clear()

    def _atom_radius(self, index):
        if self.mode == "space_filling":
            return float(self.radii[index]) * 1.55
        return max(0.25, float(self.radii[index]) * 0.45)

    def _spheres(self):
        indices = self.visible_indices
        self.glyph_atoms = [{"index": index, "image": [0, 0, 0],
                             "coordinate": self.coords[index].tolist()} for index in indices]
        self.glyph_atoms.extend(self.image_spheres)
        glyph_indices = [item["index"] for item in self.glyph_atoms]
        actor = self.workbench.glyph(
            np.array([item["coordinate"] for item in self.glyph_atoms]),
            np.array([self._atom_radius(i) for i in glyph_indices]),
            np.array([np.array(self.colors[i]) * 255 for i in glyph_indices], dtype=np.uint8))
        mapper = actor.GetMapper()
        data = mapper.GetInput()
        colors = data.GetPointData().GetArray("colors").NewInstance()
        colors.DeepCopy(data.GetPointData().GetArray("colors"))
        colors.SetName("atom_color")
        data.GetPointData().AddArray(colors)
        identities = numpy_to_vtk(np.array(glyph_indices, dtype=np.int64), deep=True)
        identities.SetName("poscar_atom_index_zero_based")
        data.GetPointData().AddArray(identities)
        images = numpy_to_vtk(np.array([item["image"] for item in self.glyph_atoms], dtype=np.int32), deep=True)
        images.SetName("periodic_image")
        data.GetPointData().AddArray(images)
        # Retain the source sphere so interactive quality changes are cheap.
        self.sphere_source = mapper.GetInputConnection(1, 0).GetProducer()
        self.atom_actor = actor
        self.draw_radii = {index: self._atom_radius(index) for index in indices}
        anchor_order = sorted(self.anchors & self.adsorbate)
        label_order = anchor_order + sorted(self.adsorbate - self.anchors)
        if self.show_labels:
            self.label_indices = anchor_order + label_order[len(anchor_order):
                                                           len(anchor_order) + max(0, self.max_labels - len(anchor_order))]
        else:
            self.label_indices = []
        labels = [(index, self.coords[index], f"{self.symbols[index]} {index + 1}"
                   + (" *" if index in self.anchors else "")) for index in self.label_indices]
        self.image_label_records = (self.image_spheres[:max(0, self.max_labels - len(labels))]
                                    if self.show_labels else [])
        labels.extend((item["index"], np.array(item["coordinate"]),
                       f"{self.symbols[item['index']]} {item['index'] + 1} "
                       + str(tuple(item["image"]))) for item in self.image_label_records)
        self._molecule_labels = {}
        for index, coordinate, caption in labels:
            radius = self._atom_radius(index)
            label = vtkBillboardTextActor3D()
            label.SetInput(caption)
            label.SetPosition(*(coordinate + np.array([0, 0, radius + 0.15])))
            text = label.GetTextProperty()
            text.SetFontFamilyToArial()
            text.SetFontSize(15)
            text.BoldOn()
            text.SetColor(0.10, 0.15, 0.22)
            text.SetBackgroundColor(*((1, 0.94, 0.75) if index in self.anchors else (1, 1, 1)))
            text.SetBackgroundOpacity(0.80)
            text.SetJustificationToCentered()
            label.PickableOff()
            self.renderer.AddActor(label)
            if len(self.adsorbate) == len(self.coords) and not self.image_spheres:
                self._molecule_labels[index] = label

    def position_molecule_labels(self):
        """Place input atom numbers in screen pixels for the current parallel camera."""
        if not self._molecule_labels:
            return
        size = np.asarray(self.window.GetSize())
        scale = size[1] / (2 * self.renderer.GetActiveCamera().GetParallelScale())
        points = {}
        obstacles = []
        for index in self._molecule_labels:
            self.renderer.SetWorldPoint(*self.coords[index], 1.)
            self.renderer.WorldToDisplay()
            points[index] = np.array(self.renderer.GetDisplayPoint()[:2])
            radius = self.draw_radii[index] * scale
            obstacles.append((*points[index], radius, radius))
        for bond in self.scene.get("bonds", []):
            i, j = bond["i"], bond["j"]
            if i in points and j in points:
                for fraction in (.25, .5, .75):
                    point = points[i] + fraction * (points[j] - points[i])
                    obstacles.append((*point, .16 * scale, .16 * scale))

        # Prefer a cardinal direction, then try staggered labels around
        # crowded rings. Reserve earlier labels, giving anchors priority.
        sides = np.array([[0, 1], [1, 0], [-1, 0], [0, -1],
                          [.6, 1], [-.6, 1], [.6, -1], [-.6, -1],
                          [1, .6], [1, -.6], [-1, .6], [-1, -.6]])
        # Each row stores center x/y and half-width/height in display pixels.
        boxes = np.empty((len(obstacles) + len(points), 4))
        boxes[:len(obstacles)] = obstacles
        for count, (index, label) in enumerate(self._molecule_labels.items(), len(obstacles)):
            text = label.GetTextProperty()
            text.SetVerticalJustificationToCentered()
            bounds = [0] * 4
            vtkTextRenderer.GetInstance().GetBoundingBox(text, label.GetInput(), bounds, self.window.GetDPI())
            half = np.array([bounds[1] - bounds[0] + 1, bounds[3] - bounds[2] + 1]) / 2
            offsets = np.rint((half + self.draw_radii[index] * scale + 5) * sides).astype(int)
            centers = points[index] + offsets
            edge = (np.minimum(centers, size - centers) - half).min(axis=1)
            gaps = np.abs(centers[:, None] - boxes[:count, :2]) - half - boxes[:count, 2:]
            clearance = np.minimum(edge, gaps.max(axis=2).min(axis=1))
            best = np.argmax(np.minimum(clearance, 3))
            boxes[count] = (*centers[best], *half)
            label.SetPosition(*self.coords[index])
            label.SetDisplayOffset(*offsets[best])

    def _draw_contacts(self):
        visible = set(self.visible_indices)
        visible_images = {(item["index"], tuple(item["image"])) for item in self.image_spheres}
        for contact in self.scene.get("contacts", []):
            first, second = int(contact["i"]), int(contact["j"])
            image_key = (second, tuple(contact.get("image", (0, 0, 0))))
            image_visible = image_key in visible_images
            if first not in visible or (second not in visible and not image_visible):
                continue
            start = self.coords[first]
            end = np.asarray(contact.get("j_coords", self.coords[second]), dtype=float)
            length = float(np.linalg.norm(end - start))
            if length < 1e-8:
                continue
            parts = max(3, int(length / 0.16))
            for part in range(0, parts, 2):
                a, b = part / parts, min(part + 0.8, parts) / parts
                color = ((0.82, 0.56, 0.20) if contact.get("source") == "expected_contact"
                         else (0.44, 0.49, 0.56))
                self._tube(start + (end - start) * a, start + (end - start) * b,
                           0.025, color, 0.90)
                self.contact_actor_count += 1

    def rebuild(self):
        self.renderer.RemoveAllViewProps()
        self._line_batches = {}
        images = {}
        for contact_index, contact in enumerate(self.scene.get("contacts", [])):
            image = tuple(int(value) for value in contact.get("image", (0, 0, 0)))
            if image == (0, 0, 0):
                continue
            index = int(contact["j"])
            key = index, image
            coordinate = np.asarray(contact.get("j_coords", self.coords[index]
                                    + np.asarray(image) @ np.asarray(self.scene["cell"])), dtype=float)
            if key not in images:
                images[key] = {"index": index, "poscar_index": index + 1, "image": list(image),
                               "coordinate": coordinate.tolist(), "contact_indices": []}
            images[key]["contact_indices"].append(contact_index)
        self.image_spheres = [images[key] for key in sorted(images)[:2000]]
        self.omitted_image_sphere_count = max(0, len(images) - len(self.image_spheres))
        self.visible_indices = visible_atom_indices(
            self.scene, self.all_substrate, max_substrate=max(0, 2000 - len(self.image_spheres)))
        self.substrate_glyph_count = (len(self.visible_indices) - len(self.adsorbate)
                                      + len(self.image_spheres))
        self._spheres()
        self._draw_sites()
        self.bond_actor_count = 0
        self.contact_actor_count = 0
        if self.mode == "ball_stick":
            for bond in self.scene.get("bonds", []):
                first, second = int(bond["i"]), int(bond["j"])
                if self.adsorbate and (first not in self.adsorbate or second not in self.adsorbate):
                    continue
                lines = parallel_bond_segments(
                    self.coords[first], self.coords[second], bond.get("order", 1)
                )
                radius = 0.065 if len(lines) == 1 else 0.048
                for start, end in lines:
                    inferred = bond.get("source") in {"inferred", "coordinate_inferred", "geometric_inferred"}
                    pieces = range(0, 8, 2) if inferred else (0,)
                    for piece in pieces:
                        a, b = (piece / 8, (piece + 1.25) / 8) if inferred else (0, 1)
                        short_start, short_end = start + (end - start) * a, start + (end - start) * b
                        middle = (short_start + short_end) / 2
                        self._tube(short_start, middle, radius, self.colors[first])
                        self._tube(middle, short_end, radius, self.colors[second])
                        self.bond_actor_count += 2
        if self.show_contacts:
            self._draw_contacts()
        if self.show_cell:
            cell = np.asarray(self.scene["cell"], dtype=float)
            vertices = [np.array([a, b, c]) @ cell
                        for a in (0, 1) for b in (0, 1) for c in (0, 1)]
            for first in range(8):
                for dimension in range(3):
                    second = first ^ (1 << dimension)
                    if second > first:
                        self._tube(vertices[first], vertices[second], None,
                                   (0.52, 0.56, 0.63), 1.0)
        self._flush_lines()
        self.renderer.ResetCameraClippingRange()

    def _draw_sites(self):
        palette = {"ontop": (37, 99, 235), "bridge": (217, 119, 6),
                   "hollow": (147, 51, 234), "off_symmetry": (5, 150, 105)}
        markers = self._visible_sites()
        self.site_marker_count = min(len(markers), 2000)
        shown = markers[:2000]
        selected = next((s for s in markers if s["site_id"] == self.selected_site), None)
        if selected is not None and not any(s["site_id"] == selected["site_id"] for s in shown):
            shown = [*shown[:1999], selected]
        if shown:
            # Lift display markers slightly off the coordinating ensemble;
            # the persisted site positions and underlying geometry stay exact.
            points = [np.asarray(s["coordinate"]) + .85 * np.asarray(s["normals"][0]) for s in shown]
            radii = [.25 if s is selected else .18 if s["site_id"] in self.selected_sites else .12 for s in shown]
            colors = [(234, 179, 8) if s["site_id"] in self.highlighted_site_ids else
                      palette.get(s["site_type"], (100, 116, 139)) if s["site_id"] in self.selected_sites
                      else (145, 153, 166) for s in shown]
            actor = self.workbench.glyph(points, radii, colors)
            actor.PickableOff()
        if selected is not None:
            start = np.asarray(selected["coordinate"])
            for normal in selected["normals"]:
                end = start + np.asarray(normal) * 1.25
                self._tube(start, end, .025, (.15, .4, .85))

    def set_interaction_quality(self, enabled):
        enabled = bool(enabled)
        if enabled == self.interacting:
            return
        self.interacting = enabled
        if self.profile == "remote":
            self.sphere_source.SetThetaResolution(12 if enabled else 20)
            self.sphere_source.SetPhiResolution(10 if enabled else 16)
        else:
            self.sphere_source.SetThetaResolution(16 if enabled else 32)
            self.sphere_source.SetPhiResolution(12 if enabled else 24)

    def focus(self, target="adsorbate", view="isometric"):
        indices = sorted(self.adsorbate) if target == "adsorbate" and self.adsorbate else self.visible_indices
        points = self.coords[indices]
        if target != "adsorbate" and self.image_spheres:
            points = np.vstack((points, [item["coordinate"] for item in self.image_spheres]))
        if target == "whole" and self.show_cell:
            cell = np.asarray(self.scene["cell"], dtype=float)
            vertices = [np.array([a, b, c]) @ cell
                        for a in (0, 1) for b in (0, 1) for c in (0, 1)]
            points = np.vstack((points, vertices))
        low, high = points.min(axis=0), points.max(axis=0)
        center = (low + high) / 2
        span = max(float(np.max(high - low)) + 2.0, 5.5 if target == "adsorbate" else 7.0)
        directions = {"top": np.array([0.0, 0.0, 1.0]),
                      "side": np.array([0.0, -1.0, 0.0]),
                      "isometric": np.array([0.9, -1.2, 0.8])}
        direction = directions.get(view, directions["isometric"])
        direction = direction / np.linalg.norm(direction)
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(*center)
        camera.SetPosition(*(center + direction * span * 2.5))
        camera.SetViewUp(*(np.array([0, 1, 0]) if view == "top" else np.array([0, 0, 1])))
        up = np.asarray(camera.GetViewUp(), dtype=float)
        right = np.cross(camera.GetDirectionOfProjection(), up)
        right /= np.linalg.norm(right)
        up = np.cross(right, camera.GetDirectionOfProjection())
        width, height = self.window.GetSize()
        aspect = width / height if width > 0 and height > 0 else 1.
        vertical = float(np.ptp(points @ up))
        horizontal = float(np.ptp(points @ right))
        # Fit the projected cell and atom radii, including narrow viewports
        # when the settings panel is open.
        padding = max(self._atom_radius(index) for index in indices) + .3
        camera.SetParallelScale(max(vertical / 2 + padding, (horizontal / 2 + padding) / aspect, 2.5))
        camera.SetViewAngle(30)
        self.renderer.ResetCameraClippingRange()

    def pick(self, x, y):
        # Glyphs share a single GPU actor. Project sphere centres and radii,
        # then choose the nearest visible depth among screen-space hits.
        camera = self.renderer.GetActiveCamera()
        direction = np.array(camera.GetDirectionOfProjection())
        right = np.cross(direction, camera.GetViewUp())
        right /= np.linalg.norm(right)
        candidates = []
        for glyph_index, item in enumerate(self.glyph_atoms):
            index = item["index"]
            point = np.array(item["coordinate"])
            self.renderer.SetWorldPoint(*point, 1.0)
            self.renderer.WorldToDisplay()
            px, py, depth = self.renderer.GetDisplayPoint()
            edge = point + right * self._atom_radius(index)
            self.renderer.SetWorldPoint(*edge, 1.0)
            self.renderer.WorldToDisplay()
            ex, ey, _ = self.renderer.GetDisplayPoint()
            radius = max(4.0, float(np.hypot(ex - px, ey - py)))
            if np.hypot(float(x) - px, float(y) - py) <= radius and 0 <= depth <= 1:
                candidates.append((depth, glyph_index))
        self.last_pick_atom = self.glyph_atoms[min(candidates)[1]] if candidates else None
        return self.last_pick_atom["index"] if self.last_pick_atom is not None else None

    def _visible_sites(self):
        sites = [s for s in self.scene.get("site_markers", [])
                 if self.visible_site_ids is None or s["site_id"] in self.visible_site_ids]
        if self.selected_site and not any(s["site_id"] == self.selected_site for s in sites[:2000]):
            selected = next((s for s in sites if s["site_id"] == self.selected_site), None)
            if selected is not None:
                sites = [selected, *(s for s in sites if s["site_id"] != self.selected_site)]
        return sites

    def projected_sites(self):
        for site in self._visible_sites()[:2000]:
            point = np.asarray(site["coordinate"]) + .85 * np.asarray(site["normals"][0])
            self.renderer.SetWorldPoint(*point, 1.)
            self.renderer.WorldToDisplay()
            px, py, depth = self.renderer.GetDisplayPoint()
            if 0 <= depth <= 1:
                yield site["site_id"], px, py, depth

    def pick_site(self, x, y):
        candidates = [(depth, site_id) for site_id, px, py, depth in self.projected_sites()
                      if np.hypot(x - px, y - py) <= 9]
        return min(candidates)[1] if candidates else None

    def sites_in_box(self, x0, y0, x1, y1):
        xmin, xmax = sorted((x0, x1))
        ymin, ymax = sorted((y0, y1))
        return [site_id for site_id, x, y, _ in self.projected_sites() if xmin <= x <= xmax and ymin <= y <= ymax]

    def export_png(self, destination, scale=1):
        path = Path(destination).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.window.Render()
        capture = vtkWindowToImageFilter()
        capture.SetInput(self.window)
        capture.SetScale(int(scale))
        capture.SetInputBufferTypeToRGB()
        capture.ReadFrontBufferOff()
        capture.Update()
        writer = vtkPNGWriter()
        writer.SetFileName(str(path))
        writer.AddText("Description", json.dumps({
            "bond_provenance": self.scene.get("bond_provenance", {"kind": self.scene.get("bond_source")}),
            "bond_source_label": self.scene.get("bond_source_label"),
            "line_styles": {"explicit_molecular_bonds": "solid_element_color",
                            "inferred_molecular_bonds": "dashed_element_color",
                            "surface_contacts": "dashed_grey"},
            "contact_source": self.scene.get("contact_source"),
            "contact_note": self.scene.get("contact_note"),
            "anchor_poscar_indices": [index + 1 for index in sorted(self.anchors)],
            "displayed_periodic_images": self.image_spheres,
            "preview_selection": self.scene.get("preview_selection", []),
            "preview_selection_visible": self.scene.get("preview_selection_visible", []),
            "preview_selection_styles": self.scene.get("preview_selection_styles", {}),
            "surface_contacts": self.scene.get("contacts", []),
        }, ensure_ascii=True))
        writer.SetInputConnection(capture.GetOutputPort())
        writer.Write()
        if not path.is_file() or path.stat().st_size == 0:
            raise OSError(f"PNG 没有成功写入：{path}")
        return path


def render_png(scene, destination, size=(1400, 1000), view="isometric"):
    """Render without Qt; this path never creates an interactive window."""
    window = vtkRenderWindow()
    window.SetOffScreenRendering(True)
    window.SetSize(*size)
    drawing = MolecularRenderer(scene, window)
    drawing.focus("whole", view=view)
    try:
        return drawing.export_png(destination)
    finally:
        window.Finalize()


def create_window(scene, title="吸附构型 · 三维预览", *, on_close=None, render_profile="desktop"):
    """Construct a native window after QApplication has been created."""
    from PySide6 import QtCore, QtGui, QtWidgets

    class NativeCanvas(QtWidgets.QWidget):
        atomSelected = QtCore.Signal(int)
        expandRequested = QtCore.Signal()

        def __init__(self, parent):
            super().__init__(parent)
            self.setMinimumSize(500, 400)
            self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
            self.setMouseTracking(True)
            window = vtkRenderWindow()
            window.SetOffScreenRendering(True)
            self.drawing = MolecularRenderer(scene, window, profile=render_profile)
            self.image = None
            self.pending = False
            self.ready = False
            self.rendering = False
            self.interacting = False
            self.viewport_aspect = None
            self.last_position = None
            self.start_position = None
            self.render_timer = QtCore.QTimer(self)
            self.render_timer.setSingleShot(True)
            self.render_timer.timeout.connect(self.refresh)
            self.detail_timer = QtCore.QTimer(self)
            self.detail_timer.setSingleShot(True)
            self.detail_timer.timeout.connect(self.restore_quality)

        def refresh(self):
            self.render_timer.stop()
            self.pending = False
            if not self.ready or self.rendering:
                return
            self.rendering = True
            try:
                self.drawing.set_interaction_quality(self.interacting)
                width, height = max(100, self.width()), max(100, self.height())
                if self.drawing.profile == "remote":
                    limit_x, limit_y = (400, 300) if self.interacting else (720, 540)
                else:
                    limit_x, limit_y = (600, 450) if self.interacting else (1200, 900)
                scale = min(1.0, limit_x / width, limit_y / height)
                self.drawing.window.SetSize(int(width * scale), int(height * scale))
                aspect = width / height
                if self.viewport_aspect is None:
                    owner = self.window()
                    self.drawing.focus(owner.focus_target, owner.view_name)
                elif self.drawing.renderer.GetActiveCamera().GetParallelProjection():
                    factor = min(self.viewport_aspect, 1.) / min(aspect, 1.)
                    camera = self.drawing.renderer.GetActiveCamera()
                    camera.SetParallelScale(camera.GetParallelScale() * factor)
                self.viewport_aspect = aspect
                self.drawing.renderer.ResetCameraClippingRange()
                self.drawing.window.Render()
                capture = vtkWindowToImageFilter()
                capture.SetInput(self.drawing.window)
                capture.SetInputBufferTypeToRGB()
                capture.ReadFrontBufferOff()
                capture.ShouldRerenderOff()
                capture.Update()
                data = capture.GetOutput()
                width, height, _ = data.GetDimensions()
                pixels = vtk_to_numpy(data.GetPointData().GetScalars())
                pixels = pixels.reshape(height, width, 3)[::-1].copy()
                self.image = QtGui.QImage(
                    pixels.data, width, height, pixels.strides[0], QtGui.QImage.Format.Format_RGB888
                ).copy()
                self.update()
            finally:
                self.rendering = False

        def schedule_refresh(self):
            if self.ready and not self.pending:
                self.pending = True
                self.render_timer.start(33)

        def restore_quality(self):
            self.interacting = False
            self.schedule_refresh()

        def stop(self):
            self.ready = False
            self.render_timer.stop()
            self.detail_timer.stop()
            self.pending = False

        def paintEvent(self, event):
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
            if self.image is None:
                painter.fillRect(self.rect(), QtGui.QColor("#F7F9FC"))
            else:
                painter.drawImage(self.rect(), self.image)
            painter.end()

        def resizeEvent(self, event):
            super().resizeEvent(event)
            self.schedule_refresh()

        def mousePressEvent(self, event):
            self.detail_timer.stop()
            self.last_position = event.position()
            self.start_position = event.position()
            event.accept()

        def mouseMoveEvent(self, event):
            if self.last_position is None or not event.buttons():
                return
            position = event.position()
            self.interacting = True
            dx, dy = position.x() - self.last_position.x(), position.y() - self.last_position.y()
            self.last_position = position
            camera = self.drawing.renderer.GetActiveCamera()
            pan = bool(event.buttons() & (QtCore.Qt.MouseButton.MiddleButton
                                         | QtCore.Qt.MouseButton.RightButton))
            pan = pan or bool(event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
            if pan:
                direction = np.asarray(camera.GetDirectionOfProjection())
                up = np.asarray(camera.GetViewUp())
                right = np.cross(direction, up)
                right /= np.linalg.norm(right)
                up = np.cross(right, direction)
                if camera.GetParallelProjection():
                    units = 2 * camera.GetParallelScale() / max(1, self.height())
                else:
                    units = (2 * camera.GetDistance()
                             * np.tan(np.deg2rad(camera.GetViewAngle()) / 2) / max(1, self.height()))
                movement = (-dx * right + dy * up) * units
                camera.SetPosition(*(np.array(camera.GetPosition()) + movement))
                camera.SetFocalPoint(*(np.array(camera.GetFocalPoint()) + movement))
            else:
                camera.Azimuth(-dx * 0.55)
                camera.Elevation(dy * 0.55)
                camera.OrthogonalizeViewUp()
            self.schedule_refresh()
            event.accept()

        def mouseReleaseEvent(self, event):
            if self.start_position is not None:
                distance = event.position() - self.start_position
                if abs(distance.x()) + abs(distance.y()) < 4:
                    width, height = self.drawing.window.GetSize()
                    x = event.position().x() * width / max(1, self.width())
                    y = (self.height() - event.position().y() - 1) * height / max(1, self.height())
                    index = self.drawing.pick(x, y)
                    if index is not None:
                        self.atomSelected.emit(index)
            self.last_position = self.start_position = None
            self.restore_quality()
            event.accept()

        def wheelEvent(self, event):
            self.interacting = True
            factor = 1.15 ** (event.angleDelta().y() / 120)
            camera = self.drawing.renderer.GetActiveCamera()
            if camera.GetParallelProjection():
                camera.SetParallelScale(max(0.02, camera.GetParallelScale() / factor))
            else:
                camera.Dolly(factor)
            self.schedule_refresh()
            self.detail_timer.start(150)
            event.accept()

        def mouseDoubleClickEvent(self, event):
            self.expandRequested.emit()
            event.accept()

    class ViewerWindow(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle(title)
            self.resize(1180, 820)
            self.setMinimumSize(850, 600)
            self.scene = scene
            self.focus_target = "whole"
            self.view_name = "isometric"
            root = QtWidgets.QWidget(self)
            row = QtWidgets.QHBoxLayout(root)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(0)
            self.setCentralWidget(root)
            panel = QtWidgets.QWidget()
            panel.setMinimumWidth(220)
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFixedWidth(260)
            scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
            scroll.setWidget(panel)
            self.controls_panel = scroll
            panel.setStyleSheet(
                "QWidget { background: #f7f9fc; color: #263849; }"
                "QGroupBox { font-weight: 600; border: 1px solid #d9e1e9;"
                " border-radius: 6px; margin-top: 12px; padding-top: 10px; }"
                "QGroupBox::title { subcontrol-origin: margin; left: 10px; }"
                "QPushButton { padding: 6px 8px; }"
            )
            controls = QtWidgets.QVBoxLayout(panel)
            controls.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)
            controls.setContentsMargins(14, 18, 14, 14)
            heading = QtWidgets.QLabel("分子球棍预览")
            heading.setStyleSheet("font-size: 18px; font-weight: 700; color: #19364d;")
            controls.addWidget(heading)
            self.counts = QtWidgets.QLabel(
                f"吸附物 {len(scene['adsorbate_indices'])} 原子"
                f"  ·  基底 {len(scene['coords']) - len(scene['adsorbate_indices'])} 原子"
            )
            self.counts.setWordWrap(True)
            controls.addWidget(self.counts)

            style = QtWidgets.QGroupBox("显示")
            form = QtWidgets.QVBoxLayout(style)
            self.representation = QtWidgets.QComboBox()
            self.representation.addItems(["球棍模型", "空间填充（半径示意）"])
            self.representation.currentIndexChanged.connect(self.update_display)
            form.addWidget(self.representation)
            self.substrate = QtWidgets.QComboBox()
            side_label = {"top": "上表面", "bottom": "下表面", "both": "双面"}.get(scene.get("surface_side"), "吸附侧")
            self.substrate.addItems([f"基底：{side_label}两层（≤2000）", "基底：全部层（≤2000）"])
            self.substrate.setCurrentIndex(1)
            self.substrate.setToolTip("基底超过2000个原子时，只预览距离吸附物最近的2000个原子。POSCAR保持完整。")
            self.substrate.currentIndexChanged.connect(self.update_display)
            form.addWidget(self.substrate)
            self.labels = QtWidgets.QCheckBox("显示吸附物原子编号")
            self.labels.setChecked(False)
            self.labels.toggled.connect(self.update_display)
            form.addWidget(self.labels)
            self.cell = QtWidgets.QCheckBox("显示晶胞边框")
            self.cell.setChecked(True)
            self.cell.toggled.connect(self.update_display)
            form.addWidget(self.cell)
            self.contacts = QtWidgets.QCheckBox("显示预期/几何接触（虚线）")
            self.contacts.toggled.connect(self.update_display)
            form.addWidget(self.contacts)
            controls.addWidget(style)

            camera_group = QtWidgets.QGroupBox("视角")
            camera_layout = QtWidgets.QVBoxLayout(camera_group)
            self.perspective = QtWidgets.QCheckBox("透视投影")
            self.perspective.toggled.connect(self.update_projection)
            camera_layout.addWidget(self.perspective)
            for text, preset in (("等轴测", "isometric"), ("俯视", "top"), ("侧视", "side")):
                button = QtWidgets.QPushButton(text)
                button.clicked.connect(lambda checked=False, name=preset: self.choose_view(name))
                camera_layout.addWidget(button)
            focus_row = QtWidgets.QHBoxLayout()
            for text, target in (("聚焦吸附物", "adsorbate"), ("整个结构", "whole")):
                button = QtWidgets.QPushButton(text)
                button.clicked.connect(lambda checked=False, value=target: self.choose_focus(value))
                focus_row.addWidget(button)
            camera_layout.addLayout(focus_row)
            controls.addWidget(camera_group)

            explanation = QtWidgets.QLabel(
                "彩色实线：显式分子键或来源未记录的保存键。"
                "\n彩色短划线：坐标／距离推断键；双键／三键按键级显示。"
                "\n琥珀虚线：预期接触；灰色虚线：几何近邻。两者均不是已确认化学键。"
                "\n基底仅画原子球，避免密集连线。"
                "\n编号后的 * 表示当前结合原子。"
            )
            explanation.setWordWrap(True)
            explanation.setStyleSheet("font-size: 12px; color: #536575;")
            controls.addWidget(explanation)
            self.contact_source_label = QtWidgets.QLabel(
                f"表面接触来源：{'候选生成器的预期接触假设' if scene.get('contact_source') == 'expected_contact' else '按当前坐标推断的几何近邻'}"
            )
            self.contact_source_label.setWordWrap(True)
            controls.addWidget(self.contact_source_label)
            source = {"provided": "已保存键记录（原始来源未记录）",
                      "coordinate_inferred": "坐标推断的分子图与键级",
                      "geometric_inferred": "由几何推断（单键）",
                      "unavailable": "未提供"}
            bond_source = QtWidgets.QLabel("分子键：" + scene.get("bond_source_label", source.get(
                scene.get("bond_source", "unavailable"), str(scene.get("bond_source"))
            )))
            self.bond_source_label = bond_source
            bond_source.setWordWrap(True)
            controls.addWidget(bond_source)
            self.atom_info = QtWidgets.QLabel("点击原子可查看元素和 POSCAR 编号。")
            self.atom_info.setWordWrap(True)
            self.atom_info.setStyleSheet("background: #eaf0f5; padding: 10px; border-radius: 5px;")
            controls.addWidget(self.atom_info)
            controls.addStretch()
            export = QtWidgets.QPushButton("导出 PNG")
            export.clicked.connect(self.save_png)
            controls.addWidget(export)
            for button in panel.findChildren(QtWidgets.QPushButton):
                button.setMinimumHeight(32)
            for combo in panel.findChildren(QtWidgets.QComboBox):
                combo.setMinimumHeight(30)
            row.addWidget(scroll)
            self.vtk_widget = NativeCanvas(root)
            row.addWidget(self.vtk_widget, 1)
            self.drawing = self.vtk_widget.drawing
            self.vtk_widget.atomSelected.connect(self.show_atom)
            self.statusBar().showMessage("左键旋转 · 中键平移 · 滚轮缩放 · 默认正交投影")
            action = QtGui.QAction("导出 PNG", self)
            action.setShortcut(QtGui.QKeySequence("Ctrl+S"))
            action.triggered.connect(self.save_png)
            self.addAction(action)
            close_action = QtGui.QAction("关闭预览", self)
            close_action.setShortcut(QtGui.QKeySequence.Close)
            close_action.triggered.connect(self.close)
            self.addAction(close_action)
            self._initialized = False
            self.update_display()
            self.drawing.focus("whole")

        def update_counts(self):
            total = len(self.drawing.coords) - len(self.drawing.adsorbate)
            shown = len(self.drawing.visible_indices) - len(self.drawing.adsorbate)
            self.counts.setText(
                f"吸附物 {len(self.drawing.adsorbate)} 原子"
                f"\n基底显示 {shown} / {total} 原子"
                + f"\n候选侧别：{ {'top': '上表面', 'bottom': '下表面', 'both': '双面'}.get(self.scene.get('surface_side'), '按吸附物邻近侧推断')}"
                + ("\n大结构仅预览吸附物邻近区域。" if total > 2000 else "")
                + (f"\n接触镜像球 {len(self.drawing.image_spheres)} 个。" if self.drawing.image_spheres else "")
                + (f"\n另有 {self.drawing.omitted_image_sphere_count} 个镜像端点超出显示上限。"
                   if self.drawing.omitted_image_sphere_count else "")
                + (f"\n编号显示 {len(self.drawing.label_indices)} / {len(self.drawing.adsorbate)}。"
                   if len(self.drawing.adsorbate) > self.drawing.max_labels else "")
                + ("\n" + self.scene["cell_representation"]["note"] if self.scene.get("cell_representation") else "")
            )

        def set_scene(self, value, camera=None):
            """Reuse the GL window and controls when browsing another candidate."""
            canvas = self.vtk_widget
            canvas.stop()
            canvas.image = None
            old = self.drawing
            old.window.RemoveRenderer(old.renderer)
            self.scene = value
            self.drawing = canvas.drawing = MolecularRenderer(value, old.window, profile=old.profile)
            self.contact_source_label.setText("表面接触来源：" + (
                "候选生成器的预期接触假设" if value.get("contact_source") == "expected_contact" else "按当前坐标推断的几何近邻"))
            self.bond_source_label.setText("分子键：" + value.get("bond_source_label", "来源未记录"))
            self.atom_info.setText("点击原子可查看元素和 POSCAR 编号。")
            self.update_display()
            self.update_projection(self.perspective.isChecked())
            if camera:
                from .preview_worker import _restore_camera
                _restore_camera(self.drawing.renderer.GetActiveCamera(), camera)
            else:
                self.drawing.focus(self.focus_target, self.view_name)
            canvas.ready = True
            canvas.schedule_refresh()

        def camera_state(self):
            from .preview_worker import _camera_state
            return _camera_state(self.drawing.renderer.GetActiveCamera())

        def initialize(self):
            if not self._initialized:
                self._initialized = True
                self.vtk_widget.ready = True
                self.vtk_widget.refresh()

        def update_display(self, *_):
            if not hasattr(self, "drawing"):
                return
            self.drawing.mode = "space_filling" if self.representation.currentIndex() else "ball_stick"
            self.drawing.all_substrate = bool(self.substrate.currentIndex())
            self.drawing.show_labels = self.labels.isChecked()
            self.drawing.show_cell = self.cell.isChecked()
            self.drawing.show_contacts = self.contacts.isChecked()
            self.drawing.rebuild()
            self.update_counts()
            self.vtk_widget.schedule_refresh()

        def update_projection(self, checked):
            self.drawing.renderer.GetActiveCamera().SetParallelProjection(not checked)
            self.vtk_widget.schedule_refresh()

        def choose_view(self, name):
            self.view_name = name
            self.drawing.focus(self.focus_target, name)
            self.vtk_widget.schedule_refresh()

        def choose_focus(self, target):
            self.focus_target = target
            self.drawing.focus(target, self.view_name)
            self.vtk_widget.schedule_refresh()

        def show_atom(self, index):
            kind = "吸附物" if index in self.drawing.adsorbate else "基底"
            selected = self.drawing.last_pick_atom
            selected = selected if selected is not None and selected["index"] == index else None
            xyz = np.array(selected["coordinate"]) if selected is not None else self.drawing.coords[index]
            image = selected["image"] if selected is not None else [0, 0, 0]
            self.atom_info.setText(
                f"{self.drawing.symbols[index]} · POSCAR #{index + 1} · {kind}"
                + (f"\n周期镜像 {tuple(image)}" if any(image) else "")
                + f"\n表面坐标 ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}) Å"
            )

        def save_png(self):
            destination, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "导出三维预览", "adsorption_preview.png", "PNG 图片 (*.png)"
            )
            if not destination:
                return
            try:
                path = self.drawing.export_png(destination, scale=2)
            except OSError as error:
                QtWidgets.QMessageBox.warning(self, "导出失败", str(error))
            else:
                self.statusBar().showMessage(f"已保存：{path}", 7000)

        def closeEvent(self, event):
            if on_close is not None:
                try:
                    on_close(self)
                except (OSError, ValueError) as error:
                    QtWidgets.QMessageBox.warning(self, "浏览状态未保存", str(error))
                    event.ignore()
                    return
            self.vtk_widget.stop()
            event.accept()
            QtCore.QCoreApplication.quit()

    return ViewerWindow()


def _parser():
    parser = argparse.ArgumentParser(description="原生三维吸附构型球棍预览")
    parser.add_argument("--poscar", required=True)
    parser.add_argument("--metadata")
    parser.add_argument("--anchor", type=int, help="结合原子的 POSCAR 索引，从 1 开始")
    parser.add_argument("--screenshot", help="导出 PNG；不打开交互窗口")
    parser.add_argument("--off-screen", action="store_true", help="使用 VTK 离屏渲染")
    parser.add_argument("--view", choices=["isometric", "top", "side"], default="isometric")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    from adsorption_support.viewer_scene import build_scene

    scene = build_scene(
        Path(args.poscar).expanduser().resolve(),
        Path(args.metadata).expanduser().resolve() if args.metadata else None,
        center_adsorbate=True,
    )
    if args.anchor is not None:
        if not 1 <= args.anchor <= len(scene["coords"]):
            raise ValueError("结合原子的 POSCAR 索引超出范围。")
        scene["anchor_indices"] = list(dict.fromkeys([*scene.get("anchor_indices", []), args.anchor - 1]))
    if args.off_screen or args.screenshot:
        destination = args.screenshot or "adsorption_preview.png"
        print(render_png(scene, destination, view=args.view))
        return 0
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    app.setApplicationName("Adsorption Enumerator Preview")
    window = create_window(scene, title=f"吸附构型 · {Path(args.poscar).name}")
    window.show()
    app.processEvents()
    window.initialize()
    if args.view != "isometric":
        window.choose_view(args.view)
    try:
        return app.exec()
    finally:
        window.drawing.window.Finalize()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, ImportError) as error:
        print(f"预览失败：{error}", file=sys.stderr)
        raise SystemExit(2) from error
