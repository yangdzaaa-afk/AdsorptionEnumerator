"""Renderer and real offscreen-export checks without opening user windows."""

import json
import os
from pathlib import Path
import subprocess
import struct
import sys

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Poscar
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOImage import vtkPNGReader

from adsorption_support.viewer import (
    MolecularRenderer,
    color_rgb,
    parallel_bond_segments,
    render_png,
    visible_atom_indices,
)


def simple_scene():
    return {
        "coords": [[0, 0, 0], [0, 0, 2], [0, 0, 4],
                   [-1.16, 0, 6], [0, 0, 6], [1.16, 0, 6]],
        "symbols": ["Cu", "Cu", "Cu", "O", "C", "O"],
        "adsorbate_indices": [3, 4, 5],
        "anchor_indices": [4],
        "bonds": [{"i": 3, "j": 4, "order": 2, "source": "provided"},
                  {"i": 4, "j": 5, "order": 2, "source": "provided"}],
        "bond_source": "provided",
        "contacts": [{"i": 4, "j": 2, "j_coords": [0, 0, 4], "distance": 2.0}],
        "cell": [[6, 0, 0], [0, 6, 0], [0, 0, 16]],
        "radii": [1.32, 1.32, 1.32, 0.66, 0.76, 0.66],
        "colors": ["#C88033"] * 3 + ["#FF0D0D", "#606060", "#FF0D0D"],
    }


def test_molecule_numbers_avoid_projected_double_bonds_after_rotation_and_zoom():
    scene = simple_scene()
    scene.update(coords=[[0, 0, 1.16], [0, 0, 0], [0, 0, -1.16]],
                 symbols=["O", "C", "O"], adsorbate_indices=[0, 1, 2], anchor_indices=[],
                 bonds=[{"i": 0, "j": 1, "order": 2}, {"i": 1, "j": 2, "order": 2}],
                 contacts=[], radii=scene["radii"][3:], colors=scene["colors"][3:])
    drawing = MolecularRenderer(scene)
    try:
        drawing.window.SetOffScreenRendering(True)
        drawing.window.SetSize(432, 324)
        drawing.show_cell = False
        drawing.show_labels = True
        drawing.rebuild()
        drawing.focus("whole", "side")
        camera = drawing.renderer.GetActiveCamera()
        for axis in (0, 1):
            if axis:
                camera.Roll(90)
                camera.Zoom(1.2)
                drawing.window.SetSize(278, 236)
            drawing.position_molecule_labels()
            drawing.window.Render()
            labels = {prop.GetInput(): prop for prop in drawing.renderer.GetViewProps()
                      if prop.IsA("vtkBillboardTextActor3D")}
            radius = drawing.draw_radii[1] * drawing.window.GetSize()[1] / (2 * camera.GetParallelScale())
            assert abs(labels["C 2"].GetDisplayOffset()[axis]) > radius + 6
            for index, symbol in enumerate(scene["symbols"]):
                actor = labels[f"{symbol} {index + 1}"]
                assert not actor.GetPickable()
                drawing.renderer.SetWorldPoint(*scene["coords"][index], 1.)
                drawing.renderer.WorldToDisplay()
                x, y, _ = drawing.renderer.GetDisplayPoint()
                assert drawing.pick(x, y) == index
    finally:
        drawing.window.Finalize()


def test_site_markers_support_direct_pick_and_projected_box_without_changing_coordinates():
    scene = simple_scene()
    scene["site_markers"] = [{"site_id": "s1", "site_type": "ontop", "coordinate": [0, 0, 7],
                               "normals": [[0, 0, 1]]},
                              {"site_id": "s2", "site_type": "bridge", "coordinate": [2, 0, 7],
                               "normals": [[0, 0, 1]]}]
    original = np.asarray(scene["coords"]).copy()
    drawing = MolecularRenderer(scene)
    try:
        drawing.window.SetOffScreenRendering(True)
        drawing.window.SetSize(600, 600)
        drawing.selected_sites = {"s1"}
        drawing.selected_site = "s1"
        drawing.rebuild()
        drawing.focus("whole", "top")
        drawing.window.Render()
        drawing.renderer.SetWorldPoint(0, 0, 7.85, 1.)
        drawing.renderer.WorldToDisplay()
        x, y, _ = drawing.renderer.GetDisplayPoint()
        assert drawing.pick_site(x, y) == "s1"
        assert "s1" in drawing.sites_in_box(x - 2, y - 2, x + 2, y + 2)
        assert set(drawing.sites_in_box(0, 0, 600, 600)) == {"s1", "s2"}
        drawing.visible_site_ids = {"s1"}
        drawing.highlighted_site_ids = {"s1"}
        drawing.rebuild()
        assert set(drawing.sites_in_box(0, 0, 600, 600)) == {"s1"}
        np.testing.assert_array_equal(drawing.coords, original)
    finally:
        drawing.window.Finalize()


def test_two_top_layers_retain_adsorbate_but_hide_deeper_substrate():
    scene = simple_scene()
    assert visible_atom_indices(scene) == [1, 2, 3, 4, 5]
    assert visible_atom_indices(scene, all_substrate=True) == list(range(6))


def test_bottom_candidate_shows_bottom_two_layers_instead_of_top():
    scene = simple_scene()
    scene["surface_side"] = "bottom"
    scene["coords"][3:] = [[-1.16, 0, -2], [0, 0, -2], [1.16, 0, -2]]
    scene["contacts"] = [{"i": 4, "j": 0, "j_coords": [0, 0, 0], "distance": 2.0}]
    assert visible_atom_indices(scene) == [0, 1, 3, 4, 5]
    del scene["surface_side"]
    assert visible_atom_indices(scene) == [0, 1, 3, 4, 5]


def test_both_sides_and_actual_contact_endpoints_stay_visible_within_cap():
    scene = {
        "coords": [[0, 0, z] for z in (0, 2, 4, 6, 8)] + [[0, 0, -2], [0, 0, 10]],
        "adsorbate_indices": [5, 6], "surface_side": "both", "contacts": [],
    }
    assert visible_atom_indices(scene) == [0, 1, 3, 4, 5, 6]
    scene["contacts"] = [{"i": 5, "j": 2, "j_coords": [0, 0, 4]}]
    visible = visible_atom_indices(scene, max_substrate=3)
    assert 2 in visible
    assert {5, 6} <= set(visible)
    assert sum(index < 5 for index in visible) == 3


def test_large_bottom_and_both_scenes_preserve_contact_side_under_default_cap():
    per_layer = 600
    substrate = [
        [float(index % 30), float(index // 30), float(layer)]
        for layer in range(8) for index in range(per_layer)
    ]
    for side, ads_coords in (("bottom", [[15, 10, -2]]), ("both", [[15, 10, -2], [15, 10, 9]])):
        count = len(substrate)
        endpoints = [0] if side == "bottom" else [0, count - 1]
        scene = {
            "coords": substrate + ads_coords,
            "adsorbate_indices": list(range(count, count + len(ads_coords))),
            "surface_side": side,
            "contacts": [{"j": index} for index in endpoints],
        }
        visible = visible_atom_indices(scene)
        visible_substrate = [index for index in visible if index < count]
        assert len(visible_substrate) <= 2000
        assert set(endpoints) <= set(visible_substrate)
        assert set(scene["adsorbate_indices"]) <= set(visible)
        assert any(substrate[index][2] <= 1 for index in visible_substrate)
        if side == "both":
            assert any(substrate[index][2] >= 6 for index in visible_substrate)
        else:
            assert all(substrate[index][2] <= 1 for index in visible_substrate)


def test_double_and_triple_bonds_are_parallel_separated_real_geometry():
    first, second = np.array([0, 0, 0]), np.array([1.2, 0, 0])
    for order in (1, 2, 3):
        segments = parallel_bond_segments(first, second, order)
        assert len(segments) == order
        for start, end in segments:
            np.testing.assert_allclose(end - start, second - first)
        assert len({tuple(start) for start, _ in segments}) == order
    assert color_rgb("#FF0000") == (1.0, 0.0, 0.0)


def test_cell_has_twelve_opaque_continuous_edges_and_fits_whole_view():
    drawing = MolecularRenderer(simple_scene())
    try:
        drawing.show_cell = True
        drawing.rebuild()
        edges = [actor for actor in drawing.renderer.GetActors()
                 if np.allclose(actor.GetProperty().GetColor(), (.52, .56, .63))]
        assert len(edges) == 1  # Workbench batches all 12 solid cell edges.
        assert all(actor.GetProperty().GetOpacity() == 1 for actor in edges)
        for actor in edges:
            data = actor.GetMapper().GetInput()
            assert data.GetNumberOfLines() == 12
            assert actor.GetProperty().GetLineWidth() >= 1
        drawing.focus("whole")
        # The atom coordinates stop at z=6, but the complete cell reaches 16.
        assert drawing.renderer.GetActiveCamera().GetFocalPoint()[2] == 8
        drawing.window.SetOffScreenRendering(True)
        drawing.window.SetSize(320, 600)
        drawing.focus("whole")
        drawing.window.Render()
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    vertex = np.array([a, b, c]) @ np.asarray(drawing.scene["cell"])
                    drawing.renderer.SetWorldPoint(*vertex, 1)
                    drawing.renderer.WorldToDisplay()
                    x, y, _ = drawing.renderer.GetDisplayPoint()
                    assert 0 < x < 320 and 0 < y < 600
    finally:
        drawing.window.Finalize()


def test_renderer_defaults_separate_molecular_bonds_and_surface_contacts():
    drawing = MolecularRenderer(simple_scene())
    assert len(drawing.visible_indices) == 6
    assert drawing.show_cell and not drawing.show_labels
    assert drawing.atom_actor.GetMapper().GetClassName() == "vtkOpenGLGlyph3DMapper"
    assert drawing.bond_actor_count == 8  # two doubles, each split by element colour
    assert drawing.contact_actor_count == 0
    assert drawing.renderer.GetActiveCamera().GetParallelProjection()
    drawing.show_contacts = True
    drawing.rebuild()
    assert drawing.contact_actor_count > 0
    drawing.mode = "space_filling"
    drawing.rebuild()
    assert drawing.bond_actor_count == 0
    assert len(drawing.visible_indices) == 6
    drawing.window.Finalize()


def test_periodic_endpoint_has_real_sphere_glyph_identity_and_pick():
    scene = simple_scene()
    scene["anchor_indices"] = [3, 5]
    scene["contacts"] = [{"i": 5, "j": 2, "image": [1, 0, 0],
                          "j_coords": [6, 0, 4], "distance": 2.0}]
    drawing = MolecularRenderer(scene)
    try:
        drawing.show_labels = True
        drawing.rebuild()
        drawing.window.SetOffScreenRendering(True)
        drawing.window.SetSize(800, 600)
        drawing.focus("whole", "side")
        drawing.window.Render()
        glyphs = drawing.atom_actor.GetMapper().GetInput()
        points = vtk_to_numpy(glyphs.GetPoints().GetData())
        np.testing.assert_allclose(points[-1], [6, 0, 4])
        assert glyphs.GetNumberOfPoints() == len(drawing.visible_indices) + 1
        assert vtk_to_numpy(glyphs.GetPointData().GetArray("poscar_atom_index_zero_based"))[-1] == 2
        np.testing.assert_array_equal(vtk_to_numpy(glyphs.GetPointData().GetArray("periodic_image"))[-1], [1, 0, 0])
        np.testing.assert_array_equal(vtk_to_numpy(glyphs.GetPointData().GetArray("atom_color"))[-1], [200, 128, 51])
        assert drawing.label_indices[:2] == [3, 5]
        labels = [prop.GetInput() for prop in drawing.renderer.GetViewProps()
                  if prop.IsA("vtkBillboardTextActor3D")]
        assert "O 4 *" in labels and "O 6 *" in labels
        assert "Cu 3 (1, 0, 0)" in labels
        drawing.renderer.SetWorldPoint(6, 0, 4, 1)
        drawing.renderer.WorldToDisplay()
        x, y, _ = drawing.renderer.GetDisplayPoint()
        assert drawing.pick(x, y) == 2
        assert drawing.last_pick_atom["image"] == [1, 0, 0]
        np.testing.assert_allclose(drawing.last_pick_atom["coordinate"], [6, 0, 4])
        drawing.show_contacts = True
        drawing.rebuild()
        assert drawing.contact_actor_count > 0
    finally:
        drawing.window.Finalize()


def test_mirror_spheres_share_substrate_render_cap_with_primary_cell():
    scene = simple_scene()
    count = 2400
    scene["coords"] = [[float(index % 60), float(index // 60), 4] for index in range(count)] + [[0, 0, 6]]
    scene["symbols"] = ["Cu"] * count + ["O"]
    scene["radii"] = [1.32] * count + [.66]
    scene["colors"] = ["#C88033"] * count + ["#FF0D0D"]
    scene["adsorbate_indices"] = [count]
    scene["anchor_indices"] = [count]
    scene["bonds"] = []
    scene["contacts"] = [{"i": count, "j": 0, "image": [-1, 0, 0], "j_coords": [-6, 0, 4]}]
    drawing = MolecularRenderer(scene)
    try:
        assert drawing.substrate_glyph_count == 2000
        assert len(drawing.image_spheres) == 1
        assert count in drawing.visible_indices
        assert drawing.atom_actor.GetMapper().GetInput().GetNumberOfPoints() == 2001
    finally:
        drawing.window.Finalize()


def test_png_embeds_bond_and_contact_provenance_with_anchor_and_image_mapping(tmp_path):
    scene = simple_scene()
    scene.update(bond_source="coordinate_inferred", bond_source_label="坐标推断的分子图与键级",
                 bond_provenance={"source": "inferred_from_coordinates", "confidence": "inferred"},
                 contact_source="expected_contact", contact_note="intended placement, not confirmed")
    scene["anchor_indices"] = [3, 5]
    scene["contacts"][0].update(image=[1, 0, 0], j_coords=[6, 0, 4])
    data = render_png(scene, tmp_path / "provenance.png", size=(400, 300)).read_bytes()
    descriptions = []
    offset = 8
    while offset < len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        kind = data[offset + 4:offset + 8]
        content = data[offset + 8:offset + 8 + length]
        if kind == b"tEXt" and content.startswith(b"Description\0"):
            descriptions.append(json.loads(content.split(b"\0", 1)[1]))
        offset += length + 12
    assert len(descriptions) == 1
    description = descriptions[0]
    assert description["bond_provenance"]["source"] == "inferred_from_coordinates"
    assert description["anchor_poscar_indices"] == [4, 6]
    assert description["displayed_periodic_images"][0]["image"] == [1, 0, 0]
    assert description["contact_source"] == "expected_contact"


def test_vtk_offscreen_png_contains_coloured_spheres_and_white_background(tmp_path):
    destination = render_png(simple_scene(), tmp_path / "co2.png", size=(800, 600))
    assert destination.stat().st_size > 5000
    reader = vtkPNGReader()
    reader.SetFileName(str(destination))
    reader.Update()
    pixels = vtk_to_numpy(reader.GetOutput().GetPointData().GetScalars())
    assert reader.GetOutput().GetDimensions() == (800, 600, 1)
    assert np.mean(pixels.mean(axis=1) > 220) > 0.4
    assert np.count_nonzero((pixels[:, 0] > pixels[:, 1] * 1.5) & (pixels[:, 0] > 130)) > 100
    assert np.count_nonzero(pixels.mean(axis=1) < 180) > 1000


def test_cli_screenshot_uses_same_scene_with_explicit_double_bonds(tmp_path):
    structure = Structure(
        Lattice(np.diag([6, 6, 16])), ["Cu", "C", "O", "O"],
        [[0, 0, 4], [0, 0, 6], [-1.16, 0, 6], [1.16, 0, 6]],
        coords_are_cartesian=True,
    )
    poscar = tmp_path / "POSCAR"
    metadata = tmp_path / "metadata.json"
    screenshot = tmp_path / "cli_preview.png"
    Poscar(structure).write_file(poscar)
    metadata.write_text(json.dumps({
        "adsorbate_poscar_indices": [2, 3, 4],
        "adsorbate_bonds": [{"i": 2, "j": 3, "order": 2}, {"i": 2, "j": 4, "order": 2}],
    }), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "adsorption_support.viewer", "--poscar", str(poscar),
         "--metadata", str(metadata), "--anchor", "2", "--off-screen",
         "--screenshot", str(screenshot)],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert screenshot.stat().st_size > 5000


def test_native_canvas_event_loop_controls_and_close_complete_without_repaint_loop(tmp_path):
    screenshot = tmp_path / "native.png"
    code = """
import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
from adsorption_support.viewer import create_window
from adsorption_support.tests.test_viewer import simple_scene
app = QApplication([])
window = create_window(simple_scene())
window.show()
app.processEvents()
window.initialize()
assert window.vtk_widget.image is not None
assert max(window.drawing.window.GetSize()) <= 1200
def exercise():
    window.substrate.setCurrentIndex(1)
    window.contacts.setChecked(True)
    window.choose_view('side')
    window.representation.setCurrentIndex(1)
    window.vtk_widget.refresh()
    assert window.drawing.bond_actor_count == 0
    window.representation.setCurrentIndex(0)
    window.contacts.setChecked(False)
    window.choose_view('isometric')
    window.vtk_widget.interacting = True
    window.vtk_widget.refresh()
    assert max(window.drawing.window.GetSize()) <= 600
    assert window.drawing.sphere_source.GetThetaResolution() == 16
    assert not window.drawing.renderer.GetUseSSAO()
    window.vtk_widget.interacting = False
    window.vtk_widget.refresh()
    assert window.drawing.sphere_source.GetThetaResolution() == 32
    assert not window.drawing.renderer.GetUseSSAO()  # Workbench's white native style.
    assert window.grab().save(sys.argv[1])
    window.close()
    assert not window.vtk_widget.render_timer.isActive()
    assert not window.vtk_widget.detail_timer.isActive()
    print('native-controls-closed', flush=True)
QTimer.singleShot(50, exercise)
QTimer.singleShot(5000, app.quit)
app.exec()
window.drawing.window.Finalize()
"""
    result = subprocess.run(
        [sys.executable, "-u", "-c", code, str(screenshot)],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        capture_output=True, text=True, timeout=12, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "native-controls-closed" in result.stdout
    assert screenshot.stat().st_size > 5000
