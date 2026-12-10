"""Unmodified structure primitives from the user's vasp-workbench.

Source: release-7f5bcda/workbench_renderer.py, Scene.__init__/_poly/glyph/lines.
Only the surrounding module (protocol, volume analysis and CLI) is omitted.
Keep these methods identical when synchronizing the shared rendering code.
"""
# ruff: noqa: E701, E702
import numpy as np

SOURCE_REVISION = "7f5bcda"
SOURCE_SHA256 = "33fd6888808104b6e0c366ed6982a7fcdd17a15a2a3ce96c45d4fd6ef363c571"


class Scene:
    def __init__(self,window,legacy_actors=False):
        from vtkmodules.vtkRenderingCore import vtkRenderer
        self.window=window;self.renderer=vtkRenderer();self.renderer.SetBackground(1,1,1);window.AddRenderer(self.renderer)
        self.actors={};self.legacy_actors=legacy_actors;self.volume=None;self.selection=[];self.display={'show_cell':True,'show_labels':False,'show_bonds':True}
        self.profile={};self.camera_cache={};self.atom_count=0
    def _poly(self,points):
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkPolyData
        from vtkmodules.util.numpy_support import numpy_to_vtk
        data=vtkPolyData();vertices=vtkPoints();vertices.SetData(numpy_to_vtk(np.ascontiguousarray(points,dtype=np.float64),deep=True));data.SetPoints(vertices);return data
    def glyph(self,points,radii,colors,selection=False):
        from vtkmodules.vtkFiltersSources import vtkSphereSource
        from vtkmodules.vtkRenderingCore import vtkActor,vtkGlyph3DMapper
        from vtkmodules.util.numpy_support import numpy_to_vtk
        data=self._poly(points)
        scales=numpy_to_vtk(np.ascontiguousarray(radii),deep=True);scales.SetName('radius');data.GetPointData().AddArray(scales)
        rgb=numpy_to_vtk(np.ascontiguousarray(colors,dtype=np.uint8),deep=True);rgb.SetName('colors');data.GetPointData().SetScalars(rgb)
        sphere=vtkSphereSource();sphere.SetRadius(1);sphere.SetThetaResolution(16);sphere.SetPhiResolution(12)
        mapper=vtkGlyph3DMapper();mapper.SetInputData(data);mapper.SetSourceConnection(sphere.GetOutputPort());mapper.SetScaleArray('radius');mapper.SetScaleModeToScaleByMagnitude();mapper.SetColorModeToDirectScalars();mapper.ScalingOn()
        actor=vtkActor();actor.SetMapper(mapper);actor.GetProperty().SetSpecular(.18);actor.GetProperty().SetSpecularPower(24)
        if selection:actor.GetProperty().SetRepresentationToWireframe();actor.GetProperty().SetLineWidth(2);actor.GetProperty().LightingOff()
        self.renderer.AddActor(actor);return actor
    def lines(self,points,segments,color,radius=None):
        from vtkmodules.vtkCommonDataModel import vtkCellArray
        from vtkmodules.vtkFiltersCore import vtkTubeFilter
        from vtkmodules.vtkRenderingCore import vtkActor,vtkPolyDataMapper
        data=self._poly(points);cells=vtkCellArray()
        for a,b in segments:cells.InsertNextCell(2);cells.InsertCellPoint(int(a));cells.InsertCellPoint(int(b))
        data.SetLines(cells);mapper=vtkPolyDataMapper()
        if radius:
            tube=vtkTubeFilter();tube.SetInputData(data);tube.SetRadius(radius);tube.SetNumberOfSides(6);tube.CappingOn();mapper.SetInputConnection(tube.GetOutputPort())
        else:mapper.SetInputData(data)
        actor=vtkActor();actor.SetMapper(mapper);actor.GetProperty().SetColor(*color);actor.GetProperty().SetLineWidth(1.2);self.renderer.AddActor(actor);return actor
