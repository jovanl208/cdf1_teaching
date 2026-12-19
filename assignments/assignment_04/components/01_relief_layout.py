# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""Stones and toolpaths of the relief: the mouth of the Isar (isarmuendung.py), checked
against the tool's limits.

Inputs:  panel_size, thickness (float, item),
         tool_half_width, min_wall (float, item: the same sliders as 06)
Outputs: layout (IsarLayout), toolpaths (curves, each at the depth of its layer), kinds,
         stones (points), islands (closed curves), report
"""
import Rhino.Geometry as rg

from cdf.isarmuendung import isarmuendung_layout
from cdf.material_processes_1_relief import stone_points, toolpath_curves

layout = isarmuendung_layout(panel_size=panel_size, half_width=tool_half_width, min_wall=min_wall)
toolpaths, kinds = toolpath_curves(layout, thickness)
stones = stone_points(layout, thickness)
islands = [rg.PolylineCurve([rg.Point3d(x, y, thickness) for x, y in outline + outline[:1]])
           for outline in layout.islands]
report = layout.report()
