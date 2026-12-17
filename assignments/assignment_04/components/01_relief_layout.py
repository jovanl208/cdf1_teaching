# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""Stones and toolpaths of the relief: the Zen flow relief (the assignment 3 flow field,
scaled to the slab) or, with layout_mode "isarmuendung", the mouth of the Isar.

Inputs:  panel_size, thickness, line_spacing, flow_angle (float, item),
         layout_mode (str: empty = zen, "isarmuendung"),
         tool_half_width, min_wall (float, item: the same sliders as 06)
Outputs: layout (Layout), toolpaths (curves at the slab top), kinds, stones (points),
         islands (closed curves, isarmuendung only), report
"""
import Rhino.Geometry as rg

from cdf.isarmuendung import isarmuendung_layout
from cdf.material_processes_1_relief import relief_layout, stone_points, toolpath_curves

if str(layout_mode or "").strip() == "isarmuendung":
    layout = isarmuendung_layout(panel_size=panel_size, half_width=tool_half_width, min_wall=min_wall)
    islands = [rg.PolylineCurve([rg.Point3d(x, y, thickness) for x, y in outline + outline[:1]])
               for outline in layout.islands]
    report = layout.report()
else:
    layout = relief_layout(panel_size, line_spacing, flow_angle)
    islands, report = [], repr(layout)
toolpaths, kinds = toolpath_curves(layout, thickness)
stones = stone_points(layout, thickness)
