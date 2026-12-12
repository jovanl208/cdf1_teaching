# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""Stones and toolpaths of the Zen flow relief (the assignment 3 flow field, scaled to the slab).

Inputs:  panel_size, thickness, line_spacing, flow_angle (float, item)
Outputs: layout (Layout), toolpaths (curves at the slab top), kinds ("ring" / "line"), stones (points)
"""
from cdf.material_processes_1_relief import relief_layout, stone_points, toolpath_curves

layout = relief_layout(panel_size, line_spacing, flow_angle)
toolpaths, kinds = toolpath_curves(layout, thickness)
stones = stone_points(layout, thickness)
