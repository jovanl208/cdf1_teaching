# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""Place the loop tool along every toolpath: TCP planes with roll, lead and depth.

Inputs:  toolpaths (list), kinds (list), layout (item), thickness,
         tool_half_width, tool_half_depth, taper, tilt, roll_gain, lead_angle, min_wall (float, item)
Outputs: strokes (Stroke list), profiles (the tool ellipse on every 4th TCP plane, for display), report
"""
from cdf.material_processes_1_relief import stroke_summary, tcp_frames, tool_profiles

strokes = [
    tcp_frames(curve, kind, layout, thickness, tool_half_width, tool_half_depth,
               taper, tilt, roll_gain, lead_angle, min_wall)
    for curve, kind in zip(toolpaths, kinds)
]
profiles = tool_profiles(strokes)
report = stroke_summary(strokes, thickness, min_wall)
