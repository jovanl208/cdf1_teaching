# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""The loop tool along every toolpath: TCP planes standing on the swell, banked into the curl.

Inputs:  composition, swell (item), tool_half_width, tool_half_depth, taper,
         roll_gain, lead_angle, min_wall, voxel_size (float, item)
Outputs: strokes (Stroke list), profiles (the tool ellipse on every 4th TCP plane, for display),
         operations (one cut per stroke, written into the grid when its turn comes), report
"""
from cdf.material_processes_1_relief import stroke_operations, stroke_summary, tool_profiles
from cdf.material_processes_1_wave import carve_strokes

strokes = carve_strokes(composition, swell, tool_half_width, tool_half_depth, taper,
                        roll_gain, lead_angle, min_wall)
profiles = tool_profiles(strokes)
operations = stroke_operations(strokes)
report = stroke_summary(strokes, min_wall, voxel_size)
