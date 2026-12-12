# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""Display only: the swept loop tool of each stroke (ellipse per TCP plane -> loft -> cap).

The carving does not need these solids (it writes the same sweep straight into the
grid), so disable this component when you do not look at them: it saves the lofts.

Inputs:  strokes (list), tool_half_width, tool_half_depth (float, item)
Outputs: solids (Breps, None where Rhino could not loft), report
"""
from cdf.material_processes_1_relief import stroke_tool

solids = [stroke_tool(s, tool_half_width, tool_half_depth) for s in strokes]
failed = [str(i + 1) for i, b in enumerate(solids) if b is None]
report = "{} swept strokes (display only)".format(len(solids) - len(failed))
if failed:
    report += "\nno loft for stroke(s) {} (the carving is not affected)".format(", ".join(failed))
