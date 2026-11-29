"""
Screeds a level sand bed into the tray, then (optionally) pours extra sand
from a funnel: points become cones, curves become dune ridges.
Every portion avalanches to the angle of repose.

Inputs:
    field  : object  output 'field' of step 1 (no type hint)
    bed    : float   (0.05)  depth of the level sand bed (m)
    pour   : Point3d / Curve  (List Access, optional)  funnel stops and paths
Outputs:
    field  : the SandField with sand in it
"""
from cdf.material_processes_0 import sand_bed, sand_pour

POUR_VOLUME = 0.01  # m3 of sand per point or per curve

field = sand_bed(field, bed if bed is not None else 0.05)
if pour:
    points = [g for g in pour if hasattr(g, "X")]
    curves = [g for g in pour if hasattr(g, "GetLength")]
    field = sand_pour(field, points=points, curves=curves, volume=POUR_VOLUME)
