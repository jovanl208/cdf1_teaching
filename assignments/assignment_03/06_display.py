"""
Turns the SandField into Rhino geometry and checks it as a material.

Inputs:
    field     : object  output 'field' of step 4 or 5 (no type hint)
    slope     : bool    (False)  colour by slope (red = at angle of repose)
                                 instead of by height
Outputs:
    sand      : coloured mesh of the sand surface
    solids    : formwork walls and rocks (Breps)
    contours  : contour lines of the sand surface
    report    : volume, mass, deepest sand, steepest slope vs. angle of repose
"""
import Rhino.Geometry as rg
from cdf.material_processes_0 import sand_field_mesh, sand_field_solids, sand_field_report

CONTOUR_INTERVAL = 0.01  # m

sand = sand_field_mesh(field, colour_by="slope" if slope else "height")
walls, rocks = sand_field_solids(field)
solids = walls + rocks

box = sand.GetBoundingBox(True)
contours = list(rg.Mesh.CreateContourCurves(
    sand, rg.Point3d(0, 0, box.Min.Z), rg.Point3d(0, 0, box.Max.Z), CONTOUR_INTERVAL, 0.001))

report = sand_field_report(field)
