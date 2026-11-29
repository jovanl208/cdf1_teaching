"""
Builds the empty formwork tray with rocks standing in it (no sand yet).

Inputs:
    width   : float  (3.0)   inside length of the tray (m)
    depth   : float  (2.0)   inside width of the tray (m)
    cell    : float  (0.02)  grid resolution (m); smaller = finer and slower
    repose  : float  (34)    angle of repose of the sand (degrees)
    rocks   : Circle (List Access)  one circle per rock, drawn in Rhino:
              centre = position, radius = size (height = 1.6 x radius)
Outputs:
    field   : the SandField (pass on to step 2)
"""
from cdf.material_processes_0 import sand_field

WALL_HEIGHT = 0.12
ROCK_HEIGHT_RATIO = 1.6
DEFAULT_ROCKS = [((-0.6, 0.2), 0.18), ((0.5, -0.3), 0.12), ((0.9, 0.5), 0.09)]

if rocks:
    rocks = [((c.Center.X, c.Center.Y), c.Radius) for c in rocks]
else:
    rocks = DEFAULT_ROCKS

field = sand_field(
    width=width or 3.0,
    depth=depth or 2.0,
    cell_size=cell or 0.02,
    wall_height=WALL_HEIGHT,
    rocks=[centre for centre, _ in rocks],
    rock_radii=[r for _, r in rocks],
    rock_heights=[ROCK_HEIGHT_RATIO * r for _, r in rocks],
    repose_angle=repose or 34.0,
)
