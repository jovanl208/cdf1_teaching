"""
Presses each trail into the sand: a deep central furrow where the worm went,
berms of pushed-up sand either side, and shallow wake grooves outside them,
like the lines of a Zen-garden rake. Later trails cut through earlier ones.
Sand is only moved, never added, and the raked walls slump to the angle of
repose.

Inputs:
    field   : object  output 'field' of step 2 (no type hint)
    trails  : Curve   (List Access)  output 'trails' of step 3 (or your own curves)
    width   : float   (0.12)  width of the worm's furrow (m); the whole
                              cross-section scales with it
    tines   : int     (3)     wake grooves on each side
Outputs:
    field   : the raked SandField
"""
from cdf.material_processes_0 import sand_rake

# cross-section proportions, relative to the furrow width
FURROW_DEPTH = 0.3    # furrow depth   = 0.3 x width
TINE_SPACING = 0.67   # groove spacing = 2/3 x width
TINE_DEPTH = 0.1      # groove depth   = 0.1 x width

w = width or 0.12
field = sand_rake(
    field,
    list(trails) if trails else [],
    furrow_width=w,
    furrow_depth=FURROW_DEPTH * w,
    tines=int(tines) if tines is not None else 3,
    tine_spacing=TINE_SPACING * w,
    tine_depth=TINE_DEPTH * w,
)
