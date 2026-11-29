"""
Blows thin slabs of sand downwind (Werner dune model): sand is picked up from
exposed slopes and caught in the wind shadow behind crests, rocks and walls.
With run = False the field passes through unchanged.

Inputs:
    field      : object  output 'field' of step 4 (no type hint)
    run        : bool    (False)  apply the wind
    direction  : float   (20)     direction the wind blows towards (degrees from +X)
Outputs:
    field      : the weathered SandField
"""
from cdf.material_processes_0 import sand_wind

EVENTS = 5000  # slabs of sand moved (more = stronger weathering)

if run:
    field = sand_wind(
        field,
        direction=direction if direction is not None else 20.0,
        events=EVENTS,
    )
