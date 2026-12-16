# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""Carve: strokes first (outline, bands, claws, snowline), then the spray impacts, one operation per Timer tick (Run) or in time slices (Instant).

Starts again by itself when the substrate or the operations change.

Inputs:  substrate (item), stroke_ops (list), impact_ops (list),
         run, reset, instant, show_step (bool, item)
Outputs: clay (Volume: the clay as it is whenever the carving is paused or finished,
               and after every operation with show_step),
         carving (bool: operations are being applied right now), count,
         next_tool (toolpath or ball applied next), status
"""
from cdf.material_processes_1_relief import carve_status, iterative_relief

_INSTANT_SLICE = 0.4        # seconds of carving per solution in Instant mode

# Carving order: the lines, then the spray (impacts last, so no stroke wipes out a rim).
operations = list(stroke_ops or []) + list(impact_ops or [])
going = bool(run or instant) and not reset
# While paused, show the clay as it is (the uncarved slab before the first run).
# While carving, only with show_step: meshing every Timer tick is slow.
step, final, count, label = iterative_relief(
    substrate, operations, going, bool(reset), bool(show_step) or not going,
    key=str(ghenv.Component.InstanceGuid),
    time_budget=_INSTANT_SLICE if instant else 0.0,
)
finished = final is not None
clay = final if finished else step
carving = going and not finished

if instant and not finished:
    component = ghenv.Component

    def _next_slice(document):
        component.ExpireSolution(False)

    component.OnPingDocument().ScheduleSolution(1, _next_slice)

next_tool = next((op.display for op in operations[count:] if op.display is not None), None)
if finished:
    state = "Finished"
elif instant:
    state = "Carving (instant)"
elif run:
    state = "Carving"
else:
    state = "Paused - Instant, or Run with the Timer"
status = carve_status(count, operations, label, state)
