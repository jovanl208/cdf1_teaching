"""Grasshopper Python 3 component: Zen garden poured from falling sand.

A Zen garden in which no sand is drawn as a Brep: a funnel pours every
grain from `drop_height`. Two patterns: "flow" (raked lines streaming around
three stone islands) and "rings" (the ripple layout of zen_sand_garden).
Each grain falls under gravity and settles at the angle of repose, using the
voxel rule of the 3D falling-sand exercise (sand_pouring_simulation.ghx).

Inputs:
    length      : float (3.0)   inside side length of the square tray
    repose      : float (34)    angle of repose of the dry sand (degrees, 25..42)
    drop_height : float (0.6)   height above the tray floor the funnel pours from
    cell        : float (0.01)  grid resolution; smaller = finer and slower
                                (0.0075 is the finest practical on a laptop)
    spread      : float (0.02)  sideways speed of grains leaving the funnel (m/s)
    seed        : int   (1)     same seed = same garden
    pattern     : str   ("flow") "flow" or "rings"
    Run         : bool  (False) toggle to animate (connect a Timer)
    Reset       : bool          button; restart the pour on its rising edge
    Instant     : bool  (False) pour as fast as possible, no Timer needed; runs
                                in slices of ~0.4 s so Grasshopper stays responsive

Outputs:
    tray    : floor and walls (Breps)
    stones  : stone spheres (Meshes)
    sand    : sand surface mesh, coloured by height
    grains  : grains in the air (points)
    funnel  : the funnel's pour paths at the drop height
    status  : material report (grains, volume, max slope vs repose)
"""

import time

import scriptcontext as sc

from cdf.material_processes_0 import (
    zen_sand_simulation,
    zen_sand_simulation_geometry,
    zen_sand_simulation_step,
)

_TICKS_PER_SOLVE = 3        # simulation steps per Timer tick
_RELEASE_PER_TICK = 2000    # grains leaving the funnel per step
_INSTANT_SLICE = 0.4        # seconds of simulation per solution in Instant mode
_MANY_GRAINS = 1000000      # warn above this many grains (slow on a laptop)

if length is None:
    length = 3.0
if repose is None:
    repose = 34.0
if drop_height is None:
    drop_height = 0.6
if cell is None:
    cell = 0.01
if spread is None:
    spread = 0.02
if seed is None:
    seed = 1
if not pattern:
    pattern = "flow"
if Run is None:
    Run = False
if Reset is None:
    Reset = False
if Instant is None:
    Instant = False

# The panel text may arrive with line breaks, quotes, hidden characters or as
# a one-item list: look for the pattern name anywhere in it.
_text = str(pattern).lower()
if "ring" in _text:
    pattern_name = "rings"
elif "flow" in _text:
    pattern_name = "flow"
else:
    raise ValueError("pattern must be 'flow' or 'rings', got {!r}".format(pattern))

params = (float(length), float(repose), float(drop_height), float(cell),
          float(spread), int(seed), pattern_name)

state_key = "zen-sand-simulation-{}".format(ghenv.Component.InstanceGuid)
stored = sc.sticky.get(state_key)
if stored is None or stored["params"] != params:
    stored = {"params": params, "state": zen_sand_simulation(*params),
              "was_reset": False}

if Reset and not stored["was_reset"]:
    stored["state"] = zen_sand_simulation(*params)
stored["was_reset"] = bool(Reset)

state = stored["state"]
if Instant:
    # pour in time slices, then let Grasshopper redraw and come back
    deadline = time.perf_counter() + _INSTANT_SLICE
    while not state["finished"] and time.perf_counter() < deadline:
        zen_sand_simulation_step(state, 10, _RELEASE_PER_TICK)
    if not state["finished"]:
        component = ghenv.Component

        def _next_slice(document):
            component.ExpireSolution(False)

        component.OnPingDocument().ScheduleSolution(1, _next_slice)
elif Run and not Reset:
    zen_sand_simulation_step(state, _TICKS_PER_SOLVE, _RELEASE_PER_TICK)

sc.sticky[state_key] = stored

tray, stones, sand, grains, funnel, status = zen_sand_simulation_geometry(state)
if not Run and not Instant and not state["finished"]:
    status = "Paused\n" + status
if len(state["emitter"]) > _MANY_GRAINS:
    status = ("Warning: {:,} grains - slow on a laptop, use cell >= 0.0075\n"
              .format(len(state["emitter"])) + status)
