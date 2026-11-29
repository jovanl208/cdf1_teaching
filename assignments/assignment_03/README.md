# The Worm Has Gone

A Zen garden of sand, raked by something you never see. A sandworm has passed through the tray and dived out of
sight. All that is left is its **trail**: a deep serpentine furrow, berms of pushed-up sand, and rings of wake
ripples that sweep around the rocks. The worm is the rake. The garden is its trace.

![Top view of the raked garden (offline hillshade render)](preview_top.png)

## Words used below

| Word | Meaning |
|---|---|
| **Tray** | The wooden formwork box the sand is poured into. Its walls hold the sand in. |
| **Cell** | One square of the grid the sand is stored on (2 cm by default). |
| **Base** | The rigid height of a cell: the floor (0), a wall, or a rock. It never moves. |
| **Sand height** | How much loose sand lies on top of the base in a cell. This is what moves. |
| **Angle of repose** | The steepest angle a slope of loose sand can hold before it slides. Dry sand: about 30–35°. |
| **Avalanche** | Sand sliding from a cell to a lower neighbour because the slope between them is too steep. |
| **Trail** | The centre line of the path a worm took. |
| **Furrow / berm** | The deep groove down the middle of a trail, and the ridge of sand pushed up either side of it. |
| **Wake grooves** | Shallow, parallel lines outside the berms, like the tines of a Zen-garden rake. |

## Sand as a material

The whole design is built on four properties of dry sand:

1. **It has no tensile strength.** A pile of sand only holds together through friction, so no slope can be steeper
   than the **angle of repose** (34° here). Every shape in the garden must respect this, or it collapses.
2. **It flows.** Poured sand is self-levelling up to that angle. A pile poured from a funnel becomes a cone by
   itself, and two cones merge into a saddle.
3. **It is conserved.** Raking does not add or remove sand. It only moves it. The sand dug out of a furrow has to
   end up in the berms beside it.
4. **It needs formwork.** Sand cannot stand up at an edge, so the tray walls and the rocks are what give the
   composition its boundaries.

Loose dry sand weighs about **1600 kg/m³**. The default 3 m × 2 m tray with a 5 cm bed holds about 0.29 m³,
or **≈ 465 kg** of sand. That is worth knowing before building it.

## Why a heightfield?

In class we saw two ways to model sand. Each was missing something for this design:

| Representation | Good at | Problem for a raked garden |
|---|---|---|
| Geometric (cones and ridges as Breps, `sand_cones_at_points`) | Exact cones from the angle of repose | Piles only intersect, they do not interact. No way to carve grooves or move sand. |
| Voxel automaton (falling-sand grid) | Real grain-by-grain behaviour | Blocky and slow at the resolution a rake groove needs (millimetres). |
| **Heightfield (this design)** | One height per grid cell, sand moves between cells | Cannot show overhangs, but dry sand never makes overhangs anyway. |

So the sand is stored as a 2.5D grid. Each cell has a rigid **base** and a loose **sand height**. One rule does
all the material behaviour: *if the slope between two neighbouring cells is steeper than the angle of repose,
sand slides downhill until it is not*. It is the same angle-of-repose rule that `sand_cones_at_points` uses, but
applied locally, so cones, ridges, grooves and dunes all come out of the same physics. A single cone checks
against the class formula `h = (3V·tan²α / π)^⅓` to within about 4%.

## The algorithm

The work is split into six Grasshopper components, wired one after the other:
**1 Tray → 2 Pour → 3 Worm → 4 Rake → 5 Wind (optional) → 6 View**.
The functions live in `src/cdf/material_processes_0.py`. The component scripts are in this folder.

```
PROCEDURE TheWormHasGone(width=3, depth=2, cell=0.02, repose=34, bed=0.05, steps=400, seed=1)

    tray   = CALL BuildTheTray(width, depth, cell, rocks, repose)     // component 1
    garden = CALL PourTheSand(tray, bed)                              // component 2
    trail  = CALL LetTheWormWander(garden, steps, seed)               // component 3
    garden = CALL RakeTheTrail(garden, trail)                         // component 4
    garden = CALL BlowTheWind(garden)            (optional)           // component 5
    CALL ShowAndCheck(garden)                                         // component 6

END PROCEDURE
```

### The rule underneath everything: avalanche (`sand_relax`)

```
PROCEDURE Avalanche(garden, cells_that_changed)

    put cells_that_changed in a queue
    WHILE the queue is not empty
        take a cell from the queue
        FOR EACH of its 8 neighbours that is not a wall or a rock
            too_steep = (cell height - neighbour height) - tan(repose) * distance
        END FOR
        IF no neighbour is too steep THEN continue with the next cell

        // give away half of the worst excess, shared by how steep each slope is
        move = smaller of (sand in this cell, half of the largest too_steep)
        take "move" of sand from this cell
        give each too-steep neighbour its share of "move"
        put this cell and its neighbours back in the queue     // they may now be unstable
    END WHILE

END PROCEDURE
```

Sand is only ever passed from one cell to another, so the total volume never changes. Half the excess is never
enough to overshoot, so the sand always settles.

### Step 1: Build the tray (`01_field.py` → `sand_field`)

```
make a grid of cells covering the tray plus its walls
FOR EACH cell
    IF it lies in the wall band THEN base = wall height, mark it SOLID
FOR EACH rock (centre, radius, height)
    FOR EACH cell under the rock
        base = rock height * sqrt(1 - (distance / radius)^2)     // half an ellipsoid
        mark it SOLID                                            // sand can not go here
```

### Step 2: Pour the sand (`02_pour.py` → `sand_bed`, `sand_pour`)

```
fill every open cell with a level bed of sand       // screeding the tray flat

OPTIONAL extra sand from a funnel:
FOR EACH funnel point:  pour its volume in 10 portions, Avalanche after each one   -> a cone
FOR EACH funnel curve:  move along it back and forth 3 times,
                        dropping a small portion at 20 stops, Avalanche after each  -> a dune ridge
```

### Step 3: Let the worm wander (`03_trails.py` → `sandworm_trails`)

The worm is never drawn. Only its path is kept.

```
start at a random open spot, facing a random direction
REPEAT steps times
    course  = course + a slow random drift                   // wanders
    IF a rock or wall is close THEN turn the course away from it, harder the closer it is
    heading = course + wiggle * sin(2π * distance travelled / wave length)   // serpentine
    take one step along heading
    IF that step would touch a rock or wall THEN stop    // the worm dives out of sight
remember the path as the trail
```

The same `seed` always gives the same trail. Where the path crosses itself, the later pass cuts through the
earlier one, just like a second stroke of the rake.

### Step 4: Rake the trails (`04_rake.py` → `sand_rake`)

Seen in section, every trail is the same shape:

```
     wake   ridge  wake   BERM               BERM   wake  ridge  wake
      \_/    /\     \_/   /  \              /  \    \_/    /\     \_/
                              \            /
                               \__furrow__/
```

```
FOR EACH trail, one after the other
    FOR EACH cell near the trail
        u      = signed distance from the trail's centre line
        level  = average surface height around the cell          // the sand before raking
        target = level + cross_section(u)
        w      = blend weight: 1 in the middle, fading to 0 at the band edge and at the trail's ends
        new surface = old surface + w * (target - old surface)  // later trails cut softly through earlier ones
    END FOR
    correct the band so its sand volume is exactly what it was  // a rake only moves sand
    Avalanche the band                                          // furrow walls slump to the angle of repose
END FOR
```

The berms are sized to hold exactly the sand dug out of the furrow, and every wake groove is balanced by the
ridge next to it.

### Step 5: Blow the wind (`05_wind.py` → `sand_wind`, optional)

This is the Werner dune model. A thin slab of sand is picked up from a random cell and hops downwind. It lands
sooner on sand than on bare floor, and always in the **wind shadow** behind a crest, a rock or a wall. Sand lying
in shadow is never picked up. Over thousands of slabs the sharp raked edges soften and drifts build up in the lee
of the rocks, so the garden looks weathered. The volume is unchanged.

### Step 6: Show and check (`06_display.py`)

Outputs a coloured sand mesh (shaded by height, or by slope where red = at the angle of repose), the walls and
rocks as Breps, contour lines, and a **material report**:

```
154 x 104 cells, cell 0.020
sand volume  : 0.29144 units3 = 0.2914 m3
sand mass    : 466.3 kg (bulk density 1600 kg/m3)
deepest sand : 0.0788
max slope    : 34.0 deg (angle of repose 34.0 deg) -> stable
volume change: +0.00e+00 units3
```

## Parameters

| Component | Input | Default | Effect |
|---|---|---|---|
| 1 Tray | `width`, `depth` | 3.0, 2.0 m | tray size |
| | `cell` | 0.02 m | resolution; halving it makes everything about 4× slower |
| | `repose` | 34° | material: a lower angle gives softer, flatter grooves |
| | `rocks` | 3 circles | rock position and size (height = 1.6 × radius); the worm steers around them |
| 2 Pour | `bed` | 0.05 m | depth of the level sand bed; furrows deeper than this expose the floor |
| | `pour` | none | optional points (cones) and curves (dunes), 0.01 m³ each |
| 3 Worm | `steps`, `seed` | 400, 1 | how long the single trail is, and which path it takes |
| 4 Rake | `width` | 0.12 m | the worm's body size; the whole cross-section scales with it |
| | `tines` | 3 | wake grooves on each side |
| 5 Wind | `run`, `direction` | off, 20° | weathering |
| 6 View | `slope` | off | colour by slope instead of height |

The rest are named constants at the top of each script. These are the wall height, the rock height ratio, the pour
volume, the wiggle (0.35 rad over a 0.9 m wave), the furrow and groove proportions (depth 0.3 × width, spacing
⅔ × width, groove depth 0.1 × width), the wind strength (5000 slabs) and the contour interval (1 cm).

## Fabrication

1. **Formwork:** build a 3 × 2 m tray with 12 cm walls. Set the rocks on the circles from component 1.
2. **Bed:** pour about 465 kg of dry sand and screed it level to 5 cm.
3. **Trail:** print the trail curve at 1:1 (or project it onto the sand). Pull the rake along it from start to
   end in one go. The rake is a profile board cut to the cross-section above: one deep rounded tooth
   12 cm wide in the middle and three small teeth 8 cm apart on each side.
4. **Check:** sand that is too steep slumps by itself, just like the Avalanche step. The report's max slope tells you in
   advance that nothing will collapse further.

## Setting up the Grasshopper file

`assignment-03.gh` is not in the course repository yet, so create it at `assignments/assignment-03.gh`.

1. Copy the **auto-reloader** component from `exercises/material-processes-0/sand_pouring_geometric.ghx` and
   connect the path of the `src` folder to it. This makes edits in VS Code re-run the canvas.
2. Add six **Python 3 Script** components. Paste in the six scripts from this folder and create the inputs and
   outputs listed in each script's docstring. Set **List Access** where the docstring says so. Use **no type hint** for
   `field`.
3. Wire them in order **1 → 2 → 3 → 4 → 5 → 6**. Feed the `trails` from 3 into 4, and preview `sand`, `solids`
   and `contours` from 6, and read `report`.
