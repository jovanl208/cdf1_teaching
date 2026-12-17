"""
Material processes 1 -- a clay relief carved along a flow field (Assignment 4).

A Zen garden in clay. Ball IMPACTS press the "stones" into the slab, and the
clay they push away rises as a rim around each crater. Then a loop tool
CARVES strokes along the streamlines of water flowing around the stones, and
rings around every island. The layout is the flow field of the poured sand
garden (zen_flow_program in material_processes_0), so the same garden exists
as sand (assignment 3) and as clay (assignment 4).

The clay is a VOLUME (signed distances on a voxel grid, see
material_processes_1_volume):

* dozens of overlapping cuts never fail, as Brep booleans can;
* clay that is pushed aside, not removed, is a union (min) on the same grid;
* every tool is written straight into the grid as an implicit shape (FRep):
  the ball strikes (capsules), the rims (flattened tori) and the swept
  loop-tool strokes (a union of thin elliptic slabs, one per TCP plane).
  Nothing is meshed and ray cast, which is what keeps it fast on a laptop:
  the 38 operations of the default relief carve in well under a second.

Material and process rules built into the geometry:

1. A loop tool REMOVES clay: a stroke is a pure difference.
2. A ball DISPLACES clay: rim_fraction of the crater volume rises as a rim,
   the rest is compacted. The rim is added before the crater is cut, so a
   later strike can squeeze clay into an earlier crater.
3. The tool is rigid. A stroke changes depth only by how far the tool is
   pressed in: it enters and leaves gently (taper), and is pressed in less
   where the streamlines pinch together, so the wall between two grooves
   never gets thinner than min_wall.
4. The tool has an orientation: it leans sideways (tilt + roll_gain x the
   stroke's curvature, banking into bends) and is held at an angle of attack
   (lead_angle).

One function per Grasshopper component, in the order of the canvas
(assignments/assignment_04/clay_relief.ghx):

* relief_layout      -- stones and stroke polylines on the slab (Layout)
  toolpath_curves    -- the strokes as curves at the slab top, with their kind
  stone_points       -- the stones as points at the slab top
* impact_strikes     -- one Strike per stone: depth, travel, rim size
  strike_breps       -- the balls (or swept balls) for display
  rim_headroom       -- room the grid needs above the slab for the rims
* relief_grid        -- the slab Brep and the grid around it
  (brep_to_volume    -- slab -> substrate volume, from the volume module)
* impact_operations  -- rim (add) + crater (cut) per strike, as implicit volumes
* tcp_frames         -- TCP planes along a toolpath: roll, lead and depth (Stroke)
  tool_profiles      -- the tool drawn on every n-th TCP plane, for display
* stroke_tool        -- swept loop-tool solid of a Stroke, for display
* stroke_operations  -- strokes -> cut operations (written into the grid
                        implicitly by stroke_volume when their turn comes)
* iterative_relief   -- apply the operations, one or more per solution
* relief_mesh        -- clay -> Rhino mesh, coloured by depth

and impact_summary / stroke_summary / carve_status for the report panels.

Units are those of the Rhino model; the defaults assume centimetres.
"""

import math
import time

import numpy as np
import Rhino.Geometry as rg
import scriptcontext as sc

from .material_processes_0 import (
    _ZEN_FLOW_RING_SPACING,
    _flow_speed,
    zen_flow_program,
)
from .material_processes_1_volume import (
    BAND_VOXELS,
    Volume,
    _check_same_grid,
    _overlap,
    _voxel_faces,
    boolean_union_volume,
    brep_to_volume,
    make_grid,
)

_RELIEF_TOLERANCE = 0.001
_RELIEF_EDGE_MARGIN = 0.03      # strokes stop this far from the edge, x panel size
_RELIEF_RING_GAP = 1.0          # gap where the hand lifts off a ring, x line spacing
_RELIEF_MAX_ROLL = 60.0         # the hand cannot lean the tool further (degrees)
_RELIEF_RIM_FLATTEN = 0.5       # rim height / rim half width
_RELIEF_MIN_FLOOR = 1.0 / 3.0   # thinnest floor under a cut, x slab thickness
_RELIEF_FRAME_DISPLAY = 4       # show every n-th TCP plane

_CLAY_DARK = (112, 78, 52)
_CLAY_LIGHT = (222, 186, 140)



# ---------------------------------------------------------------------------
# 1. pure helpers (no Rhino): taper, depth, orientation, displaced volume
# ---------------------------------------------------------------------------


def smoothstep(x):
    """0 below 0, 1 above 1, and an S-curve with flat ends in between."""
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def taper_factor(s, length, taper):
    """
    How far the tool is pressed in at arc length s of a stroke (0..1).

    The hand enters and leaves the clay gently: the factor rises from 0 to 1
    over the first `taper` units and falls back to 0 over the last ones.
    """
    if taper <= 0.0:
        return 1.0
    return smoothstep(min(s, length - s) / taper)


def immersion_for_chord(half_width, half_depth, max_half_chord):
    """
    Deepest cut of an elliptic loop tool whose groove is at most
    2 * max_half_chord wide at the clay surface.

    The loop (half width w, half depth d) cuts depth i when its centre sits
    d - i above the bottom of the cut. The groove is then
    2 * w * sqrt(1 - ((d - i) / d)^2) wide at the surface.
    """
    if max_half_chord <= 0.0:
        return 0.0
    if max_half_chord >= half_width:
        return half_depth
    ratio = max_half_chord / half_width
    return half_depth * (1.0 - math.sqrt(1.0 - ratio * ratio))


def groove_half_width(half_width, half_depth, immersion):
    """Half width at the surface of the groove an upright loop cuts at `immersion`."""
    if immersion <= 0.0:
        return 0.0
    u = (half_depth - min(immersion, half_depth)) / half_depth
    return half_width * math.sqrt(max(0.0, 1.0 - u * u))


def signed_curvature(tangent, curvature):
    """
    Curvature of a stroke in plan, positive when it turns left.

    tangent   : (x, y, z) unit tangent
    curvature : (x, y, z) curvature vector (kappa * normal), as Rhino gives it
    """
    kappa = math.sqrt(sum(c * c for c in curvature))
    turn = tangent[0] * curvature[1] - tangent[1] * curvature[0]
    return kappa if turn >= 0.0 else -kappa


def roll_angle(tilt, roll_gain, kappa, max_roll=_RELIEF_MAX_ROLL):
    """
    Sideways lean of the tool (degrees, positive = top leans left).

    tilt      : constant lean of the hand
    roll_gain : extra lean per unit of curvature (degrees x length), so the
                tool banks into a bend like a cyclist
    """
    roll = tilt + roll_gain * kappa
    return max(-max_roll, min(max_roll, roll))


def frame_axes(tangent_x, tangent_y, roll_deg, lead_deg):
    """
    Axes of the tool profile plane at a point of a horizontal stroke.

    Upright tool: x = across the stroke (to the left), y = up, normal = along
    the stroke. Then two rotations:

    roll : about the stroke direction, positive leans the top to the left
    lead : about the across axis, positive leans the top backwards
           (angle of attack: the tool is pulled, handle trailing)

    Returns (xaxis, yaxis, normal) as (x, y, z) tuples, all unit length.
    """
    length = math.hypot(tangent_x, tangent_y)
    if length < 1e-12:
        raise ValueError("The stroke has no direction here.")
    t = (tangent_x / length, tangent_y / length, 0.0)
    a = (-t[1], t[0], 0.0)                     # up x tangent: left of the stroke
    z = (0.0, 0.0, 1.0)

    r = math.radians(roll_deg)
    up = tuple(z[i] * math.cos(r) + a[i] * math.sin(r) for i in range(3))
    across = tuple(a[i] * math.cos(r) - z[i] * math.sin(r) for i in range(3))

    lead = math.radians(lead_deg)
    yaxis = tuple(up[i] * math.cos(lead) - t[i] * math.sin(lead) for i in range(3))
    normal = tuple(t[i] * math.cos(lead) + up[i] * math.sin(lead) for i in range(3))
    return across, yaxis, normal


def profile_reach(half_width, half_depth, xaxis, yaxis):
    """How far an ellipse with these axes reaches below its centre."""
    return math.hypot(half_width * xaxis[2], half_depth * yaxis[2])


def crater_radius(radius, depth):
    """Radius at the surface of the crater a ball of `radius` leaves at `depth`."""
    depth = min(depth, radius)
    return math.sqrt(max(0.0, depth * (2.0 * radius - depth)))


def cap_volume(radius, depth):
    """Volume of the spherical cap of height `depth`: pi h^2 (3r - h) / 3."""
    depth = min(depth, radius)
    return math.pi * depth * depth * (3.0 * radius - depth) / 3.0


def segment_area(radius, depth):
    """Area of the circular segment of height `depth` (the groove an inclined ball ploughs)."""
    depth = min(depth, radius)
    c = radius - depth
    return radius * radius * math.acos(c / radius) - c * math.sqrt(max(0.0, radius * radius - c * c))


def impact_displaced_volume(radius, depth, impact_angle):
    """
    Clay a ball pushes away: the cap where it stops, plus the groove it
    ploughs on the way there when it arrives at `impact_angle` from vertical.
    """
    travel = depth * math.tan(math.radians(impact_angle))
    return cap_volume(radius, depth) + segment_area(radius, depth) * travel


def rim_section(volume, inner_radius, flatten=_RELIEF_RIM_FLATTEN):
    """
    Size of a rim of the given volume around a crater of `inner_radius`.

    The rim is the upper half of a torus whose tube is flattened to an
    ellipse (half width rho, height flatten * rho) and touches the crater:
    major radius R = inner_radius + rho. Its volume is pi^2 flatten rho^2 R.

    Returns (R, rho).
    """
    if volume <= 0.0:
        return inner_radius, 0.0

    def rim(rho):
        return math.pi ** 2 * flatten * rho * rho * (inner_radius + rho)

    low, high = 0.0, max(inner_radius, 1e-6)
    while rim(high) < volume:
        high *= 2.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        if rim(mid) < volume:
            low = mid
        else:
            high = mid
    rho = 0.5 * (low + high)
    return inner_radius + rho, rho


# ---------------------------------------------------------------------------
# 2. layout: where the stones and the strokes are
# ---------------------------------------------------------------------------


def _polyline_length(points):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points[:-1], points[1:]))


def _trim_to_square(points, limit):
    """Split a polyline into the runs that stay inside |x|, |y| <= limit."""
    runs, current = [], []
    for x, y in points:
        if abs(x) <= limit and abs(y) <= limit:
            current.append((x, y))
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


def _open_ring(points, flow_angle, gap):
    """
    A closed ring as an open stroke that starts and ends at a gap on the
    island's downstream side, where the hand lifts off. Runs anticlockwise.
    """
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    radius = sum(math.hypot(x - cx, y - cy) for x, y in points) / len(points)
    half_gap = min(math.pi / 2.0, 0.5 * gap / max(radius, 1e-9))
    two_pi = 2.0 * math.pi
    keyed = []
    for x, y in points:
        rel = (math.atan2(y - cy, x - cx) - flow_angle) % two_pi
        if half_gap <= rel <= two_pi - half_gap:
            keyed.append((rel, (x, y)))
    keyed.sort()
    return [p for _, p in keyed], (cx, cy)



class Layout(object):
    """
    Stones and strokes of the relief, and the flow field they come from.

    impacts : list of (x, y, ball radius) -- the stones, in strike order
    strokes : list of (kind, [(x, y), ...]) -- kind "ring" or "line", in
              carving order: rings (island by island, inside out), then the
              flow lines across the slab
    islands, angle, scale, line_spacing, ring_spacing -- the flow field, so
              the distance to the neighbouring stroke can be found anywhere
    """

    def __init__(self, impacts, strokes, islands, angle, scale, line_spacing, ring_spacing):
        self.impacts = impacts
        self.strokes = strokes
        self.islands = islands
        self.angle = angle
        self.scale = scale
        self.line_spacing = line_spacing
        self.ring_spacing = ring_spacing

    def __repr__(self):
        rings = sum(1 for kind, _ in self.strokes if kind == "ring")
        return "Layout | {} stones | {} rings | {} flow lines | flow {:.0f} deg".format(
            len(self.impacts), rings, len(self.strokes) - rings, math.degrees(self.angle))


def relief_layout(panel_size=30.0, line_spacing=1.5, flow_angle=12.0):
    """
    Stones and strokes of the Zen flow relief, on a square slab centred at
    the origin.

    panel_size   : float -- side of the square slab
    line_spacing : float -- distance between the flow lines far from the stones
    flow_angle   : float -- direction the water flows (degrees from +X)

    Returns a Layout.
    """
    panel_size = float(panel_size)
    line_spacing = float(line_spacing)
    if panel_size <= 0.0 or line_spacing <= 0.0:
        raise ValueError("panel_size and line_spacing must be positive.")

    # The sand garden layout at length 1, scaled to the slab.
    try:
        program = zen_flow_program(length=1.0, angle=flow_angle,
                                   spacing=line_spacing / panel_size)
    except ValueError as error:
        raise ValueError(
            "{} The rings around the stones take more room with wider spacing: "
            "keep line_spacing below about 0.05 x panel_size ({:.2f}).".format(
                error, 0.052 * panel_size))
    s = panel_size
    angle = program["angle"]
    limit = 0.5 * s - _RELIEF_EDGE_MARGIN * s

    impacts = [(sx * s, sy * s, radius * s) for (sx, sy, _), radius in program["stones"]]

    strokes = []
    for path in program["paths"]:
        points = [(x * s, y * s) for x, y in path["points"]]
        if path["closed"]:
            ring, _ = _open_ring(points, angle, _RELIEF_RING_GAP * line_spacing)
            runs = [ring]
            kind = "ring"
        else:
            runs = _trim_to_square(points, limit)
            kind = "line"
        for run in runs:
            if len(run) >= 3 and _polyline_length(run) >= 2.0 * line_spacing:
                strokes.append((kind, run))

    return Layout(impacts, strokes, program["islands"], angle, s, line_spacing,
                  _ZEN_FLOW_RING_SPACING * line_spacing)


def local_spacing(layout, kind, x, y):
    """
    Distance to the neighbouring stroke at (x, y). Rings are evenly spaced.
    Flow lines carry the same flow, so they are spacing / speed apart.
    A layout that measures its own neighbours (IsarLayout) answers itself.
    """
    if hasattr(layout, "spacing"):
        return layout.spacing(kind, x, y)
    if kind == "ring":
        return layout.ring_spacing
    s = layout.scale
    speed = _flow_speed(x / s, y / s, layout.islands, layout.angle)
    return layout.line_spacing / max(speed, 1e-6)


def toolpath_curves(layout, top):
    """
    The strokes of a Layout as curves on the slab top.

    Returns (curves, kinds): Rhino.Geometry.Curve list and "ring" / "line".
    """
    curves, kinds = [], []
    for kind, run in layout.strokes:
        points = [rg.Point3d(x, y, top) for x, y in run]
        curve = rg.Curve.CreateInterpolatedCurve(points, 3)
        if curve is not None:
            curves.append(curve)
            kinds.append(kind)
    return curves, kinds


def stone_points(layout, top):
    """The stones of a Layout as points on the slab top."""
    return [rg.Point3d(x, y, top) for x, y, _ in layout.impacts]


# ---------------------------------------------------------------------------
# 3. impacts: balls pressed into the clay, and the rims they raise
# ---------------------------------------------------------------------------


class Strike(object):
    """
    One ball impact, all in numbers.

    radius, depth  : ball radius and how deep it sinks
    start, end     : ball centre at first contact and at rest (x, y, z)
    displaced, rim : clay pushed away, and the part of it raised as the rim
    rim_centre, rim_major, rim_minor : the rim torus (centre (x, y), radii)
    top            : z of the slab top
    """

    def __init__(self, **values):
        self.__dict__.update(values)

    def __repr__(self):
        return "Strike r {:.2f} | depth {:.2f} | rim {:.2f} of {:.2f} units3".format(
            self.radius, self.depth, self.rim, self.displaced)


def impact_strikes(layout, top, impact_depth=0.6, impact_angle=0.0, rim_fraction=0.6):
    """
    One Strike per stone of the layout.

    layout       : Layout
    top          : float -- z of the slab top
    impact_depth : float -- how deep a ball sinks, as a fraction of its radius
    impact_angle : float -- angle of the strike from vertical (degrees); an
                   inclined ball arrives with the flow and ploughs a groove
    rim_fraction : float -- part of the displaced clay raised as a rim (0..1);
                   the rest is compacted

    Returns a list of Strike.
    """
    if not 0.0 <= impact_depth <= 1.0:
        raise ValueError("impact_depth is a fraction of the ball radius (0..1).")
    if not 0.0 <= impact_angle < 80.0:
        raise ValueError("impact_angle must be between 0 and 80 degrees.")
    if not 0.0 <= rim_fraction <= 1.0:
        raise ValueError("rim_fraction must be between 0 and 1.")

    strike = math.radians(impact_angle)
    dx, dy = math.cos(layout.angle), math.sin(layout.angle)
    strikes = []
    for x, y, radius in layout.impacts:
        depth = impact_depth * radius
        travel = depth * math.tan(strike)
        displaced = impact_displaced_volume(radius, depth, impact_angle)
        rim = rim_fraction * displaced
        rim_major, rim_minor = rim_section(rim, crater_radius(radius, depth))
        strikes.append(Strike(
            radius=radius, depth=depth, top=top,
            start=(x - dx * travel, y - dy * travel, top + radius),
            end=(x, y, top + radius - depth),
            displaced=displaced, rim=rim,
            # The rim surrounds the whole groove: centre it halfway along the travel.
            rim_centre=(x - 0.5 * dx * travel, y - 0.5 * dy * travel),
            rim_major=rim_major + 0.5 * travel, rim_minor=rim_minor,
        ))
    return strikes


def strike_breps(strikes):
    """The balls for display: a sphere at rest, or the swept ball if inclined."""
    breps = []
    for s in strikes:
        a, b = rg.Point3d(*s.start), rg.Point3d(*s.end)
        if math.hypot(a.X - b.X, a.Y - b.Y) > _RELIEF_TOLERANCE:
            breps.append(_capsule_brep(a, b, s.radius))
        else:
            breps.append(rg.Sphere(b, s.radius).ToBrep())
    return breps


def rim_headroom(strikes):
    """Height of the tallest rim above the slab top."""
    return max([_RELIEF_RIM_FLATTEN * s.rim_minor for s in strikes] + [0.0])


def relief_grid(panel_size=30.0, thickness=3.0, voxel_size=0.2, headroom=0.0):
    """
    The clay slab and the grid every volume of the relief shares.

    panel_size : float -- side of the square slab, centred at the origin
    thickness  : float -- slab thickness; its top is at z = thickness
    voxel_size : float -- edge of one voxel
    headroom   : float -- room above the slab for raised clay (rim_headroom)

    Returns (grid, slab): a Grid and a closed Rhino.Geometry.Brep.
    """
    if thickness <= 0.0 or voxel_size <= 0.0:
        raise ValueError("thickness and voxel_size must be positive.")
    half = 0.5 * panel_size
    top = float(thickness)
    bounds = rg.BoundingBox(-half, -half, 0.0, half, half, top + headroom + voxel_size)
    grid = make_grid(bounds, voxel_size)
    slab = rg.Box(rg.Plane.WorldXY, rg.Interval(-half, half), rg.Interval(-half, half),
                  rg.Interval(0.0, top)).ToBrep()
    return grid, slab


class Operation(object):
    """
    One step of the carving.

    kind     : "cut" (difference) or "add" (union)
    label    : name shown in the status, e.g. "impact 3"
    volume   : Volume, if the tool is already on the grid
    stroke   : Stroke, written into the grid when its turn comes (stroke_volume)
    geometry : closed Mesh / Brep, voxelized when its turn comes (brep_to_volume)
    display  : geometry to preview the tool (ball, toolpath), or None
    """

    def __init__(self, kind, label, volume=None, stroke=None, geometry=None, display=None):
        self.kind = kind
        self.label = label
        self.volume = volume
        self.stroke = stroke
        self.geometry = geometry
        self.display = display

    def __repr__(self):
        return "Operation {} {}".format(self.kind, self.label)


def impact_operations(strikes, grid):
    """
    Two operations per strike, as implicit volumes on the grid: ADD the rim,
    then CUT the crater (a sphere, or a capsule for an inclined strike).
    """
    operations = []
    for k, (s, ball) in enumerate(zip(strikes, strike_breps(strikes))):
        if s.rim_minor > 0.0:
            operations.append(Operation(
                "add", "rim {}".format(k + 1),
                volume=rim_volume(grid, s.rim_centre, s.top, s.rim_major, s.rim_minor)))
        operations.append(Operation(
            "cut", "impact {}".format(k + 1),
            volume=capsule_volume(grid, s.start, s.end, s.radius), display=ball))
    return operations


# ---------------------------------------------------------------------------
# 4. strokes: TCP planes along a toolpath, the swept tool, cut operations
# ---------------------------------------------------------------------------


class Stroke(object):
    """
    A toolpath with the tool placed along it.

    kind   : "ring" or "line"
    curve  : Rhino.Geometry.Curve -- the toolpath at the slab top
    frames : list of dicts, one per TCP plane:
        origin, xaxis, yaxis, normal : the profile plane as (x, y, z) tuples;
                    origin is the centre of the ellipse, x across, y "up"
                    along the tool, normal along the stroke
        plane     : the same plane as a Rhino.Geometry.Plane (for display)
        immersion : depth the tool cuts there
        roll      : lean of the tool there (degrees)
        wall      : estimated wall left to the neighbouring stroke
    half_width, half_depth : the elliptic loop profile
    """

    def __init__(self, kind, curve, frames, half_width, half_depth):
        self.kind = kind
        self.curve = curve
        self.frames = frames
        self.half_width = half_width
        self.half_depth = half_depth

    def __repr__(self):
        deepest = max(f["immersion"] for f in self.frames) if self.frames else 0.0
        return "Stroke {} | {} TCP planes | deepest {:.2f}".format(
            self.kind, len(self.frames), deepest)


def tcp_frames(
    curve,
    kind,
    layout,
    top,
    half_width=0.5,
    half_depth=0.4,
    taper=1.5,
    tilt=0.0,
    roll_gain=60.0,
    lead_angle=20.0,
    min_wall=0.3,
    step=None,
):
    """
    Place the loop tool along a toolpath: one TCP plane every `step`.

    curve      : Rhino.Geometry.Curve -- horizontal toolpath at the slab top
    kind       : "ring" or "line" (how far the neighbouring stroke is)
    layout     : Layout -- the flow field
    top        : float -- z of the slab top
    half_width, half_depth : the elliptic loop profile
    taper      : length over which the tool enters and leaves the clay
    tilt       : constant sideways lean (degrees, + = top to the left)
    roll_gain  : extra lean per unit curvature (degrees x length)
    lead_angle : angle of attack (degrees, + = top leaning back)
    min_wall   : thinnest wall to leave to the neighbouring stroke
    step       : distance between planes (default half the tool width)

    Returns a Stroke.
    """
    if half_width <= 0.0 or half_depth <= 0.0:
        raise ValueError("The tool half width and half depth must be positive.")
    w, d = float(half_width), float(half_depth)
    step = step or 0.5 * w
    length = curve.GetLength()
    count = max(2, int(math.ceil(length / step)))
    frames = []
    # DivideByCount splits the curve into equal lengths: plane i is at i / count.
    for i, t in enumerate(curve.DivideByCount(count, True)):
        point = curve.PointAt(t)
        tangent = curve.TangentAt(t)
        bend = curve.CurvatureAt(t)
        kappa = signed_curvature((tangent.X, tangent.Y, tangent.Z), (bend.X, bend.Y, bend.Z))
        roll = roll_angle(tilt, roll_gain, kappa)
        xaxis, yaxis, normal = frame_axes(tangent.X, tangent.Y, roll, lead_angle)

        # Pressed in as far as the wall to the next stroke allows, then tapered.
        spacing = local_spacing(layout, kind, point.X, point.Y)
        deepest = immersion_for_chord(w, d, 0.5 * (spacing - min_wall))
        immersion = deepest * taper_factor(length * i / count, length, taper)

        # Lift the centre so the lowest point of the leaning ellipse cuts `immersion`.
        reach = profile_reach(w, d, xaxis, yaxis)
        origin = (point.X, point.Y, top + reach - immersion)
        plane = rg.Plane(rg.Point3d(*origin), rg.Vector3d(*xaxis), rg.Vector3d(*yaxis))
        wall = spacing - 2.0 * groove_half_width(w, d, immersion)
        frames.append({"origin": origin, "xaxis": xaxis, "yaxis": yaxis, "normal": normal,
                       "plane": plane, "immersion": immersion, "roll": roll, "wall": wall})
    return Stroke(kind, curve, frames, w, d)


def tool_profiles(strokes, every=_RELIEF_FRAME_DISPLAY):
    """
    The loop tool drawn on every n-th TCP plane: small ellipses that show how
    the tool leans (roll) and is held (lead) along each stroke. Grasshopper
    draws planes as large grids, which hide a centimetre-scale relief.
    """
    curves = []
    for stroke in strokes:
        for f in stroke.frames[::every]:
            curves.append(rg.Ellipse(f["plane"], stroke.half_width, stroke.half_depth).ToNurbsCurve())
    return curves


def stroke_tool(stroke, half_width, half_depth, tolerance=_RELIEF_TOLERANCE):
    """
    The solid a loop tool sweeps through: one ellipse per TCP plane, lofted
    and capped (the exercise's Ellipse -> Orient -> Loft -> Cap, in Python).

    For display only: the carving writes the same sweep straight into the
    grid (stroke_volume), which is much faster than meshing and voxelizing it.

    Returns a closed Rhino.Geometry.Brep, or None if Rhino cannot loft it.
    """
    sections = [rg.Ellipse(f["plane"], half_width, half_depth).ToNurbsCurve()
                for f in stroke.frames]
    lofts = rg.Brep.CreateFromLoft(sections, rg.Point3d.Unset, rg.Point3d.Unset,
                                   rg.LoftType.Normal, False)
    if not lofts:
        return None
    solid = lofts[0].CapPlanarHoles(tolerance)
    if solid is None or not solid.IsSolid:
        return None
    return solid


def stroke_operations(strokes):
    """
    One CUT per stroke. Nothing is computed here: each stroke is written into
    the grid (stroke_volume) only when its turn comes in the carving, so this
    is instant and the carving can start at once.
    """
    operations = []
    for k, stroke in enumerate(strokes):
        if stroke is None or not stroke.frames:
            continue
        operations.append(Operation(
            "cut", "{} {}".format(stroke.kind, k + 1), stroke=stroke, display=stroke.curve))
    return operations


# ---------------------------------------------------------------------------
# 5. implicit shapes (FReps): swept stroke, ball, rim
# ---------------------------------------------------------------------------


def stroke_volume(grid, stroke, overlap=1.2):
    """
    The swept loop tool of a Stroke, written straight into the grid (an FRep).

    The sweep is the union of thin elliptic slabs, one per TCP plane: the
    ellipse (half width w along x, half depth d along y) extruded `overlap`
    half-spacings both ways along the plane normal, so neighbouring slabs
    overlap, also on the outside of a bend. Each slab only touches the few
    voxels around its plane, so a whole stroke takes milliseconds, where
    meshing the loft and ray casting it takes about a second.

    Distance to the ellipse uses the first-order estimate (f - 1) / |grad f|
    with f = sqrt((u / w)^2 + (v / d)^2): exact on the surface, close nearby.

    Returns a Volume (block around the stroke).
    """
    frames = stroke.frames
    w, d = float(stroke.half_width), float(stroke.half_depth)
    origins = np.array([f["origin"] for f in frames], dtype=float)
    xaxes = np.array([f["xaxis"] for f in frames], dtype=float)
    yaxes = np.array([f["yaxis"] for f in frames], dtype=float)
    normals = np.array([f["normal"] for f in frames], dtype=float)

    # Half thickness of each slab: `overlap` x half the distance to its neighbours.
    gaps = np.linalg.norm(np.diff(origins, axis=0), axis=1)
    gaps = np.concatenate([gaps[:1], gaps, gaps[-1:]]) if len(gaps) else np.ones(2) * w
    half = 0.5 * overlap * np.maximum(gaps[:-1], gaps[1:])

    reach = max(w, d) + half.max()
    block = grid.index_range(origins.min(axis=0) - reach, origins.max(axis=0) + reach,
                             BAND_VOXELS + 1)
    if block is None:
        return Volume(grid, np.zeros((0, 0, 0), dtype=np.float32), (0, 0, 0))
    start, stop = block
    values = np.full(tuple(stop - start), grid.band, dtype=np.float32)
    small = min(w, d)

    last = len(origins) - 1
    for i, (o, xa, ya, na, h) in enumerate(zip(origins, xaxes, yaxes, normals, half)):
        r = max(w, d) + h
        sub = grid.index_range(o - r, o + r, BAND_VOXELS + 1)
        if sub is None:
            continue
        lo = np.maximum(sub[0], start)
        hi = np.minimum(sub[1], stop)
        if np.any(lo >= hi):
            continue
        x = grid.centres(0, lo[0], hi[0])[:, None, None] - o[0]
        y = grid.centres(1, lo[1], hi[1])[None, :, None] - o[1]
        z = grid.centres(2, lo[2], hi[2])[None, None, :] - o[2]
        u = x * xa[0] + y * xa[1] + z * xa[2]
        v = x * ya[0] + y * ya[1] + z * ya[2]
        t = x * na[0] + y * na[1] + z * na[2]

        f = np.sqrt((u / w) ** 2 + (v / d) ** 2)
        g = np.sqrt((u / (w * w)) ** 2 + (v / (d * d)) ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            ellipse = np.where(g > 1e-12, (f - 1.0) * f / g, -small)
        # The first and last slab stop at their plane: the stroke ends there.
        if i == 0:
            along = np.maximum(-t, t - h)
        elif i == last:
            along = np.maximum(t, -t - h)
        else:
            along = np.abs(t) - h
        slab = np.maximum(ellipse, along)

        view = values[tuple(slice(a - s0, b - s0) for a, b, s0 in zip(lo, hi, start))]
        np.minimum(view, slab, out=view)

    np.clip(values, -grid.band, grid.band, out=values)
    return Volume(grid, values, start)


def _implicit_volume(grid, low, high, distance):
    """
    A volume written straight from a distance function (an FRep).

    low, high : (x, y, z) corners of the box the shape fits in
    distance  : function (X, Y, Z numpy arrays) -> signed distance array
    """
    block = grid.index_range(low, high, BAND_VOXELS + 1)
    if block is None:
        return Volume(grid, np.zeros((0, 0, 0), dtype=np.float32), (0, 0, 0))
    start, stop = block
    x = grid.centres(0, start[0], stop[0])
    y = grid.centres(1, start[1], stop[1])
    z = grid.centres(2, start[2], stop[2])
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    values = np.clip(distance(X, Y, Z), -grid.band, grid.band).astype(np.float32)
    return Volume(grid, values, start)


def capsule_volume(grid, a, b, radius):
    """
    A ball swept from a to b, as an implicit volume: distance to the
    segment ab minus the radius. a == b gives a sphere.
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    ab = b - a
    ab2 = float(ab.dot(ab))
    low = np.minimum(a, b) - radius
    high = np.maximum(a, b) + radius

    def distance(X, Y, Z):
        px, py, pz = X - a[0], Y - a[1], Z - a[2]
        if ab2 < 1e-12:
            h = 0.0
        else:
            h = np.clip((px * ab[0] + py * ab[1] + pz * ab[2]) / ab2, 0.0, 1.0)
        dx, dy, dz = px - ab[0] * h, py - ab[1] * h, pz - ab[2] * h
        return np.sqrt(dx * dx + dy * dy + dz * dz) - radius

    return _implicit_volume(grid, low, high, distance)


def rim_volume(grid, centre, z, major, minor, flatten=_RELIEF_RIM_FLATTEN):
    """
    The displaced clay around a crater: a torus whose tube is flattened to
    height flatten * minor, lying on the surface z. Implicit volume.

    The distance is measured in a space stretched by 1 / flatten in z and
    scaled back, so it is never too large: the surface is exact, the
    distances near it slightly short.
    """
    cx, cy = centre
    reach = major + minor
    low = (cx - reach, cy - reach, z - flatten * minor)
    high = (cx + reach, cy + reach, z + flatten * minor)

    def distance(X, Y, Z):
        q = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) - major
        h = (Z - z) / flatten
        return (np.sqrt(q * q + h * h) - minor) * flatten

    return _implicit_volume(grid, low, high, distance)


def _capsule_brep(a, b, radius, tolerance=_RELIEF_TOLERANCE):
    """Display Brep of a swept ball (sphere if it did not travel)."""
    if a.DistanceTo(b) < tolerance:
        return rg.Sphere(b, radius).ToBrep()
    pipes = rg.Brep.CreatePipe(rg.LineCurve(a, b), radius, False, rg.PipeCapMode.Round,
                               True, tolerance, math.radians(1.0))
    if pipes:
        return pipes[0]
    return rg.Sphere(b, radius).ToBrep()



# ---------------------------------------------------------------------------
# 6. carving, one operation per Grasshopper solution
# ---------------------------------------------------------------------------


def _apply(clay, operation):
    """Apply one cut or add to the clay. Returns the (possibly new) clay."""
    tool = operation.volume
    if tool is None and operation.stroke is not None:
        tool = stroke_volume(clay.grid, operation.stroke)
    elif tool is None:
        tool = brep_to_volume(operation.geometry, clay.grid)
    _check_same_grid(clay, tool)
    if operation.kind == "add":
        return boolean_union_volume(clay, tool)
    in_clay, in_tool = _overlap(clay, tool)
    if in_clay is not None:
        view = clay.values[in_clay]          # a view: writing to it changes the clay
        np.maximum(view, -tool.values[in_tool], out=view)
    return clay


def iterative_relief(
    substrate,
    operations,
    run=False,
    reset=False,
    output_step=False,
    key=None,
    time_budget=0.0,
):
    """
    Apply the operations to the substrate, step by step.

    Works like iterative_carving_volume (Timer, run / reset, clay kept in
    scriptcontext.sticky), but an operation can also ADD clay (a rim), and
    the carving starts again by itself when the substrate or the operations
    are new objects (an upstream slider changed).

    substrate   : Volume -- the slab before carving
    operations  : list of Operation, in order (impacts, then strokes)
    run         : bool -- True: apply the next operation(s)
    reset       : bool -- True: start again from the substrate
    output_step : bool -- True: return the clay after the current operation.
                  The copy is made once per operation: while nothing changes
                  (paused, a Timer still ticking) the same object comes back,
                  so a mesh built from it can be reused.
    key         : str -- name of the stored clay, e.g. the component's guid
    time_budget : float -- keep applying operations for up to this many
                  seconds in one call (0: exactly one)

    Returns (step, final, count, last_label).
    """
    operations = [op for op in (operations or []) if op is not None]
    key = "cdf_relief_volume_" + str(key or "default")
    state = sc.sticky.get(key)
    changed = state is None or state["substrate"] is not substrate or (
        len(state["operations"]) != len(operations)
        or any(a is not b for a, b in zip(state["operations"], operations)))
    if reset or changed:
        clay = Volume(substrate.grid, substrate.values.copy(), substrate.start)
        state = {"clay": clay, "index": 0, "label": "",
                 "substrate": substrate, "operations": operations}
        sc.sticky[key] = state

    if run:
        deadline = time.perf_counter() + max(0.0, time_budget)
        while state["index"] < len(operations):
            operation = operations[state["index"]]
            state["clay"] = _apply(state["clay"], operation)
            state["label"] = operation.label
            state["index"] += 1
            if time.perf_counter() >= deadline:
                break

    count = state["index"]
    finished = len(operations) > 0 and count >= len(operations)
    clay = state["clay"]
    step = None
    if output_step:
        snapshot = state.get("snapshot")
        if snapshot is None or snapshot[0] != count:
            snapshot = (count, Volume(clay.grid, clay.values.copy(), clay.start))
            state["snapshot"] = snapshot
        step = snapshot[1]
    final = clay if finished else None
    return step, final, count, state["label"]


# ---------------------------------------------------------------------------
# 7. display and reports
# ---------------------------------------------------------------------------


_SHADES = 64                    # colour levels of the clay mesh


def clay_shade(z, top, span):
    """0 (dark) at `span` below the top, 0.8 at the top, 1 on the highest rims."""
    return np.clip((np.asarray(z, dtype=float) - (top - span)) / (1.25 * span), 0.0, 1.0)


def _crop_to_relief(volume):
    """
    The part of the clay that carries the relief.

    Below the deepest cut every layer of the slab is solid, and marching cubes
    would spend about half of its triangles on the flat bottom and the sides.
    Keep the layers from one solid layer under the deepest cut upwards.

    Returns (values, k0, footprint): the cropped values, the first kept layer,
    and the (i, j) columns that hold clay.
    """
    inside = volume.values < 0
    footprint = inside.any(axis=2)
    if not footprint.any():
        return volume.values, 0, footprint
    full = np.all(inside | ~footprint[:, :, None], axis=(0, 1))     # per layer
    if not full.any():
        return volume.values, 0, footprint
    k = int(np.argmax(full))
    while k + 1 < len(full) and full[k + 1]:
        k += 1
    k0 = max(int(np.argmax(full)), k - 1)
    return volume.values[:, :, k0:], k0, footprint


def _rhino_mesh_coloured(points, faces, shade, palette):
    """numpy points / faces + shade (0..1 per point) -> coloured Rhino mesh."""
    import System
    import System.Drawing as sd

    mesh = rg.Mesh()
    mesh.Vertices.AddVertices([rg.Point3f(x, y, z) for x, y, z in points.tolist()])
    if faces.shape[1] == 4:
        mesh.Faces.AddFaces([rg.MeshFace(a, b, c, d) for a, b, c, d in faces.tolist()])
    else:
        mesh.Faces.AddFaces([rg.MeshFace(a, b, c) for a, b, c in faces.tolist()])
    levels = np.rint(shade * (len(palette) - 1)).astype(int).tolist()
    mesh.VertexColors.SetColors(System.Array[sd.Color]([palette[i] for i in levels]))
    mesh.Normals.ComputeNormals()
    mesh.Compact()                    # also keeps the colours in step
    return mesh


def relief_mesh(volume, top, span=0.8, mode="smooth", coarse=False):
    """
    Clay volume -> Rhino mesh, coloured like clay under a low light: darker
    the deeper a point lies below the slab top, lighter on the rims.

    volume : Volume
    top    : float -- z of the slab top
    span   : float -- depth below the top that is coloured darkest
    mode   : "smooth" (marching cubes, needs scikit-image) or "voxels".
             Falls back to "voxels" if scikit-image is missing.
    coarse : bool -- marching cubes on every second voxel: about a quarter
             of the triangles, for a quick preview while carving

    Only the relief is meshed finely (see _crop_to_relief); the solid slab
    under it is one plain box. Building the Rhino mesh is the slow part on a
    laptop, so fewer triangles is what makes this fast.
    """
    import System.Drawing as sd

    grid = volume.grid
    s = grid.voxel_size
    if volume.values.size == 0 or volume.values.min() >= 0:
        return rg.Mesh()
    values, k0, footprint = _crop_to_relief(volume)
    start = np.array(volume.start) + (0, 0, k0)

    if mode == "smooth":
        try:
            from skimage.measure import marching_cubes
        except ImportError:
            print("scikit-image is missing: showing voxels.")
            mode = "voxels"
    # When cropped, the relief continues one layer down unchanged, so no
    # surface (no cap) forms at the cut: the mesh stays open there and the
    # base box below closes it.
    below = 1 if k0 > 0 else 0
    if below:
        values = np.concatenate([values[:, :, :1], values], axis=2)
        start = start - (0, 0, 1)

    if mode == "smooth":
        padded = np.pad(values, ((1, 1), (1, 1), (1 - below, 1)), constant_values=grid.band)
        points, faces, _, _ = marching_cubes(
            padded, level=0.0, step_size=2 if coarse else 1, allow_degenerate=False)
        points[:, 2] += below           # only 1 - below layers of padding under z
        points = grid.origin + (points - 1 + 0.5 + start) * s
    else:
        points, faces = _voxel_faces(values < 0)
        if below:                       # drop the squares under the extra layer
            keep = ~np.all(points[faces][:, :, 2] == 0, axis=1)
            faces = faces[keep]
        points = grid.origin + (points + start) * s

    span = max(float(span), 1e-6)
    palette = [sd.Color.FromArgb(*(int(round(d + (l - d) * f)) for d, l in zip(_CLAY_DARK, _CLAY_LIGHT)))
               for f in np.linspace(0.0, 1.0, _SHADES)]
    mesh = _rhino_mesh_coloured(points, faces, clay_shade(points[:, 2], top, span), palette)

    # The solid slab under the relief: one box, as dark as the deepest clay.
    if k0 > 0:
        cols = np.nonzero(footprint.any(axis=1))[0]
        rows = np.nonzero(footprint.any(axis=0))[0]
        layers = np.nonzero((volume.values < 0).any(axis=(0, 1)))[0]
        low = grid.origin + (np.array([cols[0], rows[0], layers[0]]) + volume.start) * s
        high = grid.origin + (np.array([cols[-1] + 1, rows[-1] + 1, 0]) + volume.start) * s
        # Where the open relief mesh ends: the centre of the extra layer for
        # marching cubes, its bottom for voxels.
        high[2] = grid.origin[2] + (start[2] + (0.5 if mode == "smooth" else 0.0)) * s
        if high[2] > low[2]:
            base = rg.Mesh.CreateFromBox(rg.BoundingBox(low[0], low[1], low[2],
                                                        high[0], high[1], high[2]), 1, 1, 1)
            base.VertexColors.CreateMonotoneMesh(palette[0])
            mesh.Append(base)
    return mesh


def impact_summary(strikes, thickness):
    """Report of the strikes: displaced and raised clay, deepest crater."""
    if not strikes:
        return "no impacts"
    displaced = sum(s.displaced for s in strikes)
    rim = sum(s.rim for s in strikes)
    deepest = max(s.depth for s in strikes)
    lines = [
        "impacts      : {}".format(len(strikes)),
        "displaced    : {:.2f} units3, {:.2f} raised as rims ({:.0f} %), rest compacted".format(
            displaced, rim, 100.0 * rim / displaced if displaced else 0.0),
        "tallest rim  : {:.2f}".format(rim_headroom(strikes)),
        "deepest      : {:.2f}  -> floor {:.2f} of {:.2f}".format(
            deepest, thickness - deepest, thickness),
    ]
    if thickness - deepest < _RELIEF_MIN_FLOOR * thickness:
        lines.append("WARNING: floor under a crater is thinner than 1/3 of the slab.")
    return "\n".join(lines)


def stroke_summary(strokes, thickness, min_wall, voxel_size=None):
    """Report of the strokes: depth, narrowest wall, range of tool lean."""
    if not strokes:
        return "no strokes"
    frames = [f for s in strokes for f in s.frames]
    deepest = max(f["immersion"] for f in frames)
    cutting = [f["wall"] for f in frames if f["immersion"] > 0.05 * deepest]
    wall = min(cutting) if cutting else None
    rolls = [f["roll"] for f in frames]
    rings = sum(1 for s in strokes if s.kind == "ring")
    lines = [
        "strokes      : {} rings, {} flow lines, {} TCP planes".format(
            rings, len(strokes) - rings, len(frames)),
        "deepest      : {:.2f}  -> floor {:.2f} of {:.2f}".format(
            deepest, thickness - deepest, thickness),
        "narrowest wall: {}  (min_wall {:.2f})".format(
            "{:.2f}".format(wall) if wall is not None else "-", min_wall),
        "tool roll    : {:.0f} .. {:.0f} deg".format(min(rolls), max(rolls)),
    ]
    if wall is not None and wall < min_wall - 1e-6:
        lines.append("WARNING: a wall is thinner than min_wall.")
    if voxel_size and deepest < voxel_size:
        lines.append("WARNING: the strokes are shallower than one voxel: lower voxel_size.")
    return "\n".join(lines)


def carve_status(count, operations, label, state):
    """One line per fact about the carving so far."""
    total = len(operations)
    adds = sum(1 for op in operations if op.kind == "add")
    return "\n".join([
        "status       : {}".format(state),
        "operations   : {} / {}  ({} add, {} cut)".format(count, total, adds, total - adds),
        "last         : {}".format(label or "-"),
    ])
