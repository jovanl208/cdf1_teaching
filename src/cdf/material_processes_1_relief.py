"""
Material processes 1 -- clay relief tools: impacts, loop-tool strokes, carving.

The generic part of assignment 4. The design itself (what is carved where,
and why) is in material_processes_1_wave; this module knows how a tool
meets the clay.

The clay is a VOLUME (signed distances on a voxel grid, see
material_processes_1_volume):

* dozens of overlapping cuts never fail, as Brep booleans can;
* clay that is pushed aside, not removed, is a union (min) on the same grid;
* every tool is written straight into the grid as an implicit shape (FRep):
  a ball strike (capsule), the rim it raises (flattened torus) and the swept
  loop tool (a union of thin elliptic slabs, one per TCP plane). Nothing is
  meshed and ray cast, which keeps it fast on a laptop.

Material and process rules built into the geometry:

1. A loop tool REMOVES clay: a stroke is a pure difference.
2. A ball DISPLACES clay: rim_fraction of the crater volume rises as a rim,
   the rest is compacted. The rim is added before the crater is cut.
3. The tool is rigid. A stroke changes depth only by how far the tool is
   pressed in (immersion): it enters and leaves gently (taper), and is
   pressed in less where the neighbouring line is close, so the wall between
   two grooves never gets thinner than min_wall.
4. The tool has an orientation, given by its TCP plane (tcp_frame): upright
   on the clay surface it rides on, leaning sideways (roll) and held at an
   angle of attack (lead).

Contents, in the order of the Grasshopper canvas:

* Strike, strike_breps, rim_headroom, impact_operations -- ball impacts
* tool_axes, tcp_frame, Stroke, tool_profiles, stroke_tool,
  stroke_operations                                     -- loop-tool strokes
* stroke_volume, capsule_volume, rim_volume             -- implicit tools
* iterative_relief                                      -- the carving, step by step
* relief_mesh                                           -- clay -> coloured Rhino mesh
* impact_summary, stroke_summary, carve_status          -- report panels

Units are those of the Rhino model; the defaults assume centimetres.
"""

import math
import time

import numpy as np
import Rhino.Geometry as rg
import scriptcontext as sc

from .material_processes_1_volume import (
    BAND_VOXELS,
    Volume,
    _check_same_grid,
    _overlap,
    _voxel_faces,
    boolean_union_volume,
    brep_to_volume,
)

_RELIEF_TOLERANCE = 0.001
_RELIEF_MAX_ROLL = 45.0         # the hand cannot lean the tool further (degrees)
_RELIEF_RIM_FLATTEN = 0.5       # rim height / rim half width
_RELIEF_MIN_FLOOR = 1.0 / 3.0   # thinnest floor under a cut, x slab thickness
_RELIEF_FRAME_DISPLAY = 4       # show every n-th TCP plane

# Colours of the mesh, dark (deep) -> light (surface and above).
PALETTES = {
    "clay": ((112, 78, 52), (222, 186, 140)),
    "indigo": ((24, 44, 86), (236, 228, 208)),     # Prussian blue on paper, as the print
}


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
    return taper_in_out(s, length, taper, taper)


def taper_in_out(s, length, taper_in, taper_out):
    """
    taper_factor with a different length at the start and at the end: a
    stroke that is flicked out of the clay lifts over a long taper_out.
    """
    entry = smoothstep(s / taper_in) if taper_in > 0.0 else 1.0
    exit_ = smoothstep((length - s) / taper_out) if taper_out > 0.0 else 1.0
    return entry * exit_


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


def _unit(v):
    length = math.sqrt(sum(c * c for c in v))
    if length < 1e-12:
        raise ValueError("Zero-length direction.")
    return tuple(c / length for c in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def tool_axes(tangent, surface_normal, roll_deg, lead_deg):
    """
    Axes of the loop tool's profile plane at a point of a stroke.

    tangent        : (x, y, z) direction of the stroke
    surface_normal : (x, y, z) normal of the clay surface the tool rides on
                     ((0, 0, 1) on a flat slab)

    Upright tool: x = across the stroke (to the left), y = along the surface
    normal, profile-plane normal = along the stroke. Then two rotations:

    roll : about the stroke direction, positive leans the top to the left
    lead : about the across axis, positive leans the top backwards
           (angle of attack: the tool is pulled, handle trailing)

    Returns (xaxis, yaxis, normal) as (x, y, z) tuples, all unit length.
    """
    n = _unit(surface_normal)
    along = _dot(tangent, n)
    t = _unit(tuple(tangent[i] - along * n[i] for i in range(3)))   # in the surface
    a = _cross(n, t)                                                # left of the stroke

    r = math.radians(roll_deg)
    up = tuple(n[i] * math.cos(r) + a[i] * math.sin(r) for i in range(3))
    across = tuple(a[i] * math.cos(r) - n[i] * math.sin(r) for i in range(3))

    lead = math.radians(lead_deg)
    yaxis = tuple(up[i] * math.cos(lead) - t[i] * math.sin(lead) for i in range(3))
    normal = tuple(t[i] * math.cos(lead) + up[i] * math.sin(lead) for i in range(3))
    return across, yaxis, normal


def profile_reach(half_width, half_depth, xaxis, yaxis, direction=(0.0, 0.0, 1.0)):
    """How far an ellipse with these axes reaches from its centre against `direction`."""
    return math.hypot(half_width * _dot(xaxis, direction), half_depth * _dot(yaxis, direction))


def tool_lean(yaxis):
    """Angle of the tool's axis from vertical (degrees): what the hand feels."""
    return math.degrees(math.acos(max(-1.0, min(1.0, yaxis[2]))))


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
# 2. impacts: balls pressed into the clay, and the rims they raise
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
# 3. strokes: TCP planes along a toolpath, the swept tool, cut operations
# ---------------------------------------------------------------------------


class Stroke(object):
    """
    A toolpath with the tool placed along it.

    kind   : what the stroke draws, e.g. "outline", "band", "claw"
    curve  : Rhino.Geometry.Curve -- the toolpath on the clay surface
    frames : list of dicts, one per TCP plane (see tcp_frame):
        origin, xaxis, yaxis, normal : the profile plane as (x, y, z) tuples;
                    origin is the centre of the ellipse, x across, y "up"
                    along the tool, normal along the stroke
        plane     : the same plane as a Rhino.Geometry.Plane (for display)
        immersion : depth the tool cuts there
        roll      : sideways lean against the surface normal (degrees)
        lean      : angle of the tool from vertical (degrees)
        wall      : estimated wall left to the neighbouring line, or None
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


def tcp_frame(point, tangent, surface_normal, half_width, half_depth, immersion,
              roll=0.0, lead=0.0, wall=None):
    """
    Place the loop tool at one point of a stroke: its TCP plane.

    point          : (x, y, z) point of the clay surface the stroke passes
    tangent        : (x, y, z) direction of the stroke there
    surface_normal : (x, y, z) normal of the clay surface there
    half_width, half_depth : the elliptic loop profile
    immersion      : how deep the tool cuts, measured along the surface normal
    roll, lead     : lean of the tool (degrees, see tool_axes)
    wall           : wall left to the neighbouring line (for the report), or None

    The centre of the ellipse is lifted along the surface normal so that its
    lowest point (seen from the surface) is exactly `immersion` deep, also
    when the tool leans.

    Returns a dict: origin, xaxis, yaxis, normal (tuples), plane
    (Rhino.Geometry.Plane, for display), immersion, roll, lean, wall.
    """
    xaxis, yaxis, normal = tool_axes(tangent, surface_normal, roll, lead)
    n = _unit(surface_normal)
    lift = profile_reach(half_width, half_depth, xaxis, yaxis, n) - immersion
    origin = tuple(point[i] + lift * n[i] for i in range(3))
    plane = rg.Plane(rg.Point3d(*origin), rg.Vector3d(*xaxis), rg.Vector3d(*yaxis))
    return {"origin": origin, "xaxis": xaxis, "yaxis": yaxis, "normal": normal,
            "plane": plane, "immersion": immersion, "roll": roll,
            "lean": tool_lean(yaxis), "wall": wall}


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
# 4. implicit shapes (FReps): swept stroke, ball, rim
# ---------------------------------------------------------------------------


def stroke_volume(grid, stroke, overlap=1.2):
    """
    The swept loop tool of a Stroke, written straight into the grid (an FRep).

    The sweep is the union of thin elliptic slabs, one per TCP plane: the
    ellipse (half width w along x, half depth d along y) moved `overlap`
    half-spacings both ways in the direction the tool travels, so
    neighbouring slabs overlap, also on the outside of a bend. Moving it
    along the path, not along the plane normal, keeps the floor of the groove
    smooth when the tool is held at a lead angle (the plane is tilted). Each slab only touches the few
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
    # The direction the tool moves: along the path of the profile centres.
    if len(origins) > 1:
        sweeps = np.gradient(origins, axis=0)
        sweeps /= np.maximum(np.linalg.norm(sweeps, axis=1, keepdims=True), 1e-12)
    else:
        sweeps = normals.copy()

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
    for i, (o, xa, ya, na, sw, h) in enumerate(zip(origins, xaxes, yaxes, normals, sweeps, half)):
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
        # Sheared slab: the ellipse moved along the sweep direction (not along
        # the plane normal, which tilts with the lead angle and would leave a
        # sawtooth floor). t = how far along the sweep a point is from the
        # plane; (u, v) = where it lies in the profile once moved back.
        c = max(float(np.dot(sw, na)), 0.2)
        t = (x * na[0] + y * na[1] + z * na[2]) / c
        u = x * xa[0] + y * xa[1] + z * xa[2] - t * float(np.dot(sw, xa))
        v = x * ya[0] + y * ya[1] + z * ya[2] - t * float(np.dot(sw, ya))

        f = np.sqrt((u / w) ** 2 + (v / d) ** 2)
        g = np.sqrt((u / (w * w)) ** 2 + (v / (d * d)) ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            ellipse = np.where(g > 1e-12, (f - 1.0) * f / g, -small)
        # The first and last slab stop at their plane: the stroke ends there.
        if i == 0:
            along = np.maximum(-t, t - h) * c
        elif i == last:
            along = np.maximum(t, -t - h) * c
        else:
            along = (np.abs(t) - h) * c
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
# 5. carving, one operation per Grasshopper solution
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
# 6. display and reports
# ---------------------------------------------------------------------------


_SHADES = 64                    # colour levels of the clay mesh


def clay_shade(z, top, span):
    """
    0 (dark) at `span` below the surface, 0.8 on the surface, 1 on the
    highest rims. top is the surface height: one number for a flat slab, or
    an array (one per point) for a curved substrate.
    """
    return np.clip((np.asarray(z, dtype=float) - (np.asarray(top) - span)) / (1.25 * span), 0.0, 1.0)


def _surface_height(top, points):
    """top as a number, or as a function (x, y) -> height of the uncarved surface."""
    if callable(top):
        return top(points[:, 0], points[:, 1])
    return float(top)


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


def relief_mesh(volume, top, span=0.8, mode="smooth", coarse=False, palette="clay"):
    """
    Clay volume -> Rhino mesh, coloured by depth: darker the deeper a point
    lies below the uncarved surface, lighter on the rims. On a curved
    substrate the carved lines are dark wherever they are, not the valleys.

    volume : Volume
    top    : float -- z of a flat slab top, or a function (x, y) -> z of the
             uncarved surface (e.g. Swell.height)
    span   : float -- depth below the surface that is coloured darkest
    palette: "clay" (terracotta) or "indigo" (Prussian blue on paper)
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
    dark, light = PALETTES.get(palette, PALETTES["clay"])
    colours = [sd.Color.FromArgb(*(int(round(d + (l - d) * f)) for d, l in zip(dark, light)))
               for f in np.linspace(0.0, 1.0, _SHADES)]
    shade = clay_shade(points[:, 2], _surface_height(top, points), span)
    mesh = _rhino_mesh_coloured(points, faces, shade, colours)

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
            base.VertexColors.CreateMonotoneMesh(colours[0])
            mesh.Append(base)
    return mesh


def impact_summary(strikes, thickness):
    """
    Report of the strikes: displaced and raised clay, deepest crater.
    thickness: clay under the surface where the balls land.
    """
    if not strikes:
        return "no impacts"
    displaced = sum(s.displaced for s in strikes)
    rim = sum(s.rim for s in strikes)
    deepest = max(s.depth for s in strikes)
    lines = [
        "impacts      : {}  (ball radius {:.2f} .. {:.2f})".format(
            len(strikes), min(s.radius for s in strikes), max(s.radius for s in strikes)),
        "displaced    : {:.2f} units3, {:.2f} raised as rims ({:.0f} %), rest compacted".format(
            displaced, rim, 100.0 * rim / displaced if displaced else 0.0),
        "tallest rim  : {:.2f}".format(rim_headroom(strikes)),
        "deepest      : {:.2f}  -> floor {:.2f} of {:.2f}".format(
            deepest, thickness - deepest, thickness),
    ]
    if thickness - deepest < _RELIEF_MIN_FLOOR * thickness:
        lines.append("WARNING: floor under a crater is thinner than 1/3 of the slab.")
    return "\n".join(lines)


def stroke_summary(strokes, min_wall, voxel_size=None):
    """Report of the strokes: count per kind, depth, narrowest wall, tool orientation."""
    if not strokes:
        return "no strokes"
    frames = [f for s in strokes for f in s.frames]
    deepest = max(f["immersion"] for f in frames)
    cutting = [f["wall"] for f in frames
               if f["wall"] is not None and f["immersion"] > 0.05 * deepest]
    wall = min(cutting) if cutting else None
    # Orientation where the tool is in the clay (not in the air at the ends).
    in_clay = [f for f in frames if f["immersion"] > 0.05 * deepest] or frames
    rolls = [f["roll"] for f in in_clay]
    leans = [f["lean"] for f in in_clay]
    kinds = []
    for s in strokes:
        if s.kind not in kinds:
            kinds.append(s.kind)
    counts = ", ".join("{} {}".format(sum(1 for s in strokes if s.kind == k), k) for k in kinds)
    lines = [
        "strokes      : {}  ({} TCP planes)".format(counts, len(frames)),
        "deepest      : {:.2f}".format(deepest),
        "narrowest wall: {}  (min_wall {:.2f})".format(
            "{:.2f}".format(wall) if wall is not None else "-", min_wall),
        "tool roll    : {:.0f} .. {:.0f} deg against the surface normal (in the clay)".format(min(rolls), max(rolls)),
        "tool lean    : {:.0f} .. {:.0f} deg from vertical (surface + roll + lead)".format(
            min(leans), max(leans)),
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
