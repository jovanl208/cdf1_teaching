"""
Material processes 0 -- sand pouring as Rhino.Geometry functions for Grasshopper.

Python versions of exercises/material-processes-0/sand_pouring_geometric.ghx:

* sand_ridge_along_curve           -- a sand ridge poured along a curve
                                      (constant radius and height)
* sand_ridge_along_curve_variable  -- several ridges along the same curve, one
                                      per (radius, height) pair
* sand_cones_at_points             -- sand cones of a given volume poured at points,
                                      unioned into piles
* zen_sand_garden                  -- an additive Zen-garden composition in a
                                      square tray with central spirals and
                                      corner-centered quarter-circle ridges
* zen_sand_simulation              -- a Zen garden in which every grain of sand
                                      falls from a drop height and settles at
                                      the angle of repose (see section 5);
                                      pattern "flow" (lines streaming around
                                      stone islands) or "rings" (the layout of
                                      zen_sand_garden)

Use in a GHPython 3 component, for example:

    from cdf.material_processes_0 import sand_ridge_along_curve
    a = sand_ridge_along_curve(curve, radius, height)

where `curve` is a Curve input (Item Access) and `radius` / `height` are sliders.

For the composed garden:

    tray, sand_bed, ridges, spheres = zen_sand_garden(length)

For the simulated garden (see assignments/assignment_03/zen_sand_simulation.py):

    state = zen_sand_simulation(length, repose_angle, drop_height, pattern="flow")
    zen_sand_simulation_run(state)
    tray, stones, sand, grains, funnel, report = zen_sand_simulation_geometry(state)
"""

import math
import random

import Rhino.Geometry as rg

_BLEND_CONTINUITY = [
    rg.BlendContinuity.Position,
    rg.BlendContinuity.Tangency,
    rg.BlendContinuity.Curvature,
]

_ZEN_TRAY_DEPTH = 0.12
_ZEN_FLOOR_THICKNESS = 0.01
_ZEN_WALL_THICKNESS = 0.02
_ZEN_BED_THICKNESS = 0.02
_ZEN_TOLERANCE = 0.001
_ZEN_RING_SPACING_FACTOR = 0.17
_ZEN_SLOPE_RUN_FACTOR = 0.32
# (centre x, centre y, outer radius) as fractions of the tray length, ring count
_ZEN_RIPPLE_PATTERNS = [
    (-0.31, -0.31, 0.14, 5),
    (-0.22, -0.16, 0.12, 4),
    (-0.12, -0.04, 0.15, 6),
    (0.00, 0.08, 0.16, 5),
    (0.12, 0.18, 0.13, 4),
    (0.23, 0.27, 0.14, 5),
    (0.34, 0.34, 0.12, 5),
]
_ZEN_CORNERS = ((-1.0, 1.0), (1.0, -1.0))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _offset_curve(curve, distance, tolerance):
    """Offset a curve in World XY with sharp corners and return a single curve."""
    result = curve.Offset(
        rg.Plane.WorldXY, distance, tolerance, rg.CurveOffsetCornerStyle.Sharp
    )
    if not result:
        raise ValueError("Could not offset curve by {}.".format(distance))
    if len(result) > 1:
        result = rg.Curve.JoinCurves(result, tolerance)
    return result[0]


def _blend(curve_a, curve_b, continuity):
    """Blend from the end of curve_a to the start of curve_b (bulge 1, 1)."""
    index = max(0, min(2, int(continuity)))
    return rg.Curve.CreateBlendCurve(curve_a, curve_b, _BLEND_CONTINUITY[index], 1.0, 1.0)


def _flipped(curve):
    copy = curve.DuplicateCurve()
    copy.Reverse()
    return copy


def _loft(curve_a, curve_b, loft_type=rg.LoftType.Normal):
    breps = rg.Brep.CreateFromLoft(
        [curve_a, curve_b], rg.Point3d.Unset, rg.Point3d.Unset, loft_type, False
    )
    if not breps:
        raise ValueError("Loft failed.")
    return breps[0]


def _cap(curves, tolerance):
    """Join curves into a closed loop and fill it (planar if possible, else a patch)."""
    joined = rg.Curve.JoinCurves(curves, tolerance)
    if not joined:
        raise ValueError("Could not join cap curves.")
    loop = joined[0]
    planar = rg.Brep.CreatePlanarBreps(loop, tolerance)
    if planar:
        return planar[0]
    patch = rg.Brep.CreatePatch([loop], 10, 10, tolerance)
    if patch is None:
        raise ValueError("Could not fill cap curve.")
    return patch


def _ridge_brep(curve, heights, offset_left, offset_right, count, crest_width,
                continuity, tolerance):
    """
    Shared builder for the two curve functions.

    curve        : Rhino.Geometry.Curve -- pouring path (in World XY)
    heights      : list of float -- height per pour point (last value repeats)
    offset_left  : float -- base offset distance on the positive side
    offset_right : float -- base offset distance on the negative side
    """
    if curve is None:
        raise ValueError("curve must be provided.")
    if not heights:
        raise ValueError("At least one height must be given.")

    # Divide the curve into pour points and lift each one to its cone tip.
    params = curve.DivideByCount(int(count), True)
    tips = []
    for i, t in enumerate(params):
        point = curve.PointAt(t)
        h = heights[min(i, len(heights) - 1)]
        tips.append(rg.Point3d(point.X, point.Y, point.Z + h))

    # Crest: a curve through the tips, widened slightly so it can be capped.
    crest = rg.Curve.CreateInterpolatedCurve(tips, 3, rg.CurveKnotStyle.Chord)
    top_a = _offset_curve(crest, crest_width, tolerance)
    top_b = _offset_curve(crest, -crest_width, tolerance)

    # Base: the pouring curve offset to both sides.
    base_a = _offset_curve(curve, offset_left, tolerance)
    base_b = _offset_curve(curve, -offset_right, tolerance)

    # Rounded ends: blend the two sides together at the end and the start.
    base_end = _blend(base_a, _flipped(base_b), continuity)
    base_start = _blend(_flipped(base_a), base_b, continuity)
    top_end = _blend(top_a, _flipped(top_b), continuity)
    top_start = _blend(_flipped(top_a), top_b, continuity)

    parts = [
        _loft(base_a, top_a),                                  # side A
        _loft(base_b, top_b),                                  # side B
        _loft(base_end, top_end, rg.LoftType.Straight),        # end face
        _loft(base_start, top_start, rg.LoftType.Straight),    # start face
        _cap([base_end, base_start, base_a, base_b], tolerance),  # bottom
        _cap([top_end, top_start, top_a, top_b], tolerance),      # crest
    ]
    return list(rg.Brep.JoinBreps(parts, tolerance))


# ---------------------------------------------------------------------------
# 1. ridge along a curve
# ---------------------------------------------------------------------------


def sand_ridge_along_curve(
    curve,
    radius=19.0,
    height=25.0,
    count=10,
    crest_width=0.1,
    continuity=1,
    tolerance=0.001,
):
    """
    Build a sand ridge poured along a curve.

    curve       : Rhino.Geometry.Curve -- pouring path, lying in World XY
    radius      : float -- base half-width (offset to each side of the curve)
    height      : float -- height of the ridge above the curve
    count       : int   -- number of segments the curve is divided into
    crest_width : float -- half-width of the flat crest along the top
    continuity  : int   -- end blend continuity: 0 position, 1 tangency, 2 curvature
    tolerance   : float -- model tolerance for offsets and joins

    Returns a list of Rhino.Geometry.Brep (one closed Brep when the join succeeds).
    """
    return _ridge_brep(
        curve, [height], radius, radius, count, crest_width, continuity, tolerance
    )


# ---------------------------------------------------------------------------
# 2. ridge along a curve with varying widths / heights
# ---------------------------------------------------------------------------


def sand_ridge_along_curve_variable(
    curve,
    radii=None,
    heights=None,
    count=10,
    crest_width=0.1,
    continuity=1,
    tolerance=0.001,
):
    """
    Build several sand ridges along the same curve, one per (radius, height) pair.

    Each radius is used for both the left and the right side of its ridge, so
    radii [27, 18] with heights [22, 15] give a wide, tall ridge (r 27, h 22)
    and a narrower, lower one (r 18, h 15) poured along the same path.

    curve       : Rhino.Geometry.Curve -- pouring path, lying in World XY
    radii       : list of float -- base half-width of each ridge. Default [27, 18].
    heights     : list of float -- height of each ridge. Default [22, 15].
                  If radii and heights have different lengths, the last value of
                  the shorter list is repeated (Grasshopper "longest list").
    count       : int   -- number of segments the curve is divided into
    crest_width : float -- half-width of the crest along the top
    continuity  : int   -- end blend continuity: 0 position, 1 tangency, 2 curvature
    tolerance   : float -- model tolerance for offsets and joins

    Returns a list of Rhino.Geometry.Brep, one ridge per pair.
    """
    if radii is None:
        radii = [27.0, 18.0]
    if heights is None:
        heights = [22.0, 15.0]
    if not isinstance(radii, (list, tuple)):
        radii = [radii]
    if not isinstance(heights, (list, tuple)):
        heights = [heights]
    if not radii or not heights:
        raise ValueError("radii and heights must not be empty.")

    ridges = []
    for i in range(max(len(radii), len(heights))):
        radius = float(radii[min(i, len(radii) - 1)])
        height = float(heights[min(i, len(heights) - 1)])
        ridges.extend(
            _ridge_brep(
                curve, [height], radius, radius, count, crest_width, continuity,
                tolerance,
            )
        )
    return ridges


# ---------------------------------------------------------------------------
# 3. cones at points
# ---------------------------------------------------------------------------


def sand_cones_at_points(points, volumes, slope_angle=34.0, tolerance=0.001):
    """
    Pour a sand cone of a given volume at each point and union overlapping cones.

    points      : list of Rhino.Geometry.Point3d -- cone locations (Z is ignored,
                  every cone base sits on World XY at Z = 0)
    volumes     : list of float -- positive cone volume per point (model units cubed)
    slope_angle : float -- angle of repose of the sand, in degrees above horizontal
    tolerance   : float -- tolerance for the boolean union

    Returns a tuple (cones, breps, status):
        cones  : list of Rhino.Geometry.Brep -- individual capped cones
        breps  : list of Rhino.Geometry.Brep -- unioned result (the cones if the
                 union fails)
        status : str -- description of the union result
    """
    points = list(points or [])
    volumes = list(volumes or [])
    if len(points) != len(volumes):
        raise ValueError("points and volumes must have the same number of items.")

    slope = math.tan(math.radians(slope_angle))
    down = rg.Vector3d(0.0, 0.0, -1.0)

    cones = []
    for index, (point, volume) in enumerate(zip(points, volumes)):
        volume = float(volume)
        if not math.isfinite(volume) or volume <= 0.0:
            raise ValueError(
                "Volume at index {} must be positive and finite.".format(index)
            )

        # V = pi * r^2 * h / 3 with r = h / tan(slope)  ->  solve for h
        height = (3.0 * volume * slope * slope / math.pi) ** (1.0 / 3.0)
        radius = height / slope
        apex = rg.Point3d(point.X, point.Y, height)
        cone = rg.Cone(rg.Plane(apex, down), height, radius)
        if not cone.IsValid:
            raise ValueError("Could not create a valid cone for point {}.".format(index))
        cones.append(cone.ToBrep(True))

    union = rg.Brep.CreateBooleanUnion(cones, tolerance) if cones else None
    breps = [b for b in union if b is not None] if union else []

    if breps:
        status = "Solid union succeeded: {} Brep(s) from {} cone(s).".format(
            len(breps), len(cones)
        )
    elif cones:
        breps = cones
        status = "Warning: solid union failed; returning the {} cone(s).".format(
            len(cones)
        )
    else:
        status = "No cones to union."

    return cones, breps, status


def _zen_tray(length):
    """Floor and four walls of the square tray (Breps)."""
    half = length / 2.0
    outer = half + _ZEN_WALL_THICKNESS
    return [
        rg.Box(
            rg.Plane.WorldXY,
            rg.Interval(-outer, outer),
            rg.Interval(-outer, outer),
            rg.Interval(-_ZEN_FLOOR_THICKNESS, 0.0),
        ).ToBrep(),
        rg.Box(
            rg.Plane.WorldXY,
            rg.Interval(-outer, -half),
            rg.Interval(-outer, outer),
            rg.Interval(0.0, _ZEN_TRAY_DEPTH),
        ).ToBrep(),
        rg.Box(
            rg.Plane.WorldXY,
            rg.Interval(half, outer),
            rg.Interval(-outer, outer),
            rg.Interval(0.0, _ZEN_TRAY_DEPTH),
        ).ToBrep(),
        rg.Box(
            rg.Plane.WorldXY,
            rg.Interval(-half, half),
            rg.Interval(-outer, -half),
            rg.Interval(0.0, _ZEN_TRAY_DEPTH),
        ).ToBrep(),
        rg.Box(
            rg.Plane.WorldXY,
            rg.Interval(-half, half),
            rg.Interval(half, outer),
            rg.Interval(0.0, _ZEN_TRAY_DEPTH),
        ).ToBrep(),
    ]


def _zen_validate(length, repose_angle):
    """Check and convert the two Zen-garden parameters."""
    length = float(length)
    repose_angle = float(repose_angle)
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("length must be positive and finite.")
    if length < 0.5:
        raise ValueError("length must be at least 0.5 model units.")
    if not math.isfinite(repose_angle) or not 25.0 <= repose_angle <= 42.0:
        raise ValueError("repose_angle must be finite and between 25 and 42 degrees.")
    return length, repose_angle


def _zen_ridge_base_z():
    """Height at which the ridges sit, slightly sunk into the sand bed."""
    return _ZEN_BED_THICKNESS - min(
        _ZEN_BED_THICKNESS * 0.25, max(0.002, _ZEN_TOLERANCE * 2.0)
    )


def _zen_ripple_dimensions(center_x, center_y, outer_radius, half):
    outer_radius *= 1.3
    available_radius = half - max(abs(center_x), abs(center_y))
    outer_radius = min(
        outer_radius,
        available_radius
        / (1.0 + _ZEN_RING_SPACING_FACTOR * _ZEN_SLOPE_RUN_FACTOR),
    )
    spacing = outer_radius * _ZEN_RING_SPACING_FACTOR
    slope_run = spacing * _ZEN_SLOPE_RUN_FACTOR
    return outer_radius, spacing, slope_run, available_radius


def _zen_ripple_pattern(
    center_x, center_y, outer_radius, ring_count, length,
    repose_angle, base_z, half
):
    """Create concentric, sloped sand ridges around one central stone."""
    outer_radius, spacing, slope_run, available_radius = _zen_ripple_dimensions(
        center_x, center_y, outer_radius, half
    )
    ridge_height = slope_run * math.tan(math.radians(repose_angle))
    inner_radius = outer_radius - spacing * (ring_count - 1)
    if inner_radius <= slope_run:
        raise ValueError("The ridge pattern is too small for its ring count.")
    if outer_radius + slope_run > available_radius + _ZEN_TOLERANCE:
        raise ValueError("A sand ridge extends outside the tray.")

    ridges = []
    for ring_index in range(ring_count):
        major_radius = outer_radius - ring_index * spacing
        profile = rg.Polyline(
            [
                rg.Point3d(center_x + major_radius - slope_run, center_y, base_z),
                rg.Point3d(center_x + major_radius + slope_run, center_y, base_z),
                rg.Point3d(
                    center_x + major_radius,
                    center_y,
                    base_z + ridge_height,
                ),
                rg.Point3d(center_x + major_radius - slope_run, center_y, base_z),
            ]
        )
        axis = rg.Line(
            rg.Point3d(center_x, center_y, base_z),
            rg.Point3d(center_x, center_y, base_z + 1.0),
        )
        surface = rg.RevSurface.Create(profile, axis)
        ridge = surface.ToBrep() if surface is not None else None
        if ridge is None or not ridge.IsValid or not ridge.IsSolid:
            raise RuntimeError(
                "Could not create solid sand ridge {}.".format(ring_index)
            )
        ridges.append(ridge)

    (stone_x, stone_y, stone_z), sphere_radius = _zen_stone(
        center_x, center_y, inner_radius, length, base_z
    )
    sphere_mesh = rg.Mesh.CreateFromSphere(
        rg.Sphere(rg.Point3d(stone_x, stone_y, stone_z), sphere_radius),
        32,
        16,
    )
    if sphere_mesh is None or not sphere_mesh.IsValid:
        raise RuntimeError("Could not create a central sphere mesh.")
    return ridges, sphere_mesh


def _zen_stone(center_x, center_y, inner_radius, length, base_z):
    """Centre and radius of the small stone sphere in the middle of one ripple."""
    sphere_radius = min(length * 0.018, inner_radius * 0.4)
    sphere_embed = min(sphere_radius * 0.4, base_z + _ZEN_FLOOR_THICKNESS)
    center = (center_x, center_y, base_z + sphere_radius - sphere_embed)
    return center, sphere_radius


def _zen_corner_ripple_layout(
    corner_x_sign,
    corner_y_sign,
    length,
    repose_angle,
    half,
    ripple_patterns,
):
    """
    Pure-math layout of the quarter-circle ridges in one open tray corner.

    Returns a dict with the ridge cross-section (base_half_width, crest_width,
    ridge_height) and 'arcs': one list of (x, y) points per ring, outermost first.
    """
    base_half_width = length * 0.013
    crest_width = length * 0.0027
    ridge_height = (base_half_width - crest_width) * math.tan(
        math.radians(repose_angle)
    )
    outer_radius = length * 0.45
    inner_radius = length * 0.075
    corner_x = corner_x_sign * half
    corner_y = corner_y_sign * half
    inward_x = -corner_x_sign
    inward_y = -corner_y_sign
    for center_x, center_y, radius, _ in ripple_patterns:
        center_x *= length
        center_y *= length
        main_outer_radius, _, slope_run, _ = _zen_ripple_dimensions(
            center_x, center_y, radius * length, half
        )
        center_distance = math.hypot(
            corner_x - center_x, corner_y - center_y
        )
        outer_radius = min(
            outer_radius,
            center_distance
            - main_outer_radius
            - slope_run
            - base_half_width
            - _ZEN_TOLERANCE,
        )
    if outer_radius <= inner_radius:
        raise ValueError("The corner ripple does not fit beside the central spirals.")

    ring_count = 7
    spacing = (outer_radius - inner_radius) / (ring_count - 1)
    edge_clearance = length * 0.02
    arcs = []

    for ring_index in range(ring_count):
        radius = outer_radius - ring_index * spacing
        angle_margin = math.asin(
            min(1.0, edge_clearance / (radius - base_half_width))
        )
        start_angle = angle_margin
        end_angle = math.pi / 2.0 - angle_margin
        points = []
        sample_count = 33
        for sample_index in range(sample_count):
            t = float(sample_index) / (sample_count - 1)
            angle = start_angle + (end_angle - start_angle) * t
            points.append(
                (
                    corner_x + inward_x * radius * math.cos(angle),
                    corner_y + inward_y * radius * math.sin(angle),
                )
            )
        arcs.append(points)

    return {
        "base_half_width": base_half_width,
        "crest_width": crest_width,
        "ridge_height": ridge_height,
        "arcs": arcs,
    }


def _zen_corner_ripple_ridges(
    corner_x_sign,
    corner_y_sign,
    length,
    repose_angle,
    base_z,
    half,
    ripple_patterns,
):
    """Create clipped quarter-circle ridges in one open tray corner."""
    layout = _zen_corner_ripple_layout(
        corner_x_sign, corner_y_sign, length, repose_angle, half, ripple_patterns
    )
    base_half_width = layout["base_half_width"]
    crest_width = layout["crest_width"]
    ridge_height = layout["ridge_height"]
    ridges = []

    for ring_index, arc in enumerate(layout["arcs"]):
        points = [rg.Point3d(x, y, base_z) for x, y in arc]
        curve = rg.Curve.CreateInterpolatedCurve(
            points, 3, rg.CurveKnotStyle.Chord
        )
        if curve is None or not curve.IsValid:
            raise RuntimeError(
                "Could not create corner ripple path {}.".format(ring_index)
            )
        ridge_breps = _ridge_brep(
            curve,
            [ridge_height],
            base_half_width,
            base_half_width,
            32,
            crest_width,
            2,
            _ZEN_TOLERANCE,
        )
        if not ridge_breps or any(
            brep is None or not brep.IsValid or not brep.IsSolid
            for brep in ridge_breps
        ):
            raise RuntimeError(
                "Could not create solid corner ridge {}.".format(ring_index)
            )
        ridges.extend(ridge_breps)
    return ridges


def _zen_sand_bed(length, half):
    """Create a closed sand bed with subtle, smooth height variation."""
    sample_count = 17
    amplitude = min(
        _ZEN_BED_THICKNESS * 0.15, max(0.0005, length * 0.0005)
    )
    points = []
    for i in range(sample_count):
        u = float(i) / (sample_count - 1)
        x = -half + length * u
        for j in range(sample_count):
            v = float(j) / (sample_count - 1)
            y = -half + length * v
            edge_fade = math.sin(math.pi * u) * math.sin(math.pi * v)
            variation = (
                0.55
                * math.sin(2.0 * math.pi * (1.1 * u + 0.18))
                * math.cos(2.0 * math.pi * (1.4 * v + 0.31))
                + 0.3
                * math.sin(2.0 * math.pi * (2.5 * u - 0.2))
                * math.sin(2.0 * math.pi * (2.1 * v + 0.4))
                + 0.15
                * math.cos(2.0 * math.pi * (4.2 * u + 0.1))
                * math.sin(2.0 * math.pi * (3.7 * v - 0.3))
            )
            z = _ZEN_BED_THICKNESS + amplitude * edge_fade * variation
            points.append(rg.Point3d(x, y, z))

    surface = rg.NurbsSurface.CreateThroughPoints(
        points, sample_count, sample_count, 3, 3, False, False
    )
    if surface is None or not surface.IsValid:
        raise RuntimeError("Could not create the uneven sand-bed surface.")

    u_domain = surface.Domain(0)
    v_domain = surface.Domain(1)
    top_edges = [
        surface.IsoCurve(0, u_domain.T0),
        surface.IsoCurve(0, u_domain.T1),
        surface.IsoCurve(1, v_domain.T0),
        surface.IsoCurve(1, v_domain.T1),
    ]
    top_brep = surface.ToBrep()
    if top_brep is None or any(edge is None for edge in top_edges):
        raise RuntimeError("Could not create the uneven sand-bed boundary.")
    parts = [top_brep]
    for top_edge in top_edges:
        start = top_edge.PointAtStart
        end = top_edge.PointAtEnd
        bottom_edge = rg.LineCurve(
            rg.Point3d(start.X, start.Y, 0.0),
            rg.Point3d(end.X, end.Y, 0.0),
        )
        side_breps = rg.Brep.CreateFromLoft(
            [top_edge, bottom_edge],
            rg.Point3d.Unset,
            rg.Point3d.Unset,
            rg.LoftType.Straight,
            False,
        )
        if not side_breps:
            raise RuntimeError("Could not create a sand-bed side.")
        parts.extend(side_breps)

    bottom_edges = [
        rg.LineCurve(
            rg.Point3d(-half, -half, 0.0),
            rg.Point3d(half, -half, 0.0),
        ),
        rg.LineCurve(
            rg.Point3d(half, -half, 0.0),
            rg.Point3d(half, half, 0.0),
        ),
        rg.LineCurve(
            rg.Point3d(half, half, 0.0),
            rg.Point3d(-half, half, 0.0),
        ),
        rg.LineCurve(
            rg.Point3d(-half, half, 0.0),
            rg.Point3d(-half, -half, 0.0),
        ),
    ]
    parts.append(_cap(bottom_edges, _ZEN_TOLERANCE))
    bed_breps = rg.Brep.JoinBreps(parts, _ZEN_TOLERANCE)
    if not bed_breps or len(bed_breps) != 1 or not bed_breps[0].IsSolid:
        raise RuntimeError("Could not create a closed uneven sand bed.")
    return bed_breps[0]


# ---------------------------------------------------------------------------
# 4. additive Zen-garden composition
# ---------------------------------------------------------------------------


def zen_sand_garden(length=3.0, repose_angle=34.0):
    """
    Create a dry-sand Zen garden with central spirals and corner ripples.

    The square tray's inside side length is adjustable; its wall depth is fixed
    at 0.12 model units. A continuous, subtly uneven sand bed fills the tray.
    Seven central groups of concentric, peaked ridges are retained. Quarter-
    circle ridges replace the side waves in the two opposite open corners.
    All ridge geometry stays inside the tray and scales with its length.

    length       : float -- inside side length of the square tray (default 3.0)
    repose_angle : float -- dry-sand angle of repose in degrees (default 34)

    Returns a tuple (tray, sand_bed, ridges, spheres):
        tray     : list of Rhino.Geometry.Brep -- floor and four tray walls
        sand_bed : Rhino.Geometry.Brep -- continuous layer covering the tray
        ridges   : list of Rhino.Geometry.Brep -- central and corner ridges
        spheres  : list of Rhino.Geometry.Mesh -- small central stone meshes

    The components remain separate so Grasshopper can preview or color each
    type independently. Pattern proportions scale with the tray length.
    Lengths use the active Rhino model units.
    """
    length, repose_angle = _zen_validate(length, repose_angle)

    half = length / 2.0
    tray = _zen_tray(length)

    sand_bed = _zen_sand_bed(length, half)
    base_z = _zen_ridge_base_z()
    ripple_patterns = _ZEN_RIPPLE_PATTERNS
    ridges = []
    spheres = []
    for center_x, center_y, radius, ring_count in ripple_patterns:
        pattern_ridges, sphere_mesh = _zen_ripple_pattern(
            center_x * length,
            center_y * length,
            radius * length,
            ring_count,
            length,
            repose_angle,
            base_z,
            half,
        )
        ridges.extend(pattern_ridges)
        spheres.append(sphere_mesh)

    for corner_x_sign, corner_y_sign in _ZEN_CORNERS:
        ridges.extend(
            _zen_corner_ripple_ridges(
                corner_x_sign,
                corner_y_sign,
                length,
                repose_angle,
                base_z,
                half,
                ripple_patterns,
            )
        )

    return tray, sand_bed, ridges, spheres


# ---------------------------------------------------------------------------
# 5. simulated Zen garden: sand falls from a height and settles
# ---------------------------------------------------------------------------
#
# The same composition as zen_sand_garden, but no sand is modelled as a Brep.
# A funnel pours grains from `drop_height`: first a level rain for the bed,
# then along every ring and corner arc of the zen layout. Each grain falls
# under gravity and, once it lands, follows the rule of the 3D falling-sand
# voxel automaton from exercises/material-processes-0/sand_pouring_simulation:
# go straight down if free, otherwise one voxel down into a random free
# lower neighbour (of the 8), until it can not move any more.
#
# Dry sand never overhangs, so the voxel grid is stored sparsely: one integer
# column height per cell. A voxel is cell wide and cell * tan(repose) high,
# so "one cell sideways, one voxel down" is exactly the angle of repose.

_SIM_GRAVITY = 9.81            # m/s2, as in the falling-disk exercise
_SIM_TIME_STEP = 1.0 / 60.0    # s per tick; landing is found per column
_SIM_STABLE_STEPS = 12         # quiet ticks before "Finished" (as in exercise)
_SIM_HEADROOM = 4              # voxels above the highest column where grains wake
_SIM_PATH_SAMPLES = 0.01       # max spacing of pour-path points, x tray length
_SIM_SAND_DARK = (150, 118, 72)
_SIM_SAND_LIGHT = (236, 214, 164)
_SIM_NEIGHBOURS = [
    (di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di != 0 or dj != 0
]


def zen_pour_program(length=3.0, repose_angle=34.0):
    """
    Describe where and how much sand the funnel pours for the Zen garden.

    Uses the same layout as zen_sand_garden (ripple centres, ring spacing,
    corner arcs, stones), but returns plain numbers instead of Breps.

    Returns a dict:
        length, repose_angle, bed  : tray length, angle of repose, bed thickness
        stones : list of ((x, y, z), radius) -- the central stone spheres
        paths  : list of dicts {"points": [(x, y), ...], "closed": bool,
                 "area": cross-section area of the ridge poured along it}
    """
    length, repose_angle = _zen_validate(length, repose_angle)
    half = length / 2.0
    base_z = _zen_ridge_base_z()
    slope = math.tan(math.radians(repose_angle))
    sample_spacing = length * _SIM_PATH_SAMPLES

    stones = []
    paths = []
    for center_x, center_y, radius, ring_count in _ZEN_RIPPLE_PATTERNS:
        center_x *= length
        center_y *= length
        outer_radius, spacing, slope_run, available_radius = _zen_ripple_dimensions(
            center_x, center_y, radius * length, half
        )
        ridge_height = slope_run * slope
        inner_radius = outer_radius - spacing * (ring_count - 1)
        if inner_radius <= slope_run:
            raise ValueError("The ridge pattern is too small for its ring count.")
        if outer_radius + slope_run > available_radius + _ZEN_TOLERANCE:
            raise ValueError("A sand ridge extends outside the tray.")

        for ring_index in range(ring_count):
            ring_radius = outer_radius - ring_index * spacing
            count = max(24, int(math.ceil(2.0 * math.pi * ring_radius / sample_spacing)))
            points = [
                (
                    center_x + ring_radius * math.cos(2.0 * math.pi * k / count),
                    center_y + ring_radius * math.sin(2.0 * math.pi * k / count),
                )
                for k in range(count)
            ]
            # triangular ridge profile of _zen_ripple_pattern: base 2*run, height h
            paths.append({"points": points, "closed": True,
                          "area": slope_run * ridge_height})
        stones.append(_zen_stone(center_x, center_y, inner_radius, length, base_z))

    for corner_x_sign, corner_y_sign in _ZEN_CORNERS:
        layout = _zen_corner_ripple_layout(
            corner_x_sign, corner_y_sign, length, repose_angle, half,
            _ZEN_RIPPLE_PATTERNS,
        )
        # trapezoid profile of _ridge_brep: base 2*half width, crest 2*crest width
        area = (layout["base_half_width"] + layout["crest_width"]) * layout["ridge_height"]
        for arc in layout["arcs"]:
            paths.append({"points": arc, "closed": False, "area": area})

    return {
        "length": length,
        "repose_angle": repose_angle,
        "bed": _ZEN_BED_THICKNESS,
        "stones": stones,
        "paths": paths,
    }


# Flow pattern: raked lines that stream around three stone islands.
# Each island: centre (x, y) and stones (dx, dy, radius), as fractions of the
# tray length, and the number of rings raked around it (3 + 2 + 2 stones).
_ZEN_FLOW_ISLANDS = [
    ((-0.22, 0.12), [(0.0, 0.0, 0.045), (0.055, -0.035, 0.028), (-0.04, -0.045, 0.02)], 4),
    ((0.24, -0.20), [(0.0, 0.0, 0.035), (0.045, 0.02, 0.02)], 3),
    ((0.27, 0.30), [(0.0, 0.0, 0.028), (-0.035, 0.025, 0.016)], 2),
]
_ZEN_FLOW_ANGLE = 12.0         # direction the lines run, degrees from +X
_ZEN_FLOW_SPACING = 0.033      # line spacing, x tray length
_ZEN_FLOW_RING_SPACING = 0.7   # ring spacing, x line spacing
_ZEN_FLOW_RIDGE_RUN = 0.22     # half base width of a raked ridge, x line spacing
_ZEN_FLOW_STONE_SINK = 0.45    # part of a stone's diameter sunk below the floor


def _flow_velocity(x, y, islands, angle):
    """
    Unit direction of potential flow past cylinders: a uniform stream at
    `angle` plus one doublet per island, so every island zone (radius R) is
    flowed around.  dw/dz = e^-ia - sum(R^2 e^ia / (z - z_k)^2), v = conj(dw/dz).
    """
    z = complex(x, y)
    rotation = complex(math.cos(angle), math.sin(angle))
    dwdz = rotation.conjugate()
    for (cx, cy), zone in islands:
        d = z - complex(cx, cy)
        dwdz -= zone * zone * rotation / (d * d)
    v = dwdz.conjugate()
    speed = abs(v)
    if speed < 1e-12:
        return 0.0, 0.0
    return v.real / speed, v.imag / speed


def _flow_speed(x, y, islands, angle):
    """
    Speed |v| of the same potential flow, relative to the free stream (= 1
    far from the islands). Between two streamlines the flow is constant, so
    the local distance between neighbouring lines is spacing / speed: the
    lines pinch together where the water speeds up beside an island.
    """
    z = complex(x, y)
    rotation = complex(math.cos(angle), math.sin(angle))
    dwdz = rotation.conjugate()
    for (cx, cy), zone in islands:
        d = z - complex(cx, cy)
        dwdz -= zone * zone * rotation / (d * d)
    return abs(dwdz)


def _flow_streamline(start, islands, angle, step, half, margin, max_steps):
    """
    Trace one streamline with RK4 from `start` downstream. Returns the parts
    of it that lie inside the tray (minus `margin`), as lists of (x, y).
    The trace stops early if it enters an island zone.
    """
    limit = half - margin
    runs, current = [], []
    x, y = start
    for _ in range(max_steps):
        inside = abs(x) <= limit and abs(y) <= limit
        in_zone = any(math.hypot(x - cx, y - cy) < zone * 0.98
                      for (cx, cy), zone in islands)
        if in_zone:
            break
        if inside:
            current.append((x, y))
        elif current:
            runs.append(current)
            current = []
        k1 = _flow_velocity(x, y, islands, angle)
        k2 = _flow_velocity(x + 0.5 * step * k1[0], y + 0.5 * step * k1[1], islands, angle)
        k3 = _flow_velocity(x + 0.5 * step * k2[0], y + 0.5 * step * k2[1], islands, angle)
        k4 = _flow_velocity(x + step * k3[0], y + step * k3[1], islands, angle)
        x += step * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0
        y += step * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0
        if (x * math.cos(angle) + y * math.sin(angle)) > 2.0 * half:
            break                      # well past the tray
    if current:
        runs.append(current)
    return runs


def zen_flow_program(length=3.0, repose_angle=34.0, angle=None, spacing=None):
    """
    Pour programme for the "flow around stone islands" garden.

    Raked lines run across the tray and bend around three stone islands
    (3 + 2 + 2 stones) as streamlines of water flowing past rocks; every
    island is wrapped in concentric rings. Same return format as
    zen_pour_program, so the simulation can pour either.

    angle   : float, optional -- flow direction in degrees from +X
              (default _ZEN_FLOW_ANGLE)
    spacing : float, optional -- line spacing as a fraction of the length
              (default _ZEN_FLOW_SPACING)

    Besides the pour data, the result holds "islands" (centre, zone radius)
    and "angle" (radians), so other processes (e.g. clay carving) can reuse
    the same flow field.
    """
    length, repose_angle = _zen_validate(length, repose_angle)
    flow_angle = _ZEN_FLOW_ANGLE if angle is None else float(angle)
    spacing_factor = _ZEN_FLOW_SPACING if spacing is None else float(spacing)
    if not math.isfinite(spacing_factor) or spacing_factor <= 0.0:
        raise ValueError("spacing must be positive and finite.")
    half = length / 2.0
    slope = math.tan(math.radians(repose_angle))
    spacing = spacing_factor * length
    ring_spacing = _ZEN_FLOW_RING_SPACING * spacing
    ridge_run = _ZEN_FLOW_RIDGE_RUN * spacing
    area = ridge_run * ridge_run * slope           # triangle at repose
    margin = 0.02 * length                         # as the corner arcs
    sample_spacing = length * _SIM_PATH_SAMPLES

    stones, paths, islands = [], [], []
    for (ix, iy), island_stones, ring_count in _ZEN_FLOW_ISLANDS:
        cx, cy = ix * length, iy * length
        cluster = 0.0
        for dx, dy, r in island_stones:
            radius = r * length
            sx, sy = cx + dx * length, cy + dy * length
            stones.append(((sx, sy, radius * (1.0 - 2.0 * _ZEN_FLOW_STONE_SINK)), radius))
            cluster = max(cluster, math.hypot(sx - cx, sy - cy) + radius)
        first = cluster + 0.6 * spacing
        for k in range(ring_count):
            ring_radius = first + k * ring_spacing
            count = max(24, int(math.ceil(2.0 * math.pi * ring_radius / sample_spacing)))
            points = [
                (cx + ring_radius * math.cos(2.0 * math.pi * j / count),
                 cy + ring_radius * math.sin(2.0 * math.pi * j / count))
                for j in range(count)
            ]
            paths.append({"points": points, "closed": True, "area": area})
        zone = first + (ring_count - 1) * ring_spacing + 0.5 * spacing
        if max(abs(cx), abs(cy)) + zone > half - margin:
            raise ValueError("A stone island does not fit inside the tray.")
        islands.append(((cx, cy), zone))
    for a in range(len(islands)):
        for b in range(a + 1, len(islands)):
            (ax, ay), za = islands[a]
            (bx, by), zb = islands[b]
            if math.hypot(ax - bx, ay - by) < za + zb + spacing:
                raise ValueError("Two stone islands are too close together.")

    angle = math.radians(flow_angle)
    along = (math.cos(angle), math.sin(angle))
    across = (-math.sin(angle), math.cos(angle))
    reach = 1.5 * half                             # covers the rotated tray
    steps = int(6.0 * length / (0.25 * spacing))
    count = int(math.ceil(reach / spacing))
    for k in range(-count, count):
        offset = (k + 0.5) * spacing               # never on a dividing line
        start = (-2.0 * half * along[0] + offset * across[0],
                 -2.0 * half * along[1] + offset * across[1])
        for run in _flow_streamline(start, islands, angle, 0.25 * spacing,
                                    half, margin, steps):
            run_length = sum(math.hypot(b[0] - a[0], b[1] - a[1])
                             for a, b in zip(run[:-1], run[1:]))
            if run_length > spacing:
                paths.append({"points": run, "closed": False, "area": area})

    return {
        "length": length,
        "repose_angle": repose_angle,
        "bed": _ZEN_BED_THICKNESS,
        "stones": stones,
        "paths": paths,
        "islands": islands,
        "angle": angle,
    }


_SIM_PATTERNS = {"flow": zen_flow_program, "rings": zen_pour_program}


def _sim_path_stops(points, closed, count):
    """`count` evenly spaced funnel stops along a polyline (centre of each share)."""
    if closed:
        points = list(points) + [points[0]]
    lengths = [0.0]
    for a, b in zip(points[:-1], points[1:]):
        lengths.append(lengths[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    total = lengths[-1]
    stops = []
    segment = 0
    for k in range(count):
        s = (k + 0.5) / count * total
        while segment < len(points) - 2 and lengths[segment + 1] < s:
            segment += 1
        a, b = points[segment], points[segment + 1]
        seg_len = lengths[segment + 1] - lengths[segment]
        t = (s - lengths[segment]) / seg_len if seg_len > 0.0 else 0.0
        stops.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return stops, total


def zen_sand_simulation(
    length=3.0,
    repose_angle=34.0,
    drop_height=0.6,
    cell=0.01,
    spread=0.02,
    seed=1,
    pattern="flow",
):
    """
    Set up a falling-sand simulation of the Zen garden (nothing poured yet).

    length       : float -- inside side length of the square tray
    repose_angle : float -- angle of repose of the dry sand (degrees, 25..42)
    drop_height  : float -- height above the tray floor the funnel pours from
    cell         : float -- grid resolution; voxels are cell x cell x cell*tan(repose)
    spread       : float -- random sideways speed of the grains leaving the
                            funnel (m/s); higher drops therefore scatter wider
    seed         : int   -- random seed, same seed = same garden
    pattern      : str   -- "flow" (lines streaming around stone islands) or
                            "rings" (the ripple layout of zen_sand_garden)

    Returns the state dict used by zen_sand_simulation_step / _run / _geometry.
    """
    received = pattern
    pattern = str(pattern).strip().lower()
    if pattern not in _SIM_PATTERNS:
        raise ValueError("pattern must be one of: {}; got {!r}.".format(
            ", ".join(sorted(_SIM_PATTERNS)), received))
    program = _SIM_PATTERNS[pattern](length, repose_angle)
    length = program["length"]
    drop_height = float(drop_height)
    cell = float(cell)
    spread = max(0.0, float(spread))
    if not math.isfinite(drop_height) or not 0.05 <= drop_height <= 20.0:
        raise ValueError("drop_height must be between 0.05 and 20 model units.")
    if not math.isfinite(cell) or not length / 1000.0 <= cell <= length / 20.0:
        raise ValueError("cell must be between length/1000 and length/20.")

    half = length / 2.0
    count = int(round(length / cell))
    cell = length / count
    voxel_height = cell * math.tan(math.radians(program["repose_angle"]))
    voxel_volume = cell * cell * voxel_height
    rng = random.Random(int(seed))

    # rigid base: tray floor (0) and the stone domes, in whole voxels
    base = [0] * (count * count)
    for (sx, sy, sz), radius in program["stones"]:
        i0 = max(0, int((sx - radius + half) / cell) - 1)
        i1 = min(count, int((sx + radius + half) / cell) + 2)
        j0 = max(0, int((sy - radius + half) / cell) - 1)
        j1 = min(count, int((sy + radius + half) / cell) + 2)
        for i in range(i0, i1):
            x = -half + (i + 0.5) * cell
            for j in range(j0, j1):
                y = -half + (j + 0.5) * cell
                d2 = radius * radius - (x - sx) ** 2 - (y - sy) ** 2
                if d2 > 0.0:
                    top = sz + math.sqrt(d2)
                    base[i * count + j] = max(base[i * count + j],
                                              int(round(top / voxel_height)))

    # the funnel programme: one (x, y) release point per grain, in pour order
    emitter = []
    # bed: rained through a sieve, one grain per cell per layer, so the bed
    # comes out level (the last, partial layer lands on random cells)
    bed_grains = int(round(program["bed"] * length * length / voxel_volume))
    cells = [(i, j) for i in range(count) for j in range(count)]
    poured = 0
    while poured < bed_grains:
        layer = list(cells)
        rng.shuffle(layer)
        for i, j in layer[: bed_grains - poured]:
            emitter.append((
                -half + (i + rng.random()) * cell,
                -half + (j + rng.random()) * cell,
            ))
        poured += min(len(layer), bed_grains - poured)
    funnel_paths = []
    for path in program["paths"]:
        _, path_length = _sim_path_stops(path["points"], path["closed"], 1)
        grains = int(round(path["area"] * path_length / voxel_volume))
        if grains > 0:
            stops, _ = _sim_path_stops(path["points"], path["closed"], grains)
            emitter.extend(stops)
        funnel_paths.append((path["points"], path["closed"]))

    return {
        "pattern": pattern,
        "length": length,
        "half": half,
        "repose_angle": program["repose_angle"],
        "drop_height": drop_height,
        "spread": spread,
        "cell": cell,
        "count": count,
        "voxel_height": voxel_height,
        "voxel_volume": voxel_volume,
        "base": base,
        "top": list(base),
        "sand": [0] * (count * count),
        "stones": program["stones"],
        "funnel_paths": funnel_paths,
        "emitter": emitter,
        "bed_grains": bed_grains,
        "released": 0,
        "settled": 0,
        "active": [],          # grains low enough to land: checked every tick
        "sleeping": {},        # wake tick -> grains still high above all sand
        "sleeping_count": 0,
        "max_top": max(base) if base else 0,
        "cap_level": (max(base) if base else 0) + _SIM_HEADROOM,
        "dirty": set(),        # columns changed since the last display update
        "neighbours": [di * count + dj for di, dj in _SIM_NEIGHBOURS],
        "expected_top": program["bed"] + max(
            [math.sqrt(path["area"] * math.tan(math.radians(program["repose_angle"])))
             for path in program["paths"]] or [0.0]),
        "display": None,
        "max_slope": None,
        "tick": 0,
        "stable_steps": 0,
        "finished": False,
        "rng": rng,
    }


def _sim_settle(state, i, j):
    """
    Voxel-automaton rule of the falling-sand exercise, for one landed grain:
    while a neighbouring column has a free voxel one level lower, move there
    (and drop to its top). Then the grain comes to rest on its column.
    """
    top = state["top"]
    count = state["count"]
    rng = state["rng"]
    offsets = state["neighbours"]
    last = count - 1
    index = i * count + j
    level = top[index]
    while True:
        if 0 < i < last and 0 < j < last:
            # interior column: flat offsets, same order as _SIM_NEIGHBOURS
            lower = [index + o for o in offsets if top[index + o] < level]
        else:
            lower = []
            for di, dj in _SIM_NEIGHBOURS:
                a = i + di
                b = j + dj
                if 0 <= a < count and 0 <= b < count and top[a * count + b] < level:
                    lower.append(a * count + b)
        if not lower:
            break
        index = rng.choice(lower)
        i, j = divmod(index, count)
        level = top[index]
    top[index] += 1
    state["sand"][index] += 1
    state["settled"] += 1
    state["dirty"].add(index)
    if top[index] > state["max_top"]:
        state["max_top"] = top[index]


def _sim_wake_tick(state, release_tick):
    """
    First tick at which a grain released at `release_tick` could reach the
    highest column (+ headroom). Before that it can not land anywhere, so it
    sleeps and costs nothing. One tick early, to be safe from rounding.
    """
    dt = _SIM_TIME_STEP
    fall = 0.5 * _SIM_GRAVITY * dt * dt
    drop = state["drop_height"] - state["cap_level"] * state["voxel_height"]
    if drop <= 0.0:
        return release_tick
    # smallest age k with fall * k * (k + 1) >= drop
    k = int(math.ceil((-1.0 + math.sqrt(1.0 + 4.0 * drop / fall)) / 2.0))
    return release_tick + max(0, k - 2)


def _sim_sleep(state, grain, tick):
    """Put a grain to sleep until its wake tick, or into `active` if due now."""
    wake = _sim_wake_tick(state, grain[4])
    if wake <= tick:
        return True
    state["sleeping"].setdefault(wake, []).append(grain)
    state["sleeping_count"] += 1
    return False


def _sim_rebucket(state, tick):
    """
    The highest column rose past the cap: wake times move earlier. Re-sort
    every sleeping grain; return those already due, in release order.
    """
    state["cap_level"] = state["max_top"] + _SIM_HEADROOM
    grains = [g for wake in sorted(state["sleeping"]) for g in state["sleeping"][wake]]
    grains.sort(key=lambda g: g[5])
    state["sleeping"] = {}
    state["sleeping_count"] = 0
    return [g for g in grains if _sim_sleep(state, g, tick)]


def _sim_grain_position(state, grain):
    """Position of a falling grain at the current tick (closed form, walls clamp)."""
    dt = _SIM_TIME_STEP
    age = state["tick"] - grain[4]
    half = state["half"]
    limit = half - 0.5 * state["cell"]
    x = min(max(grain[0] + grain[2] * dt * age, -limit), limit)
    y = min(max(grain[1] + grain[3] * dt * age, -limit), limit)
    z = state["drop_height"] - 0.5 * _SIM_GRAVITY * dt * dt * age * (age + 1)
    return x, y, z


def _sim_airborne(state):
    """Number of grains in the air (active + sleeping)."""
    return len(state["active"]) + state["sleeping_count"]


def zen_sand_simulation_step(state, ticks=1, release_per_tick=2000):
    """
    Advance the simulation by `ticks` time steps.

    Every tick the funnel releases up to `release_per_tick` grains at the drop
    height, all falling grains move under gravity, and every grain that reaches
    the sand surface settles to the angle of repose.

    Falling is computed in closed form (z_k = H - g dt^2 k (k + 1) / 2, the
    exact result of v -= g dt, z += v dt), so a grain high above all sand is
    not touched until it could land ("sleeping"); only grains near the surface
    are checked each tick. Grains still land in release order, so the result
    is the same as checking every grain every tick.

    Returns the number of grains still in the air.
    """
    if state["finished"]:
        return 0
    dt = _SIM_TIME_STEP
    count = state["count"]
    cell = state["cell"]
    half = state["half"]
    voxel_height = state["voxel_height"]
    top = state["top"]
    rng = state["rng"]
    spread = state["spread"]
    emitter = state["emitter"]
    drop_height = state["drop_height"]
    fall = 0.5 * _SIM_GRAVITY * dt * dt     # z_k = H - g dt^2 k (k + 1) / 2

    def land(grains, tick):
        """Check grains (in release order); return those still in the air."""
        airborne = []
        for grain in grains:
            age = tick - grain[4] + 1
            z = drop_height - fall * age * (age + 1)
            i = int((grain[0] + grain[2] * dt * age + half) / cell)
            j = int((grain[1] + grain[3] * dt * age + half) / cell)
            # the tray walls stop the grain sideways
            if i < 0 or i >= count:
                i = 0 if i < 0 else count - 1
            if j < 0 or j >= count:
                j = 0 if j < 0 else count - 1
            if z <= top[i * count + j] * voxel_height:
                _sim_settle(state, i, j)
            else:
                airborne.append(grain)
        return airborne

    for _ in range(int(ticks)):
        tick = state["tick"]
        # grains that come within reach of the sand this tick
        woken = state["sleeping"].pop(tick, [])
        state["sleeping_count"] -= len(woken)
        active = state["active"] + woken

        # release grains from the funnel: [x0, y0, vx, vy, release tick, id]
        start = state["released"]
        stop = min(len(emitter), start + int(release_per_tick))
        for n in range(start, stop):
            x, y = emitter[n]
            grain = [x, y, rng.gauss(0.0, spread), rng.gauss(0.0, spread), tick, n]
            if _sim_sleep(state, grain, tick):
                active.append(grain)
        state["released"] = stop

        # gravity, then land on the column underneath
        airborne = land(active, tick)
        # sand rose above the cap: re-sort the sleepers, land the ones due now
        while state["max_top"] > state["cap_level"]:
            due = _sim_rebucket(state, tick)
            airborne.extend(land(due, tick))
        state["active"] = airborne
        state["tick"] += 1

        if _sim_airborne(state) or state["released"] < len(emitter):
            state["stable_steps"] = 0
        else:
            state["stable_steps"] += 1
            if state["stable_steps"] >= _SIM_STABLE_STEPS:
                state["finished"] = True
                break
    return _sim_airborne(state)


def zen_sand_simulation_run(state, release_per_tick=2000, max_ticks=1000000):
    """Run the simulation until every grain has been poured and has settled."""
    while not state["finished"] and state["tick"] < max_ticks:
        zen_sand_simulation_step(state, 50, release_per_tick)
    return state


def _sim_max_slope(state):
    """Steepest slope between two sand columns, in degrees (scans the grid)."""
    count = state["count"]
    top = state["top"]
    sand = state["sand"]
    base = state["base"]
    max_step = 0
    for i in range(count):
        for j in range(count):
            index = i * count + j
            if not sand[index] or base[index]:
                continue
            for a, b in ((i + 1, j), (i, j + 1)):
                if a < count and b < count:
                    other = a * count + b
                    if sand[other] and not base[other]:
                        max_step = max(max_step, abs(top[index] - top[other]))
    return math.degrees(math.atan(max_step * state["voxel_height"] / state["cell"]))


def zen_sand_simulation_report(state):
    """
    Material check of the current state.

    Returns a dict with: released, total, falling, settled, volume (model
    units cubed), max_slope (degrees between sand columns; None while the
    sand is still moving, the grid scan is only done once at the end),
    status.
    """
    total = len(state["emitter"])
    max_slope = None
    if state["finished"]:
        status = "Finished"
        if state.get("max_slope") is None:
            state["max_slope"] = _sim_max_slope(state)
        max_slope = state["max_slope"]
    elif state["released"] < total:
        status = "Pouring"
    else:
        status = "Settling"
    return {
        "released": state["released"],
        "total": total,
        "falling": _sim_airborne(state),
        "settled": state["settled"],
        "volume": state["settled"] * state["voxel_volume"],
        "max_slope": max_slope,
        "status": status,
    }


_SIM_COLOUR_LEVELS = 64


def _sim_corner_height(state, vertex):
    """Height of a mesh vertex (cell corner): mean of the adjacent columns."""
    count = state["count"]
    top = state["top"]
    i, j = divmod(vertex, count + 1)
    total = 0
    n = 0
    for a in (i - 1, i):
        if 0 <= a < count:
            for b in (j - 1, j):
                if 0 <= b < count:
                    total += top[a * count + b]
                    n += 1
    return total * state["voxel_height"] / n


def _sim_colour_level(state, z):
    """Colour index of a height on the fixed scale 0 .. expected top of the sand."""
    t = z / state["expected_top"] if state["expected_top"] > 0.0 else 0.0
    return min(_SIM_COLOUR_LEVELS - 1, max(0, int(t * (_SIM_COLOUR_LEVELS - 1) + 0.5)))


def _sim_display(state):
    """
    Display cache: the sand mesh is built once, then only the vertices of
    columns that changed (state["dirty"]) are moved and recoloured. Tray,
    stones and funnel paths never change, so they are built once.
    """
    from System.Drawing import Color

    count = state["count"]
    cell = state["cell"]
    half = state["half"]
    display = state["display"]
    if display is None:
        palette = [
            Color.FromArgb(*[
                int(dark + (light - dark) * k / (_SIM_COLOUR_LEVELS - 1))
                for dark, light in zip(_SIM_SAND_DARK, _SIM_SAND_LIGHT)
            ])
            for k in range(_SIM_COLOUR_LEVELS)
        ]
        vertex_z = [_sim_corner_height(state, v) for v in range((count + 1) * (count + 1))]
        mesh = rg.Mesh()
        for i in range(count + 1):
            x = -half + i * cell
            for j in range(count + 1):
                z = vertex_z[i * (count + 1) + j]
                mesh.Vertices.Add(x, -half + j * cell, z)
                mesh.VertexColors.Add(palette[_sim_colour_level(state, z)])
        for i in range(count):
            for j in range(count):
                a = i * (count + 1) + j
                b = (i + 1) * (count + 1) + j
                mesh.Faces.AddFace(a, b, b + 1, a + 1)
        funnel = []
        for points, closed in state["funnel_paths"]:
            pts = [rg.Point3d(x, y, state["drop_height"]) for x, y in points]
            if closed:
                pts.append(pts[0])
            funnel.append(rg.PolylineCurve(pts))
        display = state["display"] = {
            "mesh": mesh,
            "vertex_z": vertex_z,
            "palette": palette,
            "tray": _zen_tray(state["length"]),
            "stones": [
                rg.Mesh.CreateFromSphere(rg.Sphere(rg.Point3d(*center), radius), 32, 16)
                for center, radius in state["stones"]
            ],
            "funnel": funnel,
            "updates": (count + 1) * (count + 1),
        }
        state["dirty"] = set()
    else:
        mesh = display["mesh"]
        vertex_z = display["vertex_z"]
        palette = display["palette"]
        corners = set()
        row = count + 1
        for index in state["dirty"]:
            i, j = divmod(index, count)
            v = i * row + j
            corners.update((v, v + 1, v + row, v + row + 1))
        state["dirty"] = set()
        updates = 0
        for v in corners:
            z = _sim_corner_height(state, v)
            if z != vertex_z[v]:
                level = _sim_colour_level(state, z)
                if level != _sim_colour_level(state, vertex_z[v]):
                    mesh.VertexColors.SetColor(v, palette[level])
                vertex_z[v] = z
                i, j = divmod(v, row)
                mesh.Vertices.SetVertex(v, -half + i * cell, -half + j * cell, z)
                updates += 1
        display["updates"] = updates
    mesh.Normals.ComputeNormals()
    return display


def zen_sand_simulation_geometry(state, max_grain_points=3000):
    """
    Rhino geometry of the current simulation state.

    Returns (tray, stones, sand, grains, funnel, report):
        tray   : list of Brep -- floor and walls of the tray
        stones : list of Mesh -- the stone spheres
        sand   : Rhino.Geometry.Mesh -- sand surface, vertex-coloured by height
                 (a copy of the cached, incrementally updated mesh)
        grains : list of Point3d -- grains in the air (at most max_grain_points)
        funnel : list of PolylineCurve -- funnel routes at the drop height
        report : str -- material report and status
    """
    display = _sim_display(state)
    count = state["count"]
    cell = state["cell"]
    voxel_height = state["voxel_height"]

    # a sample of the grains in the air: active ones, then sleepers
    airborne = _sim_airborne(state)
    stride = max(1, airborne // max(1, int(max_grain_points)))
    grains = []
    n = 0
    for bucket in [state["active"]] + [state["sleeping"][k] for k in sorted(state["sleeping"])]:
        for grain in bucket:
            if n % stride == 0:
                grains.append(rg.Point3d(*_sim_grain_position(state, grain)))
            n += 1

    info = zen_sand_simulation_report(state)
    slope = ("{:.1f} deg (angle of repose {:.1f} deg)".format(info["max_slope"], state["repose_angle"])
             if info["max_slope"] is not None else "checked when the sand has settled")
    report = "\n".join([
        "status       : {}".format(info["status"]),
        "pattern      : {}".format(state["pattern"]),
        "grains       : {} / {} poured ({:.0f} %), {} in the air".format(
            info["released"], info["total"], 100.0 * info["released"] / max(1, info["total"]),
            info["falling"]),
        "grid         : {0} x {0} cells of {1:.4f}, voxel height {2:.4f}".format(
            count, cell, voxel_height),
        "drop height  : {:.3f}  (fall time {:.2f} s)".format(
            state["drop_height"], math.sqrt(2.0 * state["drop_height"] / _SIM_GRAVITY)),
        "sand volume  : {:.4f} units3".format(info["volume"]),
        "max slope    : {}".format(slope),
    ])
    return (display["tray"], display["stones"], display["mesh"].Duplicate(), grains,
            display["funnel"], report)
