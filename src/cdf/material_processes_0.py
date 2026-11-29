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

Use in a GHPython 3 component, for example:

    from cdf.material_processes_0 import sand_ridge_along_curve
    a = sand_ridge_along_curve(curve, radius, height)

where `curve` is a Curve input (Item Access) and `radius` / `height` are sliders.

For the composed garden:

    tray, sand_bed, ridges, spheres = zen_sand_garden(length)
"""

import math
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

    sphere_radius = min(length * 0.018, inner_radius * 0.4)
    sphere_embed = min(sphere_radius * 0.4, base_z + _ZEN_FLOOR_THICKNESS)
    sphere_mesh = rg.Mesh.CreateFromSphere(
        rg.Sphere(
            rg.Point3d(
                center_x,
                center_y,
                base_z + sphere_radius - sphere_embed,
            ),
            sphere_radius,
        ),
        32,
        16,
    )
    if sphere_mesh is None or not sphere_mesh.IsValid:
        raise RuntimeError("Could not create a central sphere mesh.")
    return ridges, sphere_mesh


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
    ridges = []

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
                rg.Point3d(
                    corner_x + inward_x * radius * math.cos(angle),
                    corner_y + inward_y * radius * math.sin(angle),
                    base_z,
                )
            )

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
    length = float(length)
    repose_angle = float(repose_angle)
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("length must be positive and finite.")
    if length < 0.5:
        raise ValueError("length must be at least 0.5 model units.")
    if not math.isfinite(repose_angle) or not 25.0 <= repose_angle <= 42.0:
        raise ValueError("repose_angle must be finite and between 25 and 42 degrees.")

    half = length / 2.0
    outer = half + _ZEN_WALL_THICKNESS
    tray = [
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

    sand_bed = _zen_sand_bed(length, half)
    base_z = _ZEN_BED_THICKNESS - min(
        _ZEN_BED_THICKNESS * 0.25, max(0.002, _ZEN_TOLERANCE * 2.0)
    )
    ripple_patterns = [
        (-0.31, -0.31, 0.14, 5),
        (-0.22, -0.16, 0.12, 4),
        (-0.12, -0.04, 0.15, 6),
        (0.00, 0.08, 0.16, 5),
        (0.12, 0.18, 0.13, 4),
        (0.23, 0.27, 0.14, 5),
        (0.34, 0.34, 0.12, 5),
    ]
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

    for corner_x_sign, corner_y_sign in ((-1.0, 1.0), (1.0, -1.0)):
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
