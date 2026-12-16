"""
Material processes 1 -- "Kanagawa in clay": the Great Wave as a clay relief.

Assignment 4. A relief after Katsushika Hokusai, "Under the Wave off
Kanagawa" (c. 1831, colour woodblock print, about 25.7 x 37.9 cm).

Design idea
-----------
The print is read as three geometric ideas, and each one is given to the
clay process that suits it:

1. THE WAVE IS A CURL. Its back, crest and lip follow one logarithmic
   (equiangular) spiral around the eye of the curl, under the lip. A
   logarithmic spiral looks the same at every size: scaled about its eye it
   is the same curve, turned. So ONE spiral gives every line of the wave:
   its silhouette and the bands inside it.
   -> The wave body is MODELLED first: a swell of clay that rises along the
      spiral (the substrate is a 3D form, not a flat slab).
   -> A LOOP TOOL then carves the silhouette and the bands along the spiral,
      riding on the swell. Order and depth follow the woodblock: the outline
      (the print's key block) is cut first and deepest, then the bands.

2. THE FOAM IS SELF-SIMILAR. Each claw at the lip is a small wave whose
   fingers are smaller waves again.
   -> Claw strokes grow recursively from the lip: each one the same spiral,
      smaller, carved with a smaller tool, flicked out of the clay at the
      tip (the tool lifts over most of the stroke, so the claw ends sharp).

3. THE SPRAY FALLS LIKE SNOW onto Mount Fuji, and Fuji has the shape of the
   small wave in the foreground.
   -> Spray: ball IMPACTS in trails thrown off the claw tips: each drop
      follows a falling parabola, placed at equal time steps (so the drops
      spread as they speed up) and smaller than the one before, struck at
      an angle in the direction it travels.
   -> Fuji: a raised cone in the substrate; its snowline carved as short
      streaks, each pulled down the mountain.
   -> The foreground wave: the same spiral generator as the big wave, at a
      third of its size.

Tool orientation is the design, not a side effect:

* the tool stands on the clay surface (TCP plane normal to the swell), so
  it leans with the swell's slopes;
* it banks into the curl (roll = roll_gain x curvature): the tighter the
  spiral gets towards the eye, the more the tool leans in and the steeper
  the outer wall of its groove -- the overhang of the lip, in miniature;
* it is held at an angle of attack (lead) and always pulled in the
  direction the water moves: bands from the back up to the crest, claws
  from the lip outwards, so the burr and the taper fall the way the print
  is drawn.

Material awareness:

* bands converge towards the crest (the spiral shrinks), so the tool is
  pressed in less there, to keep min_wall of clay between two grooves:
  the lines fade into hairlines at the crest, as in the print;
* the swell is built up before carving, so the strokes cut into a curved
  surface and the floor under every groove stays thick;
* spray impacts come last, so carving does not wipe out their rims.

Functions, in the order of the Grasshopper canvas
(assignments/assignment_04/clay_relief.ghx):

* great_wave        -- the composition: spirals, toolpaths, spray beads
  toolpath_curves / guide_curves / bead_points -- for display
* wave_swell        -- the 3D substrate: a height field (Swell)
  swell_volume      -- the substrate on a voxel grid
* carve_strokes     -- TCP planes along every toolpath -> Stroke list
* spray_strikes     -- one ball impact per spray bead -> Strike list
* (impact_operations, stroke_operations, iterative_relief, relief_mesh
   from material_processes_1_relief)

and wave_summary for the report panel. The panel lies in the XY plane with
its lower left corner at the origin, x to the right and y up, as the print
is seen. Units are centimetres.
"""

import math

import numpy as np
import Rhino.Geometry as rg

from .material_processes_1_relief import (
    Strike,
    Stroke,
    crater_radius,
    groove_half_width,
    immersion_for_chord,
    impact_displaced_volume,
    rim_section,
    roll_angle,
    taper_in_out,
    tcp_frame,
)
from .material_processes_1_volume import Volume, make_grid

PRINT_ASPECT = 25.7 / 37.9      # height / width of the print
GOLDEN_GROWTH = math.log((1.0 + math.sqrt(5.0)) / 2.0) / (math.pi / 2.0)   # 0.306

# The composition, read off the print. Positions are fractions of the panel
# (x of its width, y of its height); radii are fractions of its height.
# Angles in degrees, measured at the eye of the curl, anticlockwise from +x.
_BIG_WAVE = {
    "name": "great wave",
    "eye": (0.64, 0.57),        # under the lip, above Fuji
    "crest": 0.35,              # radius of the spiral straight above the eye
    "back": 205.0,              # where the spiral starts: the back of the wave, at the sea
    "end": -170.0,              # where the lip has curled in
    "body": 0.5,                # inner edge of the wave body, x outer radius
    "swell": 1.0,               # height of the swell, x wave_height
    "outline_end": -40.0,       # the outline stops where the claws take over
    "band_end": (20.0, 75.0),   # outer band ends at the lip, inner band at the crest
    "claws": (85.0, -80.0),     # claw roots along the lip
    "claw_share": 1.0,          # share of the claws (and generations) this wave gets
}
_SMALL_WAVE = {
    "name": "foreground wave",
    "eye": (0.33, 0.19),
    "crest": 0.12,              # a third of the great wave
    "back": 205.0,
    "end": -150.0,
    "body": 0.5,
    "swell": 0.6,
    "outline_end": -20.0,
    "band_end": (30.0, 80.0),
    "claws": (80.0, -50.0),
    "claw_share": 0.5,
}
_FUJI = {"apex": (0.72, 0.30), "base": 0.06, "half_base": 0.12, "snowline": 0.6, "teeth": 5}

_SWELL_RISE = math.radians(70.0)    # the swell rises over this much of the back
_SWELL_FALL = math.radians(180.0)   # and falls over this much of the curl
_SWELL_PEAK = 0.4                   # highest point across the body (0 = outline, 1 = inner edge)
_SWELL_SLOPE = 0.15                 # swell height <= this x body width: flanks stay under ~30 deg
_FUJI_RAMP = 0.08                   # flank of the Fuji cone, x panel height (gentle, as the wave)

_CLAW_SWEEP = math.radians(160.0)   # how far a claw curls
_CLAW_SIZE = 0.36                   # first claw radius, x radius of the lip at its root
_CLAW_RATIO = 0.45                  # each generation of claws, x the previous one
_CLAW_LEAN = math.radians(35.0)     # a claw leaves the lip turned this far forwards
_CLAW_FORKS = (0.35, 0.65)          # where along a claw the next claws grow
_CLAW_TOOLS = (1.0, 0.7, 0.5)       # tool size per claw generation (tool changes)
_CLAW_LIFT = 0.6                    # a claw is flicked out over this share of its length

_MARGIN = 0.03                      # nothing is carved this close to the edge, x panel height
_OCCLUSION_CLEAR = 0.025            # a line stops this far before a wave in front, x panel width
_SHORTEST = 0.025                   # shorter lines are not carved (a claw this short cannot read as
                                    # a curl with these tools), x panel width

_OUTLINE_TOOL = 1.25                # the key-block line: the largest tool
_SNOW_TOOL = 0.7
_SAMPLE = 0.004                     # point spacing of the toolpaths, x panel width

# Spray: every first-generation claw throws a trail of drops. A drop leaves
# the claw tip moving forwards and out of the curl and falls (a parabola).
# Drops are placed at EQUAL TIME steps, so they spread out as they speed up,
# and each is smaller than the one before: the spray thins as it falls.
_SPRAY_THROW = 0.035                # speed, x panel width per time step
_SPRAY_GRAVITY = 0.012              # x panel width per time step squared
_SPRAY_SHRINK = 0.75                # each drop of a trail, x the previous one
_SPRAY_GAP = 0.03                   # drops at least this far apart, x panel width
_SPRAY_CLEAR = 0.02                 # and this far from any toolpath


# ---------------------------------------------------------------------------
# 1. the logarithmic spiral (numpy, no Rhino)
# ---------------------------------------------------------------------------


class Spiral(object):
    """
    Logarithmic spiral  r(theta) = radius * exp(growth * (theta - angle)).

    eye    : (x, y) -- the centre of the curl
    radius : r at theta = angle
    angle  : reference angle (radians)
    growth : b. The curve crosses every ray from the eye at the same angle
             (atan(1 / b) from the ray), which is why it looks the same at
             every size. The golden spiral is b = 0.306.

    All curves here run CLOCKWISE (theta falling, r shrinking): the way the
    water curls in the print. scale multiplies r: the same spiral scaled
    about its eye, i.e. the same curve turned.
    """

    def __init__(self, eye, radius, angle, growth):
        if growth <= 0.0:
            raise ValueError("The spiral growth must be positive.")
        self.eye = np.array(eye, dtype=float)
        self.radius = float(radius)
        self.angle = float(angle)
        self.growth = float(growth)

    def r(self, theta, scale=1.0):
        return scale * self.radius * np.exp(self.growth * (np.asarray(theta) - self.angle))

    def theta(self, r, scale=1.0):
        """Angle where the (scaled) spiral has radius r."""
        return self.angle + np.log(np.asarray(r) / (scale * self.radius)) / self.growth

    def point(self, theta, scale=1.0):
        theta = np.asarray(theta, dtype=float)
        r = self.r(theta, scale)
        return np.stack([self.eye[0] + r * np.cos(theta), self.eye[1] + r * np.sin(theta)], axis=-1)

    def tangent(self, theta):
        """Unit direction of travel (clockwise) at theta."""
        theta = np.asarray(theta, dtype=float)
        b = self.growth
        e = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
        e_perp = np.stack([-np.sin(theta), np.cos(theta)], axis=-1)
        return -(b * e + e_perp) / math.sqrt(1.0 + b * b)

    def length(self, theta_from, theta_to, scale=1.0):
        """Arc length between two angles: sqrt(1 + b^2) / b x the change in r."""
        b = self.growth
        return math.sqrt(1.0 + b * b) / b * abs(float(self.r(theta_from, scale) - self.r(theta_to, scale)))

    def arc(self, theta_from, theta_to, step, scale=1.0):
        """
        Points from theta_from clockwise to theta_to (theta_from > theta_to),
        `step` apart along the curve. Arc length is linear in r, so equal
        steps in r are equal steps along the curve.

        Returns (points (n, 2), thetas (n,)).
        """
        count = max(2, int(math.ceil(self.length(theta_from, theta_to, scale) / step)) + 1)
        r = np.linspace(float(self.r(theta_from, scale)), float(self.r(theta_to, scale)), count)
        thetas = self.theta(r, scale)
        return self.point(thetas, scale), thetas

    @classmethod
    def through(cls, point, direction, radius, growth):
        """
        The spiral that passes `point` at distance `radius` from its eye,
        travelling (clockwise) in `direction`: a claw growing out of the lip.

        From tangent = -(b e + e_perp) / sqrt(1 + b^2), with e the unit
        vector from the eye to the point: e = -rotate(direction, -atan2(1, b)).
        """
        d = np.array(direction, dtype=float)
        d /= np.linalg.norm(d)
        a = -math.atan2(1.0, growth)
        e = -np.array([d[0] * math.cos(a) - d[1] * math.sin(a),
                       d[0] * math.sin(a) + d[1] * math.cos(a)])
        eye = np.array(point, dtype=float) - radius * e
        return cls(eye, radius, math.atan2(e[1], e[0]), growth)


# ---------------------------------------------------------------------------
# 2. the composition
# ---------------------------------------------------------------------------


class Wave(object):
    """
    One wave: a spiral and the body of water under it.

    spiral     : Spiral -- the outline (back, crest, lip); radius = crest
                 radius at angle pi / 2 (straight above the eye)
    back, end  : angles (radians) where the outline starts and where the
                 curl ends (back > pi / 2 > end)
    body       : the body is the band between the spiral and the same
                 spiral scaled by `body` (its inner edge, the hollow)
    swell      : height of the body, x wave_height (also limited by its width)
    spec       : the dict it was made from (_BIG_WAVE, _SMALL_WAVE)
    """

    def __init__(self, spec, width, height, growth):
        ex, ey = spec["eye"]
        self.name = spec["name"]
        self.spiral = Spiral((ex * width, ey * height), spec["crest"] * height,
                             math.pi / 2.0, growth)
        self.back = math.radians(spec["back"])
        self.end = math.radians(spec["end"])
        self.body = float(spec["body"])
        self.swell = float(spec["swell"])
        self.spec = spec

    def amplitude(self, theta):
        """Height of the swell along the wave: rises up the back, sinks into the curl."""
        theta = np.asarray(theta, dtype=float)
        rise = np.clip((self.back - theta) / _SWELL_RISE, 0.0, 1.0)
        fall = np.clip((theta - self.end) / _SWELL_FALL, 0.0, 1.0)
        return (rise * rise * (3 - 2 * rise)) * (fall * fall * (3 - 2 * fall))

    def depth_in_body(self, x, y):
        """
        Where (x, y) lies in the wave body: (eta, theta) arrays.

        eta is 0 on the outline and 1 on the inner edge (NaN outside the
        body). The spiral winds around the eye, so every winding of theta
        is tried; the deepest valid one wins.
        """
        dx = np.asarray(x, dtype=float) - self.spiral.eye[0]
        dy = np.asarray(y, dtype=float) - self.spiral.eye[1]
        rho = np.maximum(np.hypot(dx, dy), 1e-12)
        phi = np.arctan2(dy, dx)
        best_eta = np.full(rho.shape, np.nan)
        best_theta = np.full(rho.shape, np.nan)
        best_amp = np.full(rho.shape, -1.0)
        thickness = -math.log(self.body)
        for turn in (-1, 0, 1):
            theta = phi + 2.0 * math.pi * turn
            eta = -np.log(rho / self.spiral.r(theta)) / thickness
            valid = (theta <= self.back) & (theta >= self.end) & (eta >= 0.0) & (eta <= 1.0)
            amp = np.where(valid, self.amplitude(theta), -1.0)
            better = amp > best_amp
            best_eta = np.where(better, eta, best_eta)
            best_theta = np.where(better, theta, best_theta)
            best_amp = np.maximum(best_amp, amp)
        return best_eta, best_theta

    def peak(self, theta, wave_height):
        """
        Highest point of the swell across the body at theta. Clay slopes
        that a loop tool can still ride on (and that do not slump) limit it:
        at most _SWELL_SLOPE x the body width, so the narrow lip stays low
        and the broad back of the wave carries the mass.
        """
        width = self.spiral.r(theta) * (1.0 - self.body)
        return np.minimum(self.swell * wave_height, _SWELL_SLOPE * width) * self.amplitude(theta)

    def height(self, x, y, wave_height):
        """Swell of this wave at (x, y) above the slab."""
        eta, theta = self.depth_in_body(x, y)
        inside = ~np.isnan(eta)
        eta = np.where(inside, eta, 0.0)
        # Across the body: up from the outline, down to the hollow, flat on top.
        up = np.sin(0.5 * math.pi * np.clip(eta / _SWELL_PEAK, 0.0, 1.0)) ** 2
        down = np.cos(0.5 * math.pi * np.clip((eta - _SWELL_PEAK) / (1.0 - _SWELL_PEAK), 0.0, 1.0)) ** 2
        across = np.where(eta < _SWELL_PEAK, up, down)
        return np.where(inside, self.peak(np.where(inside, theta, 0.0), wave_height) * across, 0.0)


class Toolpath(object):
    """
    One stroke of the design, in plan.

    kind       : "outline", "band", "claw" or "snowline"
    points     : (n, 2) array, in carving order
    spacing    : (n,) distance to the neighbouring line, or None (no neighbour)
    tool       : size of the loop tool, x the base tool
    lift       : share of the stroke over which the tool is lifted out at the
                 end (0: the ordinary taper; claws are flicked out)
    generation : 0 for the waves' own lines, 1, 2 ... for claws of claws
    wave       : name of the wave it belongs to
    """

    def __init__(self, kind, points, spacing=None, tool=1.0, lift=0.0, generation=0, wave=""):
        self.kind = kind
        self.points = np.asarray(points, dtype=float)
        self.spacing = None if spacing is None else np.asarray(spacing, dtype=float)
        self.tool = float(tool)
        self.lift = float(lift)
        self.generation = int(generation)
        self.wave = wave

    def length(self):
        return float(np.sum(np.linalg.norm(np.diff(self.points, axis=0), axis=1)))

    def __repr__(self):
        return "Toolpath {} ({}) | {:.1f} long | tool x{:.2f}".format(
            self.kind, self.wave, self.length(), self.tool)


class Composition(object):
    """
    Everything the relief shows, in plan, in carving order.

    width, height : the panel
    waves         : list of Wave
    fuji          : (apex (x, y), base y, half base width)
    toolpaths     : list of Toolpath (outlines, bands, claws by generation, snowline)
    beads         : list of (x, y, size 0..1, (dx, dy) direction of travel) -- the spray
    growth        : the spiral growth b
    """

    def __init__(self, width, height, waves, fuji, toolpaths, beads, growth):
        self.width = width
        self.height = height
        self.waves = waves
        self.fuji = fuji
        self.toolpaths = toolpaths
        self.beads = beads
        self.growth = growth

    def __repr__(self):
        return "Composition {:.0f} x {:.0f} | {} toolpaths | {} spray beads".format(
            self.width, self.height, len(self.toolpaths), len(self.beads))


def _claw(spiral_point, outward, forward, radius, growth, generation, generations,
          step, wave, claws, tips):
    """
    One claw and, recursively, the claws growing out of it.

    The claw leaves the lip turned _CLAW_LEAN from `outward` towards
    `forward` and curls clockwise through _CLAW_SWEEP: a small wave.
    Its own claws grow at _CLAW_FORKS along it, _CLAW_RATIO its size.
    """
    direction = math.cos(_CLAW_LEAN) * outward + math.sin(_CLAW_LEAN) * forward
    spiral = Spiral.through(spiral_point, direction, radius, growth)
    points, thetas = spiral.arc(spiral.angle, spiral.angle - _CLAW_SWEEP, step)
    tool = _CLAW_TOOLS[min(generation, len(_CLAW_TOOLS) - 1)]
    claws.append(Toolpath("claw", points, None, tool, _CLAW_LIFT, generation + 1, wave))
    tips.append((points[-1], generation))
    if generation + 1 >= generations:
        return
    for fork in _CLAW_FORKS:
        theta = spiral.angle - fork * _CLAW_SWEEP
        at = spiral.point(theta)
        out = (at - spiral.eye) / np.linalg.norm(at - spiral.eye)
        _claw(at, out, spiral.tangent(theta), _CLAW_RATIO * radius, growth,
              generation + 1, generations, step, wave, claws, tips)


def _resample(points, step, values=None):
    """Points `step` apart along a polyline (and values interpolated with them)."""
    points = np.asarray(points, dtype=float)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    count = max(2, int(math.ceil(s[-1] / step)) + 1)
    t = np.linspace(0.0, s[-1], count)
    out = np.column_stack([np.interp(t, s, points[:, 0]), np.interp(t, s, points[:, 1])])
    if values is None:
        return out, t, None
    return out, t, np.interp(t, s, values)


def _visible(path, front, width, height):
    """
    The part of a toolpath that is carved: inside the panel margin, and not
    behind a wave that stands in front (the foreground wave hides the back
    of the great wave, as in the print). Clipped at the first hidden point,
    so a stroke keeps its start (the tool enters where the stroke begins).

    front : list of (Wave, outline points) in front of this toolpath's wave

    Returns the clipped Toolpath, or None if too little is left.
    """
    p = path.points
    margin = _MARGIN * height
    keep = (p[:, 0] > margin) & (p[:, 0] < width - margin) & \
        (p[:, 1] > margin) & (p[:, 1] < height - margin)
    clear = _OCCLUSION_CLEAR * width
    for wave, outline in front:
        hidden = ~np.isnan(wave.depth_in_body(p[:, 0], p[:, 1])[0])
        d = np.min(np.hypot(p[:, None, 0] - outline[None, :, 0], p[:, None, 1] - outline[None, :, 1]), axis=1)
        keep &= ~hidden & (d > clear)
    # The longest run of carved points (the start of a stroke may be hidden).
    runs, start = [], None
    for i, k in enumerate(list(keep) + [False]):
        if k and start is None:
            start = i
        elif not k and start is not None:
            runs.append((start, i))
            start = None
    if not runs:
        return None
    a, b = max(runs, key=lambda r: r[1] - r[0])
    if b - a < 2:
        return None
    clipped = Toolpath(path.kind, p[a:b], None if path.spacing is None else path.spacing[a:b],
                       path.tool, path.lift, path.generation, path.wave)
    return clipped if clipped.length() >= _SHORTEST * width else None


def _snowline(fuji, height, step):
    """
    The lower edge of Fuji's snow cap. In the print the snow runs down the
    cone in streaks that end in points: a zigzag across the cone. Each edge
    of the zigzag is its own short stroke, pulled DOWN the mountain from the
    cap: a hand would lift and start again at a sharp corner, not lean into it.

    Returns a list of (n, 2) point arrays.
    """
    (ax, ay), base, half = fuji
    y = base + _FUJI["snowline"] * (ay - base)
    reach = 0.9 * half * (ay - y) / (ay - base)          # half width of the cone there
    teeth = _FUJI["teeth"]
    xs = np.linspace(ax - reach, ax + reach, 2 * teeth + 1)
    ys = np.where(np.arange(len(xs)) % 2 == 1, y - 0.08 * height, y)
    strokes = []
    for k in range(len(xs) - 1):
        a, b = (xs[k], ys[k]), (xs[k + 1], ys[k + 1])
        top, bottom = (a, b) if a[1] > b[1] else (b, a)
        points, _, _ = _resample(np.array([top, bottom]), step)
        strokes.append(points)
    return strokes


def _spray(tips, eye, toolpaths, waves, width, height, drops):
    """
    The trails of drops thrown off the claw tips.

    tips  : (point, generation) of every claw; first-generation claws throw
    eye   : eye of the great wave: drops leave away from it, and forwards
    drops : drops per trail

    A drop is kept only on open clay: inside the panel, not on a wave body,
    clear of every toolpath and of the drops already placed.

    Returns a list of (x, y, size, (dx, dy) direction of travel).
    """
    lines = np.vstack([tp.points for tp in toolpaths])
    gravity = np.array([0.0, -_SPRAY_GRAVITY * width])
    gap, clear = _SPRAY_GAP * width, _SPRAY_CLEAR * width
    placed = []
    for tip, generation in tips:
        if generation != 0:
            continue
        out = (tip - eye) / max(np.linalg.norm(tip - eye), 1e-9)
        velocity = out + np.array([1.0, 0.0])                       # forwards, with the wave
        velocity *= _SPRAY_THROW * width / max(np.linalg.norm(velocity), 1e-9)
        for k in range(1, int(drops) + 1):
            x, y = tip + velocity * k + 0.5 * gravity * k * k
            moving = velocity + gravity * k
            size = _SPRAY_SHRINK ** (k - 1)
            if not (clear < x < width - clear and clear < y < height - clear):
                break
            if any(not np.isnan(w.depth_in_body(np.array([x]), np.array([y]))[0][0]) for w in waves):
                continue
            if np.min(np.hypot(lines[:, 0] - x, lines[:, 1] - y)) < clear:
                continue
            if any(math.hypot(x - p[0], y - p[1]) < gap for p in placed):
                continue
            direction = moving / np.linalg.norm(moving)
            placed.append((float(x), float(y), size, (float(direction[0]), float(direction[1]))))
    return placed


def great_wave(width=30.0, growth=0.52, bands=6, claws=7, generations=2, spray=3):
    """
    The composition of the relief: Hokusai's Great Wave, rebuilt from one
    logarithmic spiral.

    width       : float -- panel width; the height follows the print (x 0.678)
    growth      : float -- spiral growth b (0.306 = golden spiral; 0.52 fits the print)
    bands       : int   -- lines carved inside the great wave (the small wave gets half)
    claws       : int   -- claws along the great wave's lip (the small wave gets half)
    generations : int   -- claws on claws: 1 = no forks, 2 = each claw forks once ...
    spray       : int   -- drops in the trail each first-generation claw throws

    Returns a Composition.
    """
    width = float(width)
    if width <= 0.0:
        raise ValueError("width must be positive.")
    if not 0.2 <= growth <= 1.0:
        raise ValueError("growth must be between 0.2 and 1.0 (0.306 is the golden spiral).")
    generations = max(1, min(int(generations), len(_CLAW_TOOLS)))
    height = PRINT_ASPECT * width
    step = _SAMPLE * width

    waves = [Wave(spec, width, height, growth) for spec in (_BIG_WAVE, _SMALL_WAVE)]
    outlines, band_paths, claw_paths, tips = [], [], [], []
    for wave in waves:
        spec = wave.spec
        spiral = wave.spiral
        b = spiral.growth
        n = max(0, int(round(bands * (1.0 if wave is waves[0] else 0.5))))
        gap = (1.0 - wave.body) / (n + 1)          # scale step between two lines

        # The outline: the spiral itself. Its neighbour is the first band.
        points, thetas = spiral.arc(wave.back, math.radians(spec["outline_end"]), step)
        spacing = gap * spiral.r(thetas) / math.sqrt(1.0 + b * b)
        outlines.append(Toolpath("outline", points, spacing, _OUTLINE_TOOL, 0.0, 0, wave.name))

        # The bands: the same spiral scaled about the eye. Inner bands stop
        # earlier, so the lines end staggered under the crest.
        first, last = (math.radians(a) for a in spec["band_end"])
        for j in range(1, n + 1):
            scale = 1.0 - gap * j
            end = first + (last - first) * (j - 1) / max(1, n - 1)
            points, thetas = spiral.arc(wave.back, end, step, scale)
            spacing = gap * spiral.r(thetas) / math.sqrt(1.0 + b * b)
            band_paths.append(Toolpath("band", points, spacing, 1.0, 0.0, 0, wave.name))

        # The claws: roots evenly along the lip, each one sized to the lip there.
        m = max(0, int(round(claws * spec["claw_share"])))
        g = max(1, int(round(generations * spec["claw_share"])))
        roots = np.radians(np.linspace(spec["claws"][0], spec["claws"][1], m)) if m > 1 else \
            np.radians([0.5 * (spec["claws"][0] + spec["claws"][1])] * m)
        for theta in roots:
            at = spiral.point(theta)
            out = (at - spiral.eye) / np.linalg.norm(at - spiral.eye)
            _claw(at, out, spiral.tangent(theta), _CLAW_SIZE * float(spiral.r(theta)),
                  b, 0, g, step, wave.name, claw_paths, tips)

    # Depth order: each wave is hidden by the waves after it in the list.
    outline_points = {tp.wave: tp.points for tp in outlines}
    def clip(paths):
        kept = []
        for tp in paths:
            rank = [w.name for w in waves].index(tp.wave)
            front = [(w, outline_points[w.name]) for w in waves[rank + 1:]]
            visible = _visible(tp, front, width, height)
            if visible is not None:
                kept.append(visible)
        return kept
    outlines, band_paths, claw_paths = clip(outlines), clip(band_paths), clip(claw_paths)
    claw_paths.sort(key=lambda tp: tp.generation)   # big tool first: fewer tool changes
    apex = (_FUJI["apex"][0] * width, _FUJI["apex"][1] * height)
    fuji = (apex, _FUJI["base"] * height, _FUJI["half_base"] * width)
    snow = [Toolpath("snowline", p, None, _SNOW_TOOL, 0.0, 0, "fuji") for p in _snowline(fuji, height, step)]

    toolpaths = outlines + band_paths + claw_paths + snow

    beads = _spray(tips, waves[0].spiral.eye, toolpaths, waves, width, height, spray)
    return Composition(width, height, waves, fuji, toolpaths, beads, growth)


# ---------------------------------------------------------------------------
# 3. the substrate: a swell of clay under the waves, and Fuji
# ---------------------------------------------------------------------------


class Swell(object):
    """
    The uncarved clay: a slab of `thickness` with the wave bodies and Fuji
    built up on it, as a height field z = height(x, y).

    composition : Composition
    thickness   : the flat slab (sea and sky)
    wave_height : most the wave bodies rise above the slab (see Wave.peak)
    fuji_height : extra height of Fuji
    """

    def __init__(self, composition, thickness=2.0, wave_height=1.5, fuji_height=0.8):
        if thickness <= 0.0:
            raise ValueError("thickness must be positive.")
        self.composition = composition
        self.thickness = float(thickness)
        self.wave_height = max(0.0, float(wave_height))
        self.fuji_height = max(0.0, float(fuji_height))
        self.top = self.thickness + max(self.wave_height, self.fuji_height)

    def _fuji(self, x, y):
        """Fuji: the triangle of the print, raised with sloping flanks."""
        (ax, ay), base, half = self.composition.fuji
        # Distance inside the triangle = the smallest distance to its three edges.
        edges = []
        for (px, py), (qx, qy) in (((ax - half, base), (ax, ay)), ((ax, ay), (ax + half, base)),
                                   ((ax + half, base), (ax - half, base))):
            nx, ny = qy - py, px - qx                # pointing inside (clockwise corners)
            length = math.hypot(nx, ny)
            edges.append(((x - px) * nx + (y - py) * ny) / length)
        inside = np.minimum(np.minimum(edges[0], edges[1]), edges[2])
        ramp = _FUJI_RAMP * self.composition.height
        t = np.clip(inside / ramp, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    def height(self, x, y):
        """z of the uncarved clay surface at (x, y) (numpy arrays or numbers)."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        rise = self.fuji_height * self._fuji(x, y)
        for wave in self.composition.waves:
            rise = np.maximum(rise, wave.height(x, y, self.wave_height))
        return self.thickness + rise

    def normal(self, x, y, eps=0.02):
        """Unit normal of the clay surface at (x, y): (..., 3) array."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        hx = (self.height(x + eps, y) - self.height(x - eps, y)) / (2.0 * eps)
        hy = (self.height(x, y + eps) - self.height(x, y - eps)) / (2.0 * eps)
        n = np.stack([-hx, -hy, np.ones_like(hx)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def __repr__(self):
        return "Swell | slab {:.1f} | wave +{:.1f} | Fuji +{:.1f}".format(
            self.thickness, self.wave_height, self.fuji_height)


def wave_swell(composition, thickness=2.0, wave_height=1.5, fuji_height=0.8):
    """The substrate of the relief (see Swell)."""
    return Swell(composition, thickness, wave_height, fuji_height)


def swell_volume(swell, voxel_size=0.2, headroom=0.0):
    """
    The substrate on a voxel grid, written straight from the height field.

    Distance to the surface z = h(x, y) is estimated as
    (z - h) / sqrt(1 + |grad h|^2), exact for a plane and close for the
    gentle slopes of the swell. The sides of the panel and the bottom are
    planes.

    headroom : room above the highest point for raised clay (rim_headroom)

    Returns (grid, volume).
    """
    c = swell.composition
    top = swell.top + max(0.0, float(headroom)) + voxel_size
    grid = make_grid(rg.BoundingBox(0.0, 0.0, 0.0, c.width, c.height, top), voxel_size)
    nx, ny, nz = grid.shape
    s = grid.voxel_size
    x = grid.centres(0, 0, nx)
    y = grid.centres(1, 0, ny)
    z = grid.centres(2, 0, nz)
    X, Y = np.meshgrid(x, y, indexing="ij")
    h = swell.height(X, Y)
    hx, hy = np.gradient(h, s, s)
    slope = np.sqrt(1.0 + hx * hx + hy * hy)
    surface = (z[None, None, :] - h[:, :, None]) / slope[:, :, None]
    sides = np.maximum(np.maximum(-X, X - c.width), np.maximum(-Y, Y - c.height))
    values = np.maximum(np.maximum(surface, sides[:, :, None]), -z[None, None, :])
    values = np.clip(values, -grid.band, grid.band).astype(np.float32)
    return grid, Volume(grid, values, (0, 0, 0))


# ---------------------------------------------------------------------------
# 4. strokes: the loop tool along every toolpath, standing on the swell
# ---------------------------------------------------------------------------


def plan_curvature(points):
    """Signed curvature of a plan polyline (evenly spaced points), + = turning left."""
    p = np.asarray(points, dtype=float)
    if len(p) < 3:
        return np.zeros(len(p))
    d1 = np.gradient(p, axis=0)
    d2 = np.gradient(d1, axis=0)
    cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    speed = np.maximum(np.linalg.norm(d1, axis=1), 1e-12)
    return cross / speed ** 3


def carve_strokes(
    composition,
    swell,
    half_width=0.3,
    half_depth=0.45,
    taper=1.0,
    roll_gain=30.0,
    lead_angle=20.0,
    min_wall=0.2,
    step=None,
):
    """
    Place the loop tool along every toolpath of the composition.

    half_width, half_depth : the base loop profile; each toolpath scales it
                 (outline 1.25, bands 1, claws 1 / 0.7 / 0.5, snowline 0.7)
    taper      : length over which the tool enters (and leaves) the clay
    roll_gain  : lean into the curl per unit curvature (degrees x length)
    lead_angle : angle of attack (degrees, + = handle trailing)
    min_wall   : thinnest wall to leave between two neighbouring grooves
    step       : distance between TCP planes (default half the tool width)

    At every TCP plane:
      surface   point and normal of the swell (the tool stands on the clay)
      roll      roll_gain x plan curvature, clamped (banks into the curl)
      deepest   as deep as the wall to the neighbouring line allows
      immersion deepest x taper in x lift out (claws are flicked out)

    Returns a list of Stroke, in carving order.
    """
    if half_width <= 0.0 or half_depth <= 0.0:
        raise ValueError("The tool half width and half depth must be positive.")
    strokes = []
    for path in composition.toolpaths:
        w, d = half_width * path.tool, half_depth * path.tool
        points, s, spacing = _resample(path.points, step or 0.5 * w, path.spacing)
        length = s[-1]
        kappa = plan_curvature(points)
        tangents = np.gradient(points, axis=0)
        z = swell.height(points[:, 0], points[:, 1])
        normals = swell.normal(points[:, 0], points[:, 1])
        taper_in = min(taper, 0.3 * length)
        taper_out = max(min(taper, 0.3 * length), path.lift * length)

        frames = []
        for i in range(len(points)):
            n = normals[i]
            # The stroke's direction on the surface (rises and falls with the swell).
            tx, ty = tangents[i]
            tangent = (tx, ty, -(n[0] * tx + n[1] * ty) / n[2])
            if spacing is None:
                deepest = d
            else:
                deepest = immersion_for_chord(w, d, 0.5 * (spacing[i] - min_wall))
            immersion = deepest * taper_in_out(s[i], length, taper_in, taper_out)
            wall = None if spacing is None else spacing[i] - 2.0 * groove_half_width(w, d, immersion)
            roll = roll_angle(0.0, roll_gain, kappa[i])
            frames.append(tcp_frame((points[i, 0], points[i, 1], z[i]), tangent, tuple(n),
                                    w, d, immersion, roll, lead_angle, wall))
        curve = rg.PolylineCurve([rg.Point3d(x, y, h) for (x, y), h in zip(points.tolist(), z.tolist())])
        stroke = Stroke(path.kind, curve, frames, w, d)
        stroke.wave = path.wave
        stroke.generation = path.generation
        strokes.append(stroke)
    return strokes


# ---------------------------------------------------------------------------
# 5. spray: ball impacts
# ---------------------------------------------------------------------------


def spray_strikes(composition, swell, ball_radius=0.5, impact_depth=0.5,
                  impact_angle=30.0, rim_fraction=0.6):
    """
    One ball impact per spray bead.

    ball_radius  : radius of the largest drop (beads are 0.45 .. 1 of it)
    impact_depth : how deep a ball sinks, as a fraction of its radius
    impact_angle : angle from vertical (degrees); the ball travels in the
                   direction the bead is thrown, so the crater is drawn out
                   with the spray, and the displaced clay heaps up ahead
    rim_fraction : part of the displaced clay raised as a rim (0..1)

    Returns a list of Strike.
    """
    if not 0.0 <= impact_depth <= 1.0:
        raise ValueError("impact_depth is a fraction of the ball radius (0..1).")
    if not 0.0 <= impact_angle < 80.0:
        raise ValueError("impact_angle must be between 0 and 80 degrees.")
    if not 0.0 <= rim_fraction <= 1.0:
        raise ValueError("rim_fraction must be between 0 and 1.")
    strikes = []
    for x, y, size, (dx, dy) in composition.beads:
        radius = ball_radius * size
        depth = impact_depth * radius
        top = float(swell.height(x, y))
        travel = depth * math.tan(math.radians(impact_angle))
        displaced = impact_displaced_volume(radius, depth, impact_angle)
        rim = rim_fraction * displaced
        rim_major, rim_minor = rim_section(rim, crater_radius(radius, depth))
        strikes.append(Strike(
            radius=radius, depth=depth, top=top,
            start=(x - dx * travel, y - dy * travel, top + radius),
            end=(x, y, top + radius - depth),
            displaced=displaced, rim=rim,
            rim_centre=(x - 0.5 * dx * travel, y - 0.5 * dy * travel),
            rim_major=rim_major + 0.5 * travel, rim_minor=rim_minor,
        ))
    return strikes


# ---------------------------------------------------------------------------
# 6. display and report
# ---------------------------------------------------------------------------


def _lift(points, swell):
    if swell is None:
        return [rg.Point3d(x, y, 0.0) for x, y in points]
    z = swell.height(points[:, 0], points[:, 1])
    return [rg.Point3d(x, y, h) for (x, y), h in zip(points.tolist(), z.tolist())]


def toolpath_curves(composition, swell=None):
    """The toolpaths as polylines, on the swell (or flat at z = 0). Returns (curves, kinds)."""
    curves = [rg.PolylineCurve(_lift(tp.points, swell)) for tp in composition.toolpaths]
    return curves, [tp.kind for tp in composition.toolpaths]


def guide_curves(composition, turns=1.5):
    """
    The construction, flat at z = 0: each wave's whole spiral (from the back
    to well inside the eye) and its eye -- the drawing for the slides.

    Returns (curves, eyes).
    """
    curves, eyes = [], []
    for wave in composition.waves:
        spiral = wave.spiral
        points, _ = spiral.arc(wave.back, wave.end - turns * math.pi, 0.002 * composition.width)
        curves.append(rg.PolylineCurve([rg.Point3d(x, y, 0.0) for x, y in points.tolist()]))
        eyes.append(rg.Point3d(spiral.eye[0], spiral.eye[1], 0.0))
    return curves, eyes


def bead_points(composition, swell=None):
    """The spray beads as points on the swell (or flat)."""
    points = np.array([[b[0], b[1]] for b in composition.beads]) if composition.beads else np.zeros((0, 2))
    return _lift(points, swell)


def wave_summary(composition):
    """Report of the composition: what is carved, and how much of it."""
    counts = {}
    for tp in composition.toolpaths:
        key = tp.kind if tp.kind != "claw" else "claw gen {}".format(tp.generation)
        counts[key] = counts.get(key, 0) + 1
    total = sum(tp.length() for tp in composition.toolpaths)
    lines = [
        "panel        : {:.1f} x {:.1f} (print ratio)".format(composition.width, composition.height),
        "spiral       : b = {:.3f}  (golden 0.306) -- {} turns from back to lip".format(
            composition.growth,
            "{:.2f}".format((composition.waves[0].back - composition.waves[0].end) / (2 * math.pi))),
        "toolpaths    : " + ", ".join("{} {}".format(v, k) for k, v in counts.items()),
        "carved length: {:.0f}".format(total),
        "spray        : {} beads".format(len(composition.beads)),
    ]
    return "\n".join(lines)
