"""
Isarmuendung -- the mouth of the Isar as a clay relief (Assignment 4).

The tray is a block cut out of the valley where the Isar reaches the Danube,
between Plattling and Deggendorf, like a block diagram in a geography book:
the top is the map, and the rivers run out through the faces of the block, so
every side is a cut through a river, its banks and the floodplain under it.

The map is drawn in seven steps. Each is one rule taken from how the river
works; nothing is random, so the same parameters give the same relief.

1. Danube     The widest channel, across the north of the block from the west
              face to the east face, in one broad bend as it swings south-east
              past Deggendorf.
2. Mouth      A point in the Danube's bed, 80 % of the way along. The Isar
              arrives at an acute angle, pointing downstream, as tributaries do.
3. Isar       Traced upstream from the mouth until it leaves the block, as a
              sine-generated curve (Langbein & Leopold 1966):
              heading = omega * sin(2 pi s / wavelength). Its sharpest bend has
              radius wavelength / (2 pi omega), so the tool's bend limit (on the
              inner bank) fixes the largest omega. omega is largest at the mouth
              (the Danube backs the Isar up and it meanders) and falls upstream
              (the straighter braided reach).
4. Side arm   In the braided reach, on the bank away from the Danube: a narrower
              channel that leaves the Isar and runs back into it around an
              island. The island is a teardrop, widest near its head
              (island_head) with a long tail downstream, as river islands are.
5. Stones     The largest in the angle between Isar and Danube at the mouth,
              one on the island.
6. Floodplain A flood spreads from every groove and stone at the same pace; its
              level every flood_pitch is a high-water line. Field stones go where
              it arrives last, while a ring and a line still fit. A line is cut
              where it would break a rule, so where two floods meet it leaves a seam.
7. Gravel     Point bars on the inside of the sharpest Isar bends and of the side
              arm, from the apex downstream to the next inflection. The coarsest
              pebbles settle first, so they shrink downstream.

The section. A river is a valley, not a scratch: every river is cut in layers.
A layer is a few passes of the loop tool side by side, closer than the tool is
wide, so they merge into one bed; each layer below is two passes narrower and
layer_step deeper. Depth follows the water: the Danube (7 passes, 4 layers),
the Isar (5, 3) and the side arm (3, 2); high-water lines are only engraved
(flood_pressure).
In a bend the deepest water runs along the outside: each layer shifts towards
the outer bank, by a full pitch at the tightest bend the tool allows and less
in gentler ones, so the outside is a steep cut bank and the inside a gentle
point bar. The rivers run run_out past the block, so the tool's taper happens
off the clay and every face shows the full section.

Channels join as water does: the Isar runs into the Danube's bed and the side
arm leaves the Isar and runs back into it. Where a channel runs into the one it
joins, the two are one groove; everywhere else a clay wall of min_wall is kept
between groove edges. Then every hard constraint is checked (clay wall, bend
radius, stones clear of grooves, slab margin). If one fails, the feature at
fault is eased (the arm narrowed, the Isar's meander calmed) and the layout drawn again.

Colour (IsarLayout.colours, used by 10). The top is a map: water blue by depth,
the island green, stones and gravel grey, high-water lines dark. The sides are
a section: strata by depth.

Python + numpy (scipy and scikit-image for steps 6 and 7 and the colours), no
Rhino: used by 01 and 10 in Grasshopper, and run from the command line to write
the files for Rhino (needs matplotlib and rhino3dm):

    python src/cdf/isarmuendung.py

Units are centimetres, as in material_processes_1_relief.
"""

import json
import math
from pathlib import Path

import numpy as np

CONFIG = {
    "panel_size": 30.0,         # side of the square slab, centred at the origin
    "edge_margin": 0.03,        # what stays inside the slab keeps this far in, x panel
    "run_out": 2.0,             # rivers continue this far past the slab (> 06 taper)
    "half_width": 0.5,          # loop tool half width (06: tool_half_width)
    "min_wall": 0.3,            # thinnest clay wall between grooves (06: min_wall)
    "min_bend_radius": 2.67,    # tightest bend radius of any groove centreline
    "danube_heading": [10.0, -40.0],  # its bend, from the west face to the east (degrees)
    "danube_entry": 0.7,        # where it enters the west face, x half the panel
    "mouth": 0.9,               # along the Danube
    "confluence": 65.0,         # angle between Isar and Danube at the mouth (degrees)
    "wavelength": 18.0,         # meander wavelength of the Isar
    "omega_start": 0.15,        # meander angle of the braided reach upstream (radians)
    "omega_end": 1.0,           # ... at the mouth, capped by the bend radius
    "backwater": 0.45,          # reach above the mouth where the Isar meanders, x panel
    "passes": {"danube": 7, "isar": 5, "arm": 3},   # top layer, side by side
    "channel_pitch": 0.5,       # between the passes of a layer (half the tool width: one bed)
    "layer_step": 0.35,         # each layer this much deeper (< tool depth 0.4: no ledge)
    "arm_length": 20.0,         # along the Isar
    "arm_bulge": 5.2,           # arm centre from the Isar centre at the widest point
    "island_head": 0.6,         # the island is widest this far from its tail
    "stone_radius": {"focal": 1.0, "island": 0.6, "field": 0.8, "gravel": 0.5, "least": 0.3},
    "n_bars": 2,                # gravel bars in the sharpest Isar bends
    "impact_depth": 0.6,        # 02: impact_depth, as a fraction of the ball radius
    "impact_reach": 1.52,       # rim outer radius / ball radius at 02's defaults (rim_section)
    "flood_pitch": 1.25,        # between high-water lines; 0 = no floodplain
    "flood_pressure": 0.3,      # high-water lines are engraved: this fraction of the tool depth
    "flood_blur": 0.5,          # rounds the seams where two floods meet
    "flood_min_length": 6.0,    # shorter pieces of high-water line are left out
    "isar_bank": 1.0,           # no high-water line within this of the Isar's edge
}

STEP = 0.25                     # sample spacing along every centreline
FIELD_STEP = 0.1                # grid of the floodplain
MAX_ROUNDS = 30                 # relaxation rounds before giving up
CHANNELS = ("danube", "isar", "arm")
_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. polylines (n x 2 numpy arrays)
# ---------------------------------------------------------------------------


def _integrate(start, headings):
    """Polyline from a start point, stepping STEP along each heading."""
    steps = STEP * np.stack([np.cos(headings), np.sin(headings)], axis=1)
    return np.vstack([start, np.asarray(start) + np.cumsum(steps, axis=0)])


def _arc(points):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


def _resample(points):
    s = _arc(points)
    t = np.linspace(0.0, s[-1], max(2, int(round(s[-1] / STEP)) + 1))
    return np.stack([np.interp(t, s, points[:, 0]), np.interp(t, s, points[:, 1])], axis=1)


def _normals(points):
    """Unit normals to the left of a polyline."""
    t = np.gradient(points, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return np.stack([-t[:, 1], t[:, 0]], axis=1)


def _curvature(points, k=2):
    """Signed curvature (+ = turning left): circumcircle of points i-k, i, i+k."""
    a, b, c = points[:-2 * k], points[k:-k], points[2 * k:]
    cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    sides = (np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - b, axis=1)
             * np.linalg.norm(c - a, axis=1))
    kappa = 2.0 * cross / np.maximum(sides, 1e-12)
    return np.concatenate([np.zeros(k), kappa, np.zeros(k)])


def _distances(points, cloud):
    return np.linalg.norm(points[:, None, :] - cloud[None, :, :], axis=2)


def _longest_run(mask):
    """(i0, i1) of the longest run of True in mask, i1 exclusive; (0, 0) if none."""
    best, start = (0, 0), None
    for i, m in enumerate(np.append(mask, False)):
        if m and start is None:
            start = i
        elif not m and start is not None:
            best = max(best, (start, i), key=lambda r: r[1] - r[0])
            start = None
    return best


def _inside(points, limit, first=False):
    """The longest run of a polyline within limit of the centre, or the run it starts with."""
    inside = np.abs(points).max(axis=1) <= limit
    if first:
        return points[:int(np.argmin(np.append(inside, False)))]
    i0, i1 = _longest_run(inside)
    return points[i0:i1]


def _end_runs(mask):
    """mask with only its leading and trailing runs of True kept."""
    keep = np.zeros(len(mask), bool)
    keep[:int(np.argmin(np.append(mask, False)))] = True
    tail = int(np.argmin(np.append(mask[::-1], False)))
    keep[len(mask) - tail:] = True
    return keep


def _bends(points, min_kappa):
    """Apex of every bend (largest |curvature| between two inflections), sharpest first."""
    kappa = _curvature(points)
    apexes, start = [], 0
    for i in range(1, len(kappa) + 1):
        if i == len(kappa) or np.sign(kappa[i]) != np.sign(kappa[start]):
            j = start + int(np.argmax(np.abs(kappa[start:i])))
            if abs(kappa[j]) >= min_kappa:
                apexes.append(j)
            start = i
    return sorted(apexes, key=lambda j: -abs(kappa[j]))


def _nearest(points, clouds):
    """
    Distance from each point to the nearest groove edge, and which groove that is.
    clouds: [(centreline points, half width)]; returns (distances, cloud indices).
    """
    from scipy.spatial import cKDTree
    dist, which = np.full(len(points), np.inf), np.full(len(points), -1)
    for hw in sorted({h for _, h in clouds}):
        group = [k for k, (_, h) in enumerate(clouds) if h == hw]
        owner = np.concatenate([np.full(len(clouds[k][0]), k) for k in group])
        d, i = cKDTree(np.vstack([clouds[k][0] for k in group])).query(points)
        better = d - hw < dist
        dist[better], which[better] = d[better] - hw, owner[i[better]]
    return dist, which


# ---------------------------------------------------------------------------
# 2. the layout
# ---------------------------------------------------------------------------


class IsarLayout(object):
    """
    Stones and strokes of the Isarmuendung relief, read by components 01, 02, 06 and 10.

    strokes   : [(kind, [(x, y), ...])] in carving order; kind danube / isar / arm / flood
    names     : one per stroke; the passes of one channel share it, e.g. "arm"
    sink      : one per stroke: depth of its layer below the slab top (01 lowers the toolpath)
    joins     : {channel: the channel it runs into}, e.g. {"isar": "danube"}
    impacts   : [(x, y, ball radius)], focal stone first
    stones    : one name per impact, e.g. "island", "bar 1"
    islands   : closed outlines [(x, y), ...] of the land the side arm runs round
    junctions : [(x, y)] where a channel runs into the one it joins
    angle     : mean flow direction of the Isar (radians), for inclined strikes in 02
    params, notes, log, problems, hotspots : parameters, building notes,
                relaxation log, unmet constraints, tightest walls
    """

    def __init__(self, strokes, names, impacts, stones, islands, junctions, angle, params, notes,
                 sink=None, joins=None):
        self.strokes = [(kind, [tuple(map(float, q)) for q in pts]) for kind, pts in strokes]
        self.names = names
        self.sink = list(sink or [0.0] * len(strokes))
        self.joins = dict(joins or {})
        self.impacts = impacts
        self.stones = stones
        self.islands = [[tuple(map(float, q)) for q in outline] for outline in islands]
        self.junctions = junctions
        self.angle = angle
        self.params = params
        self.notes = notes
        self.log, self.problems, self.hotspots, self.radius = [], [], [], None
        self._xy = np.vstack([pts for _, pts in strokes])
        self._owner = np.concatenate([np.full(len(pts), i) for i, (_, pts) in enumerate(strokes)])
        self._arc = np.concatenate([_arc(pts) for _, pts in strokes])
        self._hw = np.concatenate([np.full(len(pts), self.half_width(kind)) for kind, pts in strokes])
        # The passes of one channel share a name: they are one feature and may overlap.
        feature = {name: i for i, name in enumerate(dict.fromkeys(names))}
        self._feature = np.concatenate([np.full(len(pts), feature[n]) for n, (_, pts) in zip(names, strokes)])
        # Points of the same stroke closer along it than this are its own groove.
        self._window = 0.5 * math.pi * (2.0 * params["half_width"] + params["min_wall"])
        # Where a channel runs into the one it joins (the ends of its strokes that
        # come closer to it than a wall), it is the same groove as that one.
        self._joins = np.full(len(self._xy), -1)
        for child, parent in self.joins.items():
            if child not in feature or parent not in feature:
                continue
            into = self._feature == feature[parent]
            for i in np.unique(self._owner[self._feature == feature[child]]):
                rows = np.nonzero(self._owner == i)[0]
                gap = (_distances(self._xy[rows], self._xy[into]) - self._hw[into]).min(axis=1) - self._hw[rows]
                self._joins[rows[_end_runs(gap < params["min_wall"])]] = feature[parent]

    def _one_groove(self, rows):
        """Pairs (rows x all points) that are one groove, so need no wall between them: the
        passes of one channel, a stroke with itself nearby, a channel where it runs into another."""
        f, j = self._feature, self._joins
        same = (f[rows, None] == f) & ((self._owner[rows, None] != self._owner)
                                       | (np.abs(self._arc[rows, None] - self._arc) <= self._window))
        return same | (j[rows, None] == f) | (f[rows, None] == j)

    def pressure(self, kind):
        """How far 06 presses the tool in for strokes of this kind, x the tool depth."""
        return _pressure(self.params, kind)

    def half_width(self, kind):
        """Half width at the clay surface of this kind's groove (one pass)."""
        return _groove(self.params, kind)

    def spacing(self, kind, x, y):
        """
        The groove spacing 06 should assume at a point of a stroke. 06 leaves
        min_wall to a neighbour as wide as the tool, so this is the spacing
        that leaves min_wall to the real edge of the nearest other groove:
        2 (distance - its half width) - min_wall. Points of the same stroke
        count too (a high-water ring faces itself across its gap), unless just along it from here.
        """
        d = np.hypot(self._xy[:, 0] - x, self._xy[:, 1] - y)
        other = ~self._one_groove([int(np.argmin(d))])[0]
        return float((2.0 * (d - self._hw) - self.params["min_wall"])[other].min())

    def colours(self, points, top):
        """
        RGB (n x 3 uint8) of the carved clay at points (n x 3), for the mesh in 10:
        the top as a map, the sides of the block as a section.
        """
        from skimage.measure import points_in_poly

        p = self.params
        points = np.asarray(points, dtype=float)
        xy, depth = points[:, :2], top - points[:, 2]
        rgb = np.tile(_rgb(_STYLE["Floodplain"][2]), (len(points), 1))
        for outline in self.islands:
            rgb[points_in_poly(xy, outline) & (depth < 0.05)] = _rgb(_STYLE["Islands"][2])

        # What carved each point: the nearest groove, if the point lies in it.
        dist, which = _nearest(xy, [(np.array(q), self.half_width(k)) for k, q in self.strokes])
        kind = np.array([k for k, _ in self.strokes])[which]
        carved = (dist <= 0.05) & (depth > 0.03)
        rgb[carved & (kind == "flood")] = _rgb(_STYLE["Floodplain"][1])
        for x, y, r in self.impacts:
            rgb[np.hypot(xy[:, 0] - x, xy[:, 1] - y) <= p["impact_reach"] * r] = _rgb(_STYLE["Impacts"][1])
        water = carved & np.isin(kind, CHANNELS)
        rgb[water] = _ramp(_WATER, depth[water] / (max(self.sink) + p["layer_step"]))

        # The sides of the block: strata by depth.
        side = np.abs(xy).max(axis=1) >= 0.5 * p["panel_size"] - 0.2
        rgb[side] = _ramp(_STRATA, depth[side] / top, steps=True)
        return rgb.astype(np.uint8)

    def __repr__(self):
        counts = {}
        for kind, _ in self.strokes:
            counts[kind] = counts.get(kind, 0) + 1
        return "IsarLayout | {} | {} islands | {} stones | {}".format(
            ", ".join("{} {}".format(n, k) for k, n in counts.items()),
            len(self.islands), len(self.impacts), "FAIL" if self.problems else "PASS")

    def report(self):
        """The validation report (validation.txt, and the report output of 01)."""
        p = self.params
        lines = [repr(self), ""]
        if self.hotspots:
            x, y, c, a, b = self.hotspots[0]
            lines.append("min clearance : {:.2f} cm at ({:.1f}, {:.1f}) between {} and {}  "
                         "(min_wall {:.2f})".format(c, x, y, a, b, p["min_wall"]))
        if self.radius:
            r, x, y, name = self.radius
            lines.append("min bend radius: {:.2f} cm at ({:.1f}, {:.1f}) on {}  "
                         "(min_bend_radius {:.2f})".format(r, x, y, name, p["min_bend_radius"]))
        overlaps = sum(1 for what, _, _, _ in self.problems if what == "overlap")
        lines += [
            "deepest cut   : {:.2f} cm (layers) + the tool".format(max(self.sink)),
            "crossings     : {} (pairs of grooves that touch)".format(overlaps),
            "unmet         : {}".format(len(self.problems)),
        ]
        lines += ["  " + what + ": " + text for what, text, _, _ in self.problems]
        lines += ["", "notes:"] + ["  " + n for n in self.notes or ["-"]]
        lines += ["", "relaxed:"] + ["  " + n for n in self.log or ["-"]]
        lines += ["", "robot reachability is not modelled in this pipeline (01-10)."]
        return "\n".join(lines)


def validate(layout):
    """
    Check every hard constraint; fill layout.problems (worst first),
    layout.hotspots (tightest walls) and layout.radius (sharpest bend).

    A problem is (what, text, (x, y), names of the features involved).
    """
    p = layout.params
    wall, limit = p["min_wall"], _limit(p)
    xy, owner, hw = layout._xy, layout._owner, layout._hw
    found = []

    # Clay wall between groove edges (full width also in the tapers: conservative).
    nearest, clear = np.zeros(len(xy), int), np.zeros(len(xy))
    for rows in (slice(c, c + 1000) for c in range(0, len(xy), 1000)):
        d = _distances(xy[rows], xy) - hw[rows, None] - hw
        d[layout._one_groove(rows)] = np.inf
        nearest[rows] = d.argmin(axis=1)
        clear[rows] = d.min(axis=1)
    pairs = {}
    for i in np.argsort(clear):
        a, b = layout.names[owner[i]], layout.names[owner[nearest[i]]]
        key = tuple(sorted((a, b)))
        if key not in pairs:
            pairs[key] = (float(clear[i]), tuple(xy[i]))
            if not any(np.hypot(*(xy[i] - (hx, hy))) < 3.0 for hx, hy, _, _, _ in layout.hotspots):
                layout.hotspots.append((xy[i][0], xy[i][1], float(clear[i]), a, b))
    layout.hotspots = layout.hotspots[:5]
    for (a, b), (c, at) in pairs.items():
        if c < wall - 1e-6:
            what = "overlap" if c < 0.0 else "clearance"
            found.append((wall - c, what, "{:.2f} cm between {} and {}".format(c, a, b), at, (a, b)))

    # Bend radius (on the slab); the slab margin for all but the rivers, which run through the block.
    for name, (kind, pts) in zip(layout.names, layout.strokes):
        pts = np.array(pts)
        i0, i1 = _longest_run(np.abs(pts).max(axis=1) <= 0.5 * p["panel_size"] + p["half_width"])
        pts = pts[i0:i1]
        kappa = np.abs(_curvature(pts))
        i = int(np.argmax(kappa))
        r = 1.0 / max(kappa[i], 1e-9)
        if layout.radius is None or r < layout.radius[0]:
            layout.radius = (r, pts[i][0], pts[i][1], name)
        if r < p["min_bend_radius"] - 0.01:
            found.append((p["min_bend_radius"] - r, "bend", "radius {:.2f} cm on {}".format(r, name),
                          tuple(pts[i]), (name,)))
        if kind not in ("danube", "isar") and np.abs(pts).max() > limit + 1e-6:
            j = int(np.abs(pts).max(axis=1).argmax())
            found.append((np.abs(pts).max() - limit, "edge", "{} leaves the slab margin".format(name),
                          tuple(pts[j]), (name,)))

    # Stones and their rims clear of every groove and inside the slab.
    for (x, y, r), name in zip(layout.impacts, layout.stones):
        room = _room(layout, (x, y))
        if room < p["impact_reach"] * r - 1e-6:
            found.append((p["impact_reach"] * r - room, "stone",
                          "{} rim {:.2f} cm too close to a groove".format(name, p["impact_reach"] * r - room),
                          (x, y), (name,)))

    layout.problems = [(what, text, at, names) for _, what, text, at, names in sorted(found, reverse=True)]
    return layout.problems


def _pressure(p, kind):
    return p["flood_pressure"] if kind == "flood" else 1.0


def _groove(p, kind):
    """Half width at the clay surface of one pass: an upright loop pressed in by its pressure."""
    return p["half_width"] * math.sqrt(1.0 - (1.0 - _pressure(p, kind)) ** 2)


def _edge(p, kind):
    """From a channel's centreline to its edge: its outer pass and that pass's half width."""
    return 0.5 * (p["passes"].get(kind, 1) - 1) * p["channel_pitch"] + _groove(p, kind)


def _limit(p):
    return 0.5 * p["panel_size"] * (1.0 - 2.0 * p["edge_margin"])


def _room(layout, point):
    """Room for a rim at point: to the nearest groove edge less min_wall, and to the slab edge."""
    p = layout.params
    grooves = (np.hypot(*(layout._xy - point).T) - layout._hw).min() - p["min_wall"]
    return min(grooves, 0.5 * p["panel_size"] - max(abs(point[0]), abs(point[1])))


def _layers(centre, kind, p):
    """
    A channel cut in layers: [(pass, depth below the top)], top layer first.
    Each layer is two passes narrower and layer_step deeper, and shifts towards
    the outer bank of a bend: a full pitch per layer at the tightest bend the
    tool allows (its inner pass at min_bend_radius), in proportion elsewhere.
    """
    from scipy.ndimage import gaussian_filter1d

    n, pitch = p["passes"][kind], p["channel_pitch"]
    tightest = p["min_bend_radius"] + _edge(p, kind) - _groove(p, kind)
    kappa = _curvature(centre)
    kappa[:2], kappa[-2:] = kappa[2], kappa[-3]                        # its ends bend as their neighbours
    # Smoothed over a tool width, so the shift follows the bends, not the sampling.
    shift = gaussian_filter1d(np.clip(kappa * tightest, -1.0, 1.0), 2.0 * p["half_width"] / STEP, mode="nearest")
    outward = -shift[:, None] * _normals(centre)
    out = []
    for level in range((n + 1) // 2):
        layer = centre + outward * level * pitch
        normal = _normals(layer)
        out += [(layer + normal * (j - 0.5 * (n - 2 * level - 1)) * pitch, level * p["layer_step"])
                for j in range(n - 2 * level)]
    return out


# ---------------------------------------------------------------------------
# 3. building and relaxing
# ---------------------------------------------------------------------------


def _plan(p):
    """What the relaxation may ease: the Isar's meander angle and the arm."""
    return {"omega_end": p["omega_end"], "bulge": p["arm_bulge"]}


def _relax(plan, names, p):
    """Ease the worst problem: narrow or drop the arm, else calm the Isar."""
    if "arm" in names and plan["bulge"]:
        plan["bulge"] *= 0.8
        if plan["bulge"] < _edge(p, "isar") + _edge(p, "arm") + 2.0 * p["min_wall"] + 1.0:
            plan["bulge"] = 0.0
            return "arm dropped (its island got too narrow)"
        return "arm narrowed to {:.2f} cm".format(plan["bulge"])
    if any(n in ("isar", "danube") for n in names):
        plan["omega_end"] = 0.85 * plan["omega_used"]
        return "Isar meander angle at the mouth eased to {:.2f} rad".format(plan["omega_end"])
    return None


def _build(p, plan):
    """The layout for one plan: Danube, Isar, side arm, then stones and gravel."""
    half, limit, radius, wall = 0.5 * p["panel_size"], _limit(p), p["min_bend_radius"], p["min_wall"]
    outside = half + p["run_out"]
    edge = {kind: _edge(p, kind) for kind in ("danube", "isar", "arm")}
    notes, junctions, islands = [], [], []

    # 1. Danube: the widest channel, across the north of the block in one broad bend.
    s = np.arange(0.0, 1.5 * p["panel_size"], STEP)
    heading = np.radians(np.interp(s[:-1], [0.0, s[-1]], p["danube_heading"]))
    centre = _inside(_integrate((-outside, half * p["danube_entry"]), heading), outside)

    # 2. Mouth: in the middle of the Danube's bed; the Isar runs into it.
    i = int(p["mouth"] * (len(centre) - 1))
    tangent = centre[i + 1] - centre[i - 1]
    along = math.atan2(tangent[1], tangent[0])
    mouth = centre[i]
    junctions.append(tuple(mouth))

    # 3. Isar, traced upstream from the mouth until it leaves the block: it meets the
    # Danube at the confluence angle, meanders in the backwater reach and calms into
    # the braided reach above. Its inner bank bends tightest: the bend limit holds there.
    k = 2.0 * math.pi / p["wavelength"]
    cap = 0.95 / (k * (radius + edge["isar"] - _groove(p, "isar")))
    plan["omega_used"] = min(plan["omega_end"], cap)
    if plan["omega_end"] > cap:
        notes.append("Isar meander angle capped at {:.2f} rad by the bend radius".format(cap))
    s = np.arange(0.0, 3.0 * p["panel_size"], STEP)
    backwater = p["backwater"] * p["panel_size"]
    omega = plan["omega_used"] + (p["omega_start"] - plan["omega_used"]) * np.clip(s / backwater, 0, 1)
    upstream = along + math.radians(p["confluence"]) + math.pi
    isar = _inside(_integrate(mouth, upstream + omega[:-1] * np.sin(k * (s[:-1] + 0.5 * STEP))), outside, True)
    normal, s_isar = _normals(isar), _arc(isar)
    in_block = s_isar[int(np.argmin(np.append(np.abs(isar).max(axis=1) <= limit, False))) - 1]

    # 4. Side arm in the braided reach, on the bank away from the Danube: a teardrop
    # bulge leaving the Isar's bed and running back into it, around an island.
    length, arm = p["arm_length"], None
    s0 = 0.5 * backwater
    if plan["bulge"] and s0 + length <= in_block - 1.0:
        idx = np.nonzero((s_isar >= s0) & (s_isar <= s0 + length))[0]
        mid = idx[len(idx) // 2]
        side = -np.sign(normal[mid] @ (centre[np.argmin(_distances(isar[mid:mid + 1], centre))] - isar[mid]))
        u = (s_isar[idx] - s0) / length                                  # 0 at the tail, 1 at the head
        bump = side * plan["bulge"] * np.sin(math.pi * u ** (math.log(0.5) / math.log(p["island_head"])))
        path = isar[idx] + normal[idx] * bump[:, None]                   # upstream order
        i0, i1 = _longest_run(_distances(path, isar).min(axis=1) >= edge["isar"] + wall + edge["arm"])
        if i1 - i0 >= 8:
            keep, inward = idx[i0:i1], normal[idx[i0:i1]] * side
            islands.append(np.vstack([path[i0:i1] - inward * edge["arm"],
                                      (isar[keep] + inward * edge["isar"])[::-1]]))
            widest = int(np.argmax(np.abs(bump)))
            arm = (path, isar[idx[widest]] + normal[idx[widest]] * side
                   * 0.5 * (edge["isar"] + abs(bump[widest]) - edge["arm"]))
            junctions += [tuple(path[0]), tuple(path[-1])]
        else:
            notes.append("arm: no room for an island")

    # Strokes in carving order, layer by layer from the top; every channel flows downstream.
    strokes, names, sinks = [], [], []
    channels = [("danube", "danube", centre), ("isar", "isar", isar[::-1])]
    channels += [("arm", "arm", arm[0][::-1])] if arm else []
    for kind, name, line in channels:
        for q, sink in _layers(line, kind, p):
            strokes.append((kind, q))
            names.append(name)
            sinks.append(sink)
    flow = isar[0] - isar[-1]
    joins = {"isar": "danube", "arm": "isar"}
    layout = IsarLayout(strokes, names, [], [], islands, junctions,
                        math.atan2(flow[1], flow[0]), dict(p), notes, sinks, joins)

    # 5. Stones, each as large as its spot allows (rim clear of every groove by min_wall).
    size, reach = p["stone_radius"], p["impact_reach"]

    def fit(point, largest):
        return min(largest, _room(layout, point) / reach)

    def add_stone(name, point, r):
        if r < size["least"]:
            notes.append("{}: no room for a stone".format(name))
            return False
        layout.impacts.append((float(point[0]), float(point[1]), float(r)))
        layout.stones.append(name)
        return True

    # The focal stone sits in the wide angle between the upstream Danube and the Isar:
    # the nearest spot along the bisector with nearly the most room.
    bisector = (isar[1] - isar[0]) / np.linalg.norm(isar[1] - isar[0]) - np.array([math.cos(along), math.sin(along)])
    spots = [mouth + t * bisector / np.linalg.norm(bisector) for t in np.arange(0.0, 8.0, 0.1)]
    sizes = np.array([fit(q, size["focal"]) for q in spots])
    best = int(np.argmax(sizes >= 0.9 * sizes.max()))
    add_stone("focal", spots[best], sizes[best])
    if arm:
        add_stone("island", arm[1], fit(arm[1], size["island"]))

    # 7. Gravel bars on the inside of bends, from the apex downstream to the next
    # inflection, rims touching; the pebbles shrink downstream (coarse gravel settles first).
    def bar(name, line, j, bank_edge):
        line_kappa, line_normal, line_s = _curvature(line), _normals(line), _arc(line)
        bank = np.sign(line_kappa[j])
        end = j
        while end > 0 and np.sign(line_kappa[end - 1]) == bank:
            end -= 1
        span, count = max(line_s[j] - line_s[end], 1e-9), 0
        for i in range(j, end - 1, -1):                                  # downstream
            r = size["gravel"] - (size["gravel"] - size["least"]) * (line_s[j] - line_s[i]) / span
            point = line[i] + line_normal[i] * bank * (bank_edge + wall + reach * r)
            touching = any(np.hypot(point[0] - x, point[1] - y) < reach * (q + r) for x, y, q in layout.impacts)
            if not touching and fit(point, r) >= r - 1e-6:
                layout.impacts.append((float(point[0]), float(point[1]), float(r)))
                count += 1
                layout.stones.append("{}/{}".format(name, count))

    bends = _bends(isar, 0.25 / radius)
    in_reach = [j for j in bends if 4.0 < s_isar[j] < in_block]
    for n_bar, j in enumerate(in_reach[:int(p["n_bars"])]):
        bar("bar {}".format(n_bar + 1), isar, j, edge["isar"])
    if arm:
        bar("arm bar", arm[0], int(np.argmax(np.abs(_curvature(arm[0])))), edge["arm"])
    return layout


def _floodplain(layout):
    """
    The layout with stones out on the floodplain and its high-water lines.

    The flood reaches a point after its distance to the nearest groove edge
    (the Isar's edge pushed out by its bank), or to the first ring around a
    stone (clear of the rim by min_wall, no tighter than min_bend_radius).
    Field stones go where it arrives last, while there is room for a first
    ring and one line beyond it; the lines are its levels, every flood_pitch.
    A line is kept only where it keeps min_wall to the edge of everything
    carved before it, stays outside rims, islands and the slab margin, and
    bends no tighter than min_bend_radius: the constraints cut the seams,
    inner lines first.
    """
    from scipy.ndimage import binary_dilation, gaussian_filter, gaussian_filter1d
    from skimage.draw import polygon2mask
    from skimage.measure import find_contours

    p = layout.params
    wall, pitch, limit, hw = p["min_wall"], p["flood_pitch"], _limit(p), layout.half_width("flood")
    first, gap = wall + hw, 2.0 * hw + wall          # first line from an edge; between two lines
    axis = np.arange(-limit, limit + FIELD_STEP / 2, FIELD_STEP)
    X, Y = np.meshgrid(axis, axis, indexing="ij")
    cells = np.stack([X.ravel(), Y.ravel()], axis=1)
    land = np.ones(X.shape, bool)
    for outline in layout.islands:
        land &= ~polygon2mask(X.shape, (np.array(outline) + limit) / FIELD_STEP)
    taken = [(np.array(q), layout.half_width(k) + (p["isar_bank"] if k == "isar" else 0.0))
             for k, q in layout.strokes]
    water = _nearest(cells, taken)[0].reshape(X.shape)

    def ring(r):                                    # radius of the first ring around a stone
        return max(p["impact_reach"] * r + wall + hw, 1.05 * p["min_bend_radius"])

    def arrival(impacts):
        f = water
        for x, y, r in impacts:
            f = np.minimum(f, np.hypot(X - x, Y - y) - ring(r) + first)
        return f

    # Field stones where the flood arrives last, while a ring and a line fit.
    impacts, stones = list(layout.impacts), list(layout.stones)
    edge = limit - np.maximum(np.abs(X), np.abs(Y))
    r = p["stone_radius"]["field"]
    while True:
        f = np.where(land, np.minimum(arrival(impacts), edge), -np.inf)
        i = np.unravel_index(np.argmax(f), f.shape)
        if f[i] < ring(r) + pitch:
            break
        impacts.append((float(X[i]), float(Y[i]), float(r)))
        stones.append("field {}".format(len(impacts) - len(layout.impacts)))

    # 6. High-water lines: levels of the arrival time, inner levels first. The blur
    # only rounds the seams where two floods meet (it never raises the time), so
    # each line keeps its exact distance to the water it follows.
    f = arrival(impacts)
    f = np.minimum(f, gaussian_filter(f, p["flood_blur"] / FIELD_STEP))
    rims = [(x, y, p["impact_reach"] * r + wall + hw) for x, y, r in impacts]
    flow = np.array([math.cos(layout.angle), math.sin(layout.angle)])
    neck, spread = int(round(pitch / STEP)), int(math.ceil(0.5 * gap / STEP))
    lines = []
    for level in np.arange(first + 0.05, f[land].max(), pitch):     # + grid tolerance
        for c in sorted(find_contours(f, level, mask=land), key=len, reverse=True):
            pts = _resample(axis[0] + c * FIELD_STEP)
            closed = np.hypot(*(pts[0] - pts[-1])) < STEP
            pts = gaussian_filter1d(pts[:-1] if closed else pts, 2.0, axis=0, mode="wrap" if closed else "nearest")
            if closed:           # opened downstream by one line spacing, where the hand lifts off
                pts = np.roll(pts, neck // 2 - int(np.argmax(pts @ flow)), axis=0)[neck:]
            if len(pts) * STEP < p["flood_min_length"]:
                continue
            s = _arc(pts)
            d = _distances(pts, pts)
            d[np.abs(s[:, None] - s) <= layout._window] = np.inf
            ok = (_nearest(pts, taken)[0] >= first) & (d.min(axis=1) >= gap)
            ok &= (np.abs(pts).max(axis=1) <= limit) & (np.abs(_curvature(pts)) <= 1.0 / p["min_bend_radius"])
            for x, y, reach in rims:
                ok &= np.hypot(pts[:, 0] - x, pts[:, 1] - y) >= reach
            # Cut at least a groove width, so pieces of one line keep the wall between them.
            ok &= ~binary_dilation(~ok, iterations=spread)
            edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
            for i0, i1 in zip(edges[::2], edges[1::2]):
                if s[i1 - 1] - s[i0] >= p["flood_min_length"]:
                    lines.append(pts[i0:i1])
                    taken.append((pts[i0:i1], hw))

    layout.notes.append("floodplain: {} high-water lines, {:.0f} cm, {} field stones; {} pebbles in bars".format(
        len(lines), sum(_arc(q)[-1] for q in lines), len(impacts) - len(layout.impacts),
        sum(1 for n in stones if "bar" in n)))
    return IsarLayout(layout.strokes + [("flood", q) for q in lines],
                      layout.names + ["flood {}".format(k + 1) for k in range(len(lines))],
                      impacts, stones, layout.islands, layout.junctions, layout.angle, p, layout.notes,
                      layout.sink + [0.0] * len(lines), layout.joins)


def isarmuendung_layout(**params):
    """
    The Isarmuendung layout: drawn, checked, and relaxed until it
    meets every hard constraint (or MAX_ROUNDS is reached; see .problems).

    params : any key of CONFIG; None keeps the default (unwired Grasshopper inputs).
    """
    p = dict(CONFIG)
    p.update({k: v for k, v in params.items() if v is not None})
    plan = _plan(p)
    log = []
    for round_ in range(1, MAX_ROUNDS + 1):
        layout = _build(p, plan)
        if not validate(layout):
            break
        what, text, _, names = layout.problems[0]
        action = _relax(plan, names, p)
        if action is None:
            break
        log.append("round {}: {} {} -> {}".format(round_, what, text, action))
    if p["flood_pitch"]:
        layout = _floodplain(layout)
        validate(layout)
    layout.log = log
    return layout


# ---------------------------------------------------------------------------
# 4. colours, and the files for Rhino / Grasshopper (command line only)
# ---------------------------------------------------------------------------

_STYLE = {                       # layer: (strokes of this kind, map colour, mesh colour)
    "Slab_Boundary": (None, "#191919", None),
    "Danube": ("danube", "#1f3f73", None),
    "Isar_Main": ("isar", "#2f6fb0", None),
    "Isar_SideArms": ("arm", "#5d9fd0", None),
    "Floodplain": ("flood", "#8f6c46", "#dcb98c"),    # mesh: the floodplain clay
    "Islands": (None, "#6f8a4e", "#7c9a58"),
    "Impacts": (None, "#8f8f88", None),
    "Rims": (None, "#9c9c9c", None),
    "Junctions": (None, "#6a4ce2", None),
    "Validation_Errors": (None, "#ec4647", None),
}
_WATER = [(0.0, "#d8c39a"), (0.1, "#a7cde3"), (1.0, "#1f3f73")]     # bank sand -> shallow -> deep
_STRATA = [(0.0, "#5f4a33"), (0.07, "#b08a5c"), (0.35, "#d6bd8e"),  # topsoil, loam, sand,
           (0.55, "#9e9a8f"), (0.75, "#7b5b41")]                    # gravel, clay (from the top down)


def _rgb(colour):
    return np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)


def _ramp(stops, t, steps=False):
    """Colours along a ramp [(t, colour)] at t (0..1): blended, or in bands (steps)."""
    t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
    at = np.array([a for a, _ in stops])
    colours = np.array([_rgb(c) for _, c in stops])
    if steps:
        return colours[np.searchsorted(at, t, side="right") - 1]
    return np.stack([np.interp(t, at, colours[:, c]) for c in range(3)], axis=1)


def write_outputs(layout, folder):
    """layout.3dm (mm), layout.json (cm), preview.png and validation.txt in folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "validation.txt").write_text(layout.report(), encoding="utf-8")
    (folder / "layout.json").write_text(json.dumps(_as_json(layout), indent=1), encoding="utf-8")
    _write_3dm(layout, folder / "layout.3dm")
    _write_png(layout, folder / "preview.png")


def _as_json(layout):
    p = layout.params
    def pts(points):
        return [[round(x, 4), round(y, 4)] for x, y in points]
    return {
        "units": "cm", "params": p,
        "curves": [{"name": n, "type": kind, "depth": sink, "closed": False, "points": pts(q)}
                   for n, (kind, q), sink in zip(layout.names, layout.strokes, layout.sink)]
                  + [{"name": "island {}".format(i + 1), "type": "island", "closed": True, "points": pts(q)}
                     for i, q in enumerate(layout.islands)],
        "impacts": [{"name": n, "x": x, "y": y, "radius": r, "depth": p["impact_depth"] * r}
                    for n, (x, y, r) in zip(layout.stones, layout.impacts)],
        "junctions": pts(layout.junctions),
        "validation": {"passed": not layout.problems,
                       "problems": [text for _, text, _, _ in layout.problems],
                       "relaxed": layout.log},
    }


def _write_3dm(layout, path, scale=10.0):
    """NURBS curves (degree 3 on every second sample) in millimetres, one layer each, at their depth."""
    import rhino3dm as r3

    model = r3.File3dm()
    model.Settings.ModelUnitSystem = r3.UnitSystem.Millimeters
    index = {name: model.Layers.AddLayer(name, tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) + (255,))
             for name, (_, c, _) in _STYLE.items()}

    def attributes(layer):
        a = r3.ObjectAttributes()
        a.LayerIndex = index[layer]
        return a

    def point(x, y, z=0.0):
        return r3.Point3d(scale * x, scale * y, -scale * z)

    def curve(points, closed=False, z=0.0):
        cps = [point(x, y, z) for x, y in points[::2]]
        if closed:
            return r3.NurbsCurve.Create(True, 3, cps)
        cps[-1] = point(*points[-1], z)
        return r3.Curve.CreateControlPointCurve(cps, 3)

    half = 0.5 * layout.params["panel_size"]
    corners = [point(sx * half, sy * half) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
    model.Objects.AddPolyline(corners, attributes("Slab_Boundary"))
    for layer, (kind, _, _) in _STYLE.items():
        for (k, pts), sink in zip(layout.strokes, layout.sink):
            if k == kind:
                model.Objects.AddCurve(curve(pts, z=sink), attributes(layer))
    for outline in layout.islands:
        model.Objects.AddCurve(curve(outline, closed=True), attributes("Islands"))
    d = layout.params["impact_depth"]
    for x, y, r in layout.impacts:
        crater = r * math.sqrt(d * (2.0 - d))
        model.Objects.AddCircle(r3.Circle(point(x, y), scale * crater), attributes("Impacts"))
        model.Objects.AddPoint(point(x, y), attributes("Impacts"))
        model.Objects.AddCircle(r3.Circle(point(x, y), scale * layout.params["impact_reach"] * r),
                                attributes("Rims"))
    for x, y in layout.junctions:
        model.Objects.AddPoint(point(x, y), attributes("Junctions"))
    for _, _, (x, y), _ in layout.problems:
        model.Objects.AddPoint(point(x, y), attributes("Validation_Errors"))
    model.Write(str(path), 8)


def _write_png(layout, path):
    """Top view: grooves at their true width (top layer), islands, stones with their rims, tightest walls."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle

    p = layout.params
    half, span = 0.5 * p["panel_size"], p["panel_size"] + 2.0
    fig = plt.figure(figsize=(10.6, 7.8), dpi=150)
    ax = fig.add_axes([0.01, 0.01, 0.98 * 7.8 / 10.6, 0.98])
    ax.set_xlim(-0.5 * span, 0.5 * span)
    ax.set_ylim(-0.5 * span, 0.5 * span)
    ax.set_axis_off()
    points = 0.98 * 7.8 * 72.0 / span                                # points per cm

    ax.add_patch(Rectangle((-half, -half), 2 * half, 2 * half, facecolor="#f3ebe0", edgecolor="#191919", lw=0.8))
    for outline in layout.islands:
        ax.add_patch(Polygon(outline, closed=True, facecolor=_STYLE["Islands"][2], edgecolor="none", alpha=0.6))
    labels = {"isar": "Isar", "arm": "side arm", "danube": "Danube", "flood": "high-water lines"}
    frame = Rectangle((-half, -half), 2 * half, 2 * half, transform=ax.transData)
    for layer, (kind, colour, _) in _STYLE.items():
        runs = [np.array(q) for (k, q), sink in zip(layout.strokes, layout.sink) if k == kind and sink == 0.0]
        groove = 2.0 * layout.half_width(kind) * points if kind else 0
        for q in runs:
            line, = ax.plot(q[:, 0], q[:, 1], color=colour, lw=groove, solid_capstyle="butt")
            line.set_clip_path(frame)
        if runs:
            ax.plot([], [], color=colour, lw=6, label=labels[kind])
    d = p["impact_depth"]
    for (x, y, r), name in zip(layout.impacts, layout.stones):
        ax.add_patch(Circle((x, y), p["impact_reach"] * r, facecolor="none", edgecolor="#666666",
                            lw=0.8, ls=(0, (3, 2))))
        ax.add_patch(Circle((x, y), r * math.sqrt(d * (2.0 - d)), facecolor="#191919", edgecolor="none"))
    for x, y in layout.junctions:
        ax.plot(x, y, marker="o", ms=4, mfc="white", mec="#191919", mew=0.8, ls="none")
    for rank, (x, y, c, _, _) in enumerate(layout.hotspots):
        ax.plot(x, y, marker="o", ms=14, mfc="none", mec="#191919", mew=1.2, ls="none")
        ax.annotate("{:.2f}".format(c), (x, y), xytext=(9, 9), textcoords="offset points",
                    fontsize=9, color="#191919")
    for _, _, (x, y), _ in layout.problems:
        ax.plot(x, y, marker="x", ms=10, mec="#191919", mew=1.6, ls="none")

    ax.plot([], [], marker="o", ms=7, mfc="#191919", mec="none", ls="none", label="stone (crater)")
    ax.plot([], [], marker="o", ms=14, mfc="none", mec="#191919", ls="none", label="tightest walls (cm)")
    ax.add_patch(Polygon([[0, 0]], facecolor=_STYLE["Islands"][2], label="island"))
    ax.legend(loc="upper left", bbox_to_anchor=(0.745, 0.80), bbox_transform=fig.transFigure,
              fontsize=9, frameon=False, handlelength=1.8, labelspacing=0.9)
    status = "PASS" if not layout.problems else "{} unmet".format(len(layout.problems))
    r = layout.radius[0] if layout.radius else float("nan")
    c = layout.hotspots[0][2] if layout.hotspots else float("nan")
    fig.text(0.75, 0.95, "Isarmündung", fontsize=15, color="#191919")
    fig.text(0.75, 0.915, status, fontsize=10, color="#666666")
    fig.text(0.75, 0.83, "min wall {:.2f} cm (≥ {:.2f})\nmin bend radius {:.2f} cm (≥ {:.2f})\n"
             "{} relaxations".format(c, p["min_wall"], r, p["min_bend_radius"], len(layout.log)),
             fontsize=9, color="#666666", linespacing=1.6)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Write the Isarmuendung layout files to <out>.")
    parser.add_argument("--out", default=str(_ROOT / "output" / "isarmuendung"))
    result = isarmuendung_layout()
    write_outputs(result, parser.parse_args().out)
    print(result)
