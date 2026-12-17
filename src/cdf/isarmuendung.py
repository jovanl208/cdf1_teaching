"""
Isarmuendung -- the mouth of the Isar as a clay relief layout (Assignment 4).

Between Plattling and Deggendorf the Isar reaches the Danube through floodplain
forest: fairly straight upstream, meandering harder towards the mouth where the
Danube backs it up, splitting into side arms around islands, leaving cut-off
loops (Altwasser) behind and gravel banks wherever the water slows down.

The layout is drawn in eight steps. Each step is one rule taken from how the
river works; nothing is random, so the same parameters give the same relief.

1. Danube     Three parallel grooves along the north edge, in a gentle arc
              turning to the south-east, as the Danube does past Deggendorf.
2. Mouth      A point on the Danube, 80 % of the way along. The Isar arrives
              at 45 degrees, pointing downstream, as tributaries do.
3. Isar       Traced upstream from the mouth as a sine-generated curve
              (Langbein & Leopold 1966): heading = omega * sin(2 pi s / wavelength).
              Its sharpest bend has radius wavelength / (2 pi omega), so the
              tool's bend limit fixes the largest omega. omega is largest at
              the mouth (the Danube backs the Isar up and it meanders) and
              falls to 0.15 rad upstream (the straighter braided reach).
4. Side arms  One on each bank of the braided reach: a half sine wave leaving
              the Isar and rejoining it, around an island.
5. Altwasser  The same sine-generated curve at cut-off (omega 2.2 rad): one
              loop whose neck has nearly closed. Each goes on the outside of
              the sharpest bend of the Isar where it fits, which is where a real
              meander gets cut off.
6. Stones     The largest in the angle between Isar and Danube at the mouth,
              one on each island, one on the inside of each of the two sharpest
              bends (point bars, where gravel settles).
7. Floodplain A flood spreads from every groove and stone at the same pace;
              its level every 1.5 cm is a high-water line (the contours of the
              distance to the water). A line is cut where it would break a
              rule, so where two floods meet it leaves a seam.
8. Gravel     Largest empty circle first: a pebble goes where most room is
              left, as large as that room allows, until no room is left. So
              gravel fills the seams and the strips too narrow for a line.

Grooves never merge: the Isar and its arms stop one clay wall short of the
groove they join, and the stroke taper fades them in. Then every hard
constraint is checked (clay wall between grooves, bend radius, stones clear of
grooves, slab margin). If one fails, the feature at fault is eased (an
Altwasser dropped, an arm narrowed, the Isar's meander calmed) and the layout
drawn again.

Python + numpy (scipy and scikit-image for steps 7 and 8), no Rhino: used by
01_relief_layout in Grasshopper, and run from the command line to write the
files for Rhino (needs matplotlib and rhino3dm):

    python src/cdf/isarmuendung.py

Units are centimetres, as in material_processes_1_relief.
"""

import json
import math
from pathlib import Path

import numpy as np

CONFIG = {
    "panel_size": 30.0,         # side of the square slab, centred at the origin
    "edge_margin": 0.03,        # strokes stay this far inside, x panel (_RELIEF_EDGE_MARGIN)
    "half_width": 0.5,          # loop tool half width (06: tool_half_width)
    "min_wall": 0.3,            # thinnest clay wall between grooves (06: min_wall)
    "min_bend_radius": 2.67,    # tightest bend: the smallest ring of the Zen relief
    "danube_heading": [-5.0, -15.0],  # its arc, from the west edge to the east (degrees)
    "danube_entry": 0.78,       # where it enters the west edge, x half the panel
    "mouth": 0.8,               # along the nearest Danube groove
    "wavelength": 16.0,         # meander wavelength of the Isar
    "omega_start": 0.15,        # meander angle of the braided reach upstream (radians)
    "omega_end": 1.0,           # ... at the mouth, capped by the bend radius
    "backwater": 0.45,          # reach above the mouth where the Isar meanders, x panel
    "confluence": 45.0,         # angle between Isar and Danube at the mouth (degrees)
    "n_arms": 2,                # side arms, alternating banks; each wraps one island
    "first_bank": 1,            # bank of the first arm: 1 = left going upstream
    "arm_length": 12.5,         # along the Isar
    "arm_bulge": 3.2,           # widest point of its island: bend radius l^2 / (pi^2 b) = 4.9,
                                # twice the limit, as the Isar's own bends add to the arm's
    "n_oxbows": 2,              # Altwasser loops (1..3)
    "oxbow_omega": 2.2,         # meander angle at cut-off (radians)
    "neck_gap": 1.5,            # open neck of an Altwasser (_RELIEF_RING_GAP x line spacing)
    "danube_grooves": 3,
    "danube_width": 3.0,        # between the outer Danube centrelines
    "focal_radius": 1.0,        # ball radius of the stone at the mouth
    "stone_radius": 0.6,        # ... of the stones on islands and point bars
    "min_stone_radius": 0.3,    # smaller stones are left out
    "n_bars": 2,                # stones on point bars
    "impact_depth": 0.6,        # 02: impact_depth, as a fraction of the ball radius
    "impact_reach": 1.52,       # rim outer radius / ball radius at 02's defaults (rim_section)
    "flood_pitch": 1.5,         # between high-water lines (01: line_spacing); 0 = no floodplain
    "flood_blur": 0.5,          # rounds the seams where two floods meet
    "flood_min_length": 3.0,    # shorter pieces of high-water line are left out
    "n_field_stones": 3,        # stones out on the floodplain
    "field_stone_radius": 0.8,
    "n_gravel": 150,            # most pebbles in the gravel banks
    "gravel_radius": 0.5,       # largest pebble
}

STEP = 0.25                     # sample spacing along every centreline
FIELD_STEP = 0.1                # grid of the floodplain
MAX_ROUNDS = 30                 # relaxation rounds before giving up
_ROOT = Path(__file__).resolve().parents[2]
_GUIDE = _ROOT / "data" / "isar_centerline.csv"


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
    """The longest run of a polyline inside the slab margin, or the run it starts with."""
    inside = np.abs(points).max(axis=1) <= limit
    if first:
        return points[:int(np.argmin(np.append(inside, False)))]
    i0, i1 = _longest_run(inside)
    return points[i0:i1]


def _fit_between(points, a, b):
    """Turn, scale and move a polyline so it runs from a to b."""
    p = points[:, 0] + 1j * points[:, 1]
    za, zb = complex(*a), complex(*b)
    q = za + (p - p[0]) * (zb - za) / (p[-1] - p[0])
    return np.stack([q.real, q.imag], axis=1)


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
    return sorted(apexes, key=lambda j: -abs(kappa[j])), kappa


def _oxbow(omega, radius, neck):
    """
    One cut-off loop: a sine-generated bend at large omega, with its neck at
    the origin and its apex towards +y. The wavelength is the shortest whose
    sharpest bend still has the given radius.
    """
    k = 0.98 / (omega * radius)
    s = np.arange(-math.pi / k, math.pi / k + STEP / 2, STEP)
    loop = _integrate((0.0, 0.0), omega * np.sin(k * s[:-1] + 0.5 * k * STEP))
    mid = len(loop) // 2
    # Past the widest point the two branches close in: open the loop where they
    # are nearest, or just before they come closer than the neck gap.
    ends = np.linalg.norm(loop[mid:] - loop[mid::-1][:len(loop) - mid], axis=1)
    top = int(np.argmax(np.diff(ends) < 0))
    below = np.nonzero(ends[top:] < neck)[0]
    reach = top + (int(below[0]) - 1 if len(below) else int(np.argmin(ends[top:])))
    loop = loop[mid - reach:mid + reach + 1]
    centre = 0.5 * (loop[0] + loop[-1])
    up = loop[len(loop) // 2] - centre
    turn = complex(up[1], up[0]) / abs(complex(*up))      # rotates `up` onto +y
    z = (loop[:, 0] - centre[0] + 1j * (loop[:, 1] - centre[1])) * turn
    return np.stack([z.real, z.imag], axis=1)


# ---------------------------------------------------------------------------
# 2. the layout
# ---------------------------------------------------------------------------


class IsarLayout(object):
    """
    Stones and strokes of the Isarmuendung relief, read by 02 and 06 like a Layout.

    strokes   : [(kind, [(x, y), ...])] in carving order; kind isar / arm / oxbow / danube / flood
    names     : one per stroke, e.g. "arm 2"
    impacts   : [(x, y, ball radius)], focal stone first
    stones    : one name per impact, e.g. "island 1", "gravel 12"
    islands   : closed outlines [(x, y), ...] of the uncarved land between the arms
    junctions : [(x, y)] where a stroke stops short of the groove it joins
    angle     : mean flow direction of the Isar (radians), for inclined strikes in 02
    params, notes, log, problems, hotspots : parameters, building notes,
                relaxation log, unmet constraints, tightest walls
    """

    def __init__(self, strokes, names, impacts, stones, islands, junctions, angle, params, notes):
        self.strokes = [(kind, [tuple(map(float, q)) for q in pts]) for kind, pts in strokes]
        self.names = names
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
        # Points of the same stroke closer along it than this are its own groove.
        self._window = 0.5 * math.pi * (2.0 * params["half_width"] + params["min_wall"])

    def spacing(self, kind, x, y):
        """
        Distance from a point of a stroke to the nearest other groove centreline;
        06 presses the tool in as far as this leaves min_wall. Points of the same
        stroke count too (an Altwasser faces itself), unless they are just
        along the stroke from here.
        """
        d = np.hypot(self._xy[:, 0] - x, self._xy[:, 1] - y)
        i = int(np.argmin(d))
        other = (self._owner != self._owner[i]) | (np.abs(self._arc - self._arc[i]) > self._window)
        return float(d[other].min())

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
    w, wall, limit = p["half_width"], p["min_wall"], _limit(p)
    xy, owner, arc = layout._xy, layout._owner, layout._arc
    found = []

    # Clay wall between grooves (full groove width: conservative near the tapers).
    nearest, clear = np.zeros(len(xy), int), np.zeros(len(xy))
    for rows in (slice(c, c + 1000) for c in range(0, len(xy), 1000)):
        d = _distances(xy[rows], xy)
        d[(owner[rows, None] == owner) & (np.abs(arc[rows, None] - arc) <= layout._window)] = np.inf
        nearest[rows] = d.argmin(axis=1)
        clear[rows] = d.min(axis=1) - 2.0 * w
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

    # Bend radius.
    for name, (_, pts) in zip(layout.names, layout.strokes):
        pts = np.array(pts)
        kappa = np.abs(_curvature(pts))
        i = int(np.argmax(kappa))
        r = 1.0 / max(kappa[i], 1e-9)
        if layout.radius is None or r < layout.radius[0]:
            layout.radius = (r, pts[i][0], pts[i][1], name)
        if r < p["min_bend_radius"] - 0.01:
            found.append((p["min_bend_radius"] - r, "bend", "radius {:.2f} cm on {}".format(r, name),
                          tuple(pts[i]), (name,)))
        if np.abs(pts).max() > limit + 1e-6:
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


def _limit(p):
    return 0.5 * p["panel_size"] * (1.0 - 2.0 * p["edge_margin"])


def _room(layout, point):
    """Room for a rim at point: to the nearest groove edge less min_wall, and to the slab edge."""
    p = layout.params
    grooves = np.hypot(*(layout._xy - point).T).min() - p["half_width"] - p["min_wall"]
    return min(grooves, 0.5 * p["panel_size"] - max(abs(point[0]), abs(point[1])))


# ---------------------------------------------------------------------------
# 3. building and relaxing
# ---------------------------------------------------------------------------


def _plan(p):
    """What the relaxation may ease: the Isar's meander angle, the arms, the Altwasser."""
    return {"omega_end": p["omega_end"],
            "arms": {"arm {}".format(k + 1): {"bulge": p["arm_bulge"]} for k in range(int(p["n_arms"]))},
            "oxbows": ["oxbow {}".format(k + 1) for k in range(int(p["n_oxbows"]))]}


def _relax(plan, names, p):
    """Ease the worst problem: drop an Altwasser, narrow or drop an arm, calm the Isar."""
    for name in names:
        if name in plan["oxbows"]:
            plan["oxbows"].remove(name)
            return "{} dropped".format(name)
    for name in names:
        if name in plan["arms"]:
            arm = plan["arms"][name]
            arm["bulge"] *= 0.8
            if arm["bulge"] < 2.0 * (2.0 * p["half_width"] + p["min_wall"]):
                del plan["arms"][name]
                return "{} dropped (its island got too narrow)".format(name)
            return "{} narrowed to {:.2f} cm".format(name, arm["bulge"])
    if any(n == "isar" or n.startswith("danube") for n in names):
        plan["omega_end"] = 0.85 * plan["omega_used"]
        return "Isar meander angle at the mouth eased to {:.2f} rad".format(plan["omega_end"])
    return None


def _build(p, plan):
    """The layout for one plan: Danube, Isar, side arms, Altwasser, then stones."""
    half, limit, radius = 0.5 * p["panel_size"], _limit(p), p["min_bend_radius"]
    w, gap = p["half_width"], 2.0 * p["half_width"] + p["min_wall"]
    notes, strokes, names, junctions = [], [], [], []

    # 1. Danube: parallel grooves along the north edge, an arc turning to the south-east.
    s = np.arange(0.0, 1.3 * p["panel_size"], STEP)
    heading = np.radians(np.interp(s[:-1], [0.0, s[-1]], p["danube_heading"]))
    centre = _integrate((-half - 2.0, half * p["danube_entry"]), heading)
    n = int(p["danube_grooves"])
    spacing = p["danube_width"] / max(n - 1, 1)
    if spacing < gap:
        notes.append("Danube spacing raised from {:.2f} to {:.2f} cm (wall)".format(spacing, gap))
        spacing = gap
    danube = [_inside(centre + _normals(centre) * (j - 0.5 * (n - 1)) * spacing, limit) for j in range(n)]

    # 2. Mouth: on the Isar side of the nearest Danube groove, one junction gap away.
    near = danube[0]
    i = int(p["mouth"] * (len(near) - 1))
    tangent = near[min(i + 1, len(near) - 1)] - near[max(i - 1, 0)]
    along = math.atan2(tangent[1], tangent[0])
    mouth = near[i] + (gap + 0.05) * np.array([math.sin(along), -math.cos(along)])
    junctions.append(tuple(mouth))

    # 3. Isar, traced upstream from the mouth: it meets the Danube at the confluence
    # angle, meanders in the backwater reach and calms into the braided reach above.
    k = 2.0 * math.pi / p["wavelength"]
    cap = 0.95 / (k * radius)
    plan["omega_used"] = min(plan["omega_end"], cap)
    if plan["omega_end"] > cap:
        notes.append("Isar meander angle capped at {:.2f} rad by the bend radius".format(cap))
    s = np.arange(0.0, 3.0 * p["panel_size"], STEP)
    backwater = p["backwater"] * p["panel_size"]
    omega = plan["omega_used"] + (p["omega_start"] - plan["omega_used"]) * np.clip(s / backwater, 0, 1)
    upstream = along + math.radians(p["confluence"]) + math.pi
    isar = _inside(_integrate(mouth, upstream + omega[:-1] * np.sin(k * (s[:-1] + 0.5 * STEP))), limit, True)
    if _GUIDE.exists():
        traced = np.loadtxt(_GUIDE, delimiter=",", ndmin=2)[:, :2]
        isar = _inside(_resample(_fit_between(traced, isar[-1], mouth))[::-1], limit, True)
        notes.append("Isar follows the traced centreline in {}".format(_GUIDE.name))
    normal = _normals(isar)
    s_isar = _arc(isar)

    # 4. Side arms: alternate banks along the braided reach, each bulging out by a
    # half sine and stopping one junction gap short of the Isar.
    islands, island_stones, arms = [], [], []
    length, first = p["arm_length"], p["first_bank"]
    cursor = {first: 0.5 * backwater, -first: 0.5 * backwater + 3.0}
    for j, (name, arm) in enumerate(plan["arms"].items()):
        side = first * (1 if j % 2 == 0 else -1)
        s0 = cursor[side]
        cursor[side] = s0 + length + 1.5
        if s0 + length > s_isar[-1] - 1.0:
            notes.append("{}: no room left along the Isar".format(name))
            continue
        idx = np.nonzero((s_isar >= s0) & (s_isar <= s0 + length))[0]
        bump = side * arm["bulge"] * np.sin(math.pi * (s_isar[idx] - s0) / length)
        path = isar[idx] + normal[idx] * bump[:, None]
        i0, i1 = _longest_run(_distances(path, isar).min(axis=1) >= gap)
        if i1 - i0 < 8:
            notes.append("{}: too short after the junction gaps".format(name))
            continue
        keep = idx[i0:i1]
        arm_pts = path[i0:i1]
        arms.append((name, arm_pts[::-1], (s0, s0 + length), side))
        junctions += [tuple(arm_pts[0]), tuple(arm_pts[-1])]
        inward = normal[keep] * side * w
        islands.append(np.vstack([arm_pts - inward, (isar[keep] + inward)[::-1]]))
        apex = keep[len(keep) // 2]
        island_stones.append(("island {}".format(len(islands)),
                              isar[apex] + normal[apex] * side * 0.5 * arm["bulge"]))

    # 5. Altwasser: cut-off loops beside the Isar, neck towards the river, on the
    # outside of its sharpest bends first, each at the first site where it fits.
    bends, kappa = _bends(isar, 0.25 / radius)
    sites = [(j, -np.sign(kappa[j])) for j in bends]
    sites += [(j, side) for j in range(8, len(isar) - 8, 6) for side in (1, -1)]
    placed = np.vstack(danube + [isar] + [pts for _, pts, _, _ in arms])
    oxbows, loop = [], _oxbow(p["oxbow_omega"], radius, p["neck_gap"])
    for name in plan["oxbows"]:
        for j, side in sites:
            out = normal[j] * side
            a = math.atan2(out[1], out[0]) - 0.5 * math.pi
            rot = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
            pts = isar[j] + out * (gap + 0.3) + loop @ rot
            if np.abs(pts).max() <= limit and _distances(pts, placed).min() >= gap:
                oxbows.append((name, pts))
                placed = np.vstack([placed, pts])
                break
        else:
            notes.append("{}: no room for it".format(name))

    # Strokes in carving order; the Isar flows downstream, towards the mouth.
    for j, groove in enumerate(danube):
        strokes.append(("danube", groove))
        names.append("danube {}".format(j + 1))
    strokes.append(("isar", isar[::-1]))
    names.append("isar")
    for name, pts, _, _ in arms:
        strokes.append(("arm", pts))
        names.append(name)
    for name, pts in oxbows:
        strokes.append(("oxbow", pts))
        names.append(name)
    flow = isar[0] - isar[-1]
    layout = IsarLayout(strokes, names, [], [], islands, junctions,
                        math.atan2(flow[1], flow[0]), dict(p), notes)

    # 6. Stones, each as large as its spot allows (rim clear of every groove by min_wall).
    def fit(point, largest):
        return min(largest, _room(layout, point) / p["impact_reach"])

    def place(name, start, direction, largest, reach):
        spots = [start + t * direction for t in np.arange(0.0, reach, 0.1)]
        sizes = np.array([fit(q, largest) for q in spots])
        best = int(np.argmax(sizes >= 0.9 * sizes.max()))      # nearest spot with nearly the most room
        if sizes[best] < p["min_stone_radius"]:
            notes.append("{}: no room for a stone".format(name))
            return
        layout.impacts.append((float(spots[best][0]), float(spots[best][1]), float(sizes[best])))
        layout.stones.append(name)

    # The focal stone sits in the wide angle between the upstream Danube and the Isar.
    upstream_danube = -np.array([math.cos(along), math.sin(along)])
    bisector = upstream_danube + (isar[1] - isar[0]) / np.linalg.norm(isar[1] - isar[0])
    place("focal", mouth, bisector / np.linalg.norm(bisector), p["focal_radius"], 6.0)
    for name, point in island_stones:
        place(name, point, np.zeros(2), p["stone_radius"], 0.1)
    arm_reach = [span for _, _, span, _ in arms]
    bars = [j for j in bends if s_isar[j] > 4.0 and not any(a <= s_isar[j] <= b for a, b in arm_reach)]
    for n_bar, j in enumerate(bars[:int(p["n_bars"])]):
        place("bar {}".format(n_bar + 1), isar[j], normal[j] * np.sign(kappa[j]), p["stone_radius"], 4.0)
    return layout


def _floodplain(layout):
    """
    The layout with stones out on the floodplain and its high-water lines.

    The flood reaches a point after its distance to the nearest groove, or to
    the nearest stone less its first ring (clear of the rim by min_wall, and
    no tighter than min_bend_radius) plus one pitch. Field stones go where it arrives last;
    the lines are its levels. A line is kept only where it keeps the clay wall
    to everything carved before it, stays outside rims, islands and the slab
    margin, and bends no tighter than min_bend_radius: the constraints cut the
    seams, inner lines first.
    """
    from scipy.ndimage import binary_dilation, gaussian_filter, gaussian_filter1d
    from scipy.spatial import cKDTree
    from skimage.draw import polygon2mask
    from skimage.measure import find_contours

    p = layout.params
    w, wall, pitch, limit = p["half_width"], p["min_wall"], p["flood_pitch"], _limit(p)
    gap = 2.0 * w + wall
    axis = np.arange(-limit, limit + FIELD_STEP / 2, FIELD_STEP)
    X, Y = np.meshgrid(axis, axis, indexing="ij")
    land = np.ones(X.shape, bool)
    for outline in layout.islands:
        land &= ~polygon2mask(X.shape, (np.array(outline) + limit) / FIELD_STEP)
    water = cKDTree(layout._xy).query(np.stack([X.ravel(), Y.ravel()], axis=1))[0].reshape(X.shape)

    def ring(r):
        return max(p["impact_reach"] * r + w + wall, 1.05 * p["min_bend_radius"])

    def arrival(impacts):
        f = water
        for x, y, r in impacts:
            f = np.minimum(f, np.hypot(X - x, Y - y) - ring(r) + pitch)
        return f

    # Field stones, each with room for its rim and one high-water line around it.
    impacts, stones = list(layout.impacts), list(layout.stones)
    edge = limit - np.maximum(np.abs(X), np.abs(Y))
    for k in range(int(p["n_field_stones"])):
        f = np.where(land, np.minimum(arrival(impacts), edge), -np.inf)
        i = np.unravel_index(np.argmax(f), f.shape)
        r = min(p["field_stone_radius"], (f[i] - pitch - w - wall) / p["impact_reach"])
        if r < p["min_stone_radius"] or f[i] < ring(r) + pitch:
            break
        impacts.append((float(X[i]), float(Y[i]), float(r)))
        stones.append("field {}".format(k + 1))

    # 7. High-water lines: levels of the (blurred) arrival time, inner levels first.
    f = gaussian_filter(arrival(impacts), p["flood_blur"] / FIELD_STEP)
    rims = [(x, y, p["impact_reach"] * r + w + wall) for x, y, r in impacts]
    flow = np.array([math.cos(layout.angle), math.sin(layout.angle)])
    neck, spread = int(round(p["neck_gap"] / STEP)), int(math.ceil(0.5 * gap / STEP))
    taken, lines = [layout._xy], []
    for level in pitch * np.arange(1, int(f[land].max() / pitch) + 1):
        for c in sorted(find_contours(f, level, mask=land), key=len, reverse=True):
            pts = _resample(axis[0] + c * FIELD_STEP)
            closed = np.hypot(*(pts[0] - pts[-1])) < STEP
            pts = gaussian_filter1d(pts[:-1] if closed else pts, 2.0, axis=0, mode="wrap" if closed else "nearest")
            if closed:           # opened downstream, like the gap in a Zen ring
                pts = np.roll(pts, neck // 2 - int(np.argmax(pts @ flow)), axis=0)[neck:]
            if len(pts) * STEP < p["flood_min_length"]:
                continue
            s = _arc(pts)
            d = _distances(pts, pts)
            d[np.abs(s[:, None] - s) <= layout._window] = np.inf
            ok = (cKDTree(np.vstack(taken)).query(pts)[0] >= gap) & (d.min(axis=1) >= gap)
            ok &= (np.abs(pts).max(axis=1) <= limit) & (np.abs(_curvature(pts)) <= 1.0 / p["min_bend_radius"])
            for x, y, reach in rims:
                ok &= np.hypot(pts[:, 0] - x, pts[:, 1] - y) >= reach
            # Cut at least a groove width, so pieces of one line keep the wall between them.
            ok &= ~binary_dilation(~ok, iterations=spread)
            edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
            for i0, i1 in zip(edges[::2], edges[1::2]):
                if s[i1 - 1] - s[i0] >= p["flood_min_length"]:
                    lines.append(pts[i0:i1])
                    taken.append(pts[i0:i1])
    # 8. Gravel: pebbles where there is room left, largest gaps first, inside the
    # slab margin. Their rims may touch, as the stones of a gravel bank do.
    reach, fields = p["impact_reach"], len(impacts) - len(layout.impacts)
    room = cKDTree(np.vstack(taken)).query(np.stack([X.ravel(), Y.ravel()], axis=1))[0].reshape(X.shape)
    room = np.minimum(room - w - wall, edge)
    for x, y, r in impacts:
        room = np.minimum(room, np.hypot(X - x, Y - y) - reach * r)
    for k in range(int(p["n_gravel"])):
        i = np.unravel_index(np.argmax(room), room.shape)
        r = min(p["gravel_radius"], room[i] / reach)
        if r < p["min_stone_radius"]:
            break
        impacts.append((float(X[i]), float(Y[i]), float(r)))
        stones.append("gravel {}".format(k + 1))
        room = np.minimum(room, np.hypot(X - X[i], Y - Y[i]) - reach * r)
    layout.notes.append("floodplain: {} high-water lines, {:.0f} cm, {} field stones, {} pebbles".format(
        len(lines), sum(_arc(q)[-1] for q in lines), fields, len(impacts) - len(layout.impacts) - fields))
    return IsarLayout(layout.strokes + [("flood", q) for q in lines],
                      layout.names + ["flood {}".format(k + 1) for k in range(len(lines))],
                      impacts, stones, layout.islands, layout.junctions, layout.angle, p, layout.notes)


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
# 4. files for Rhino / Grasshopper (command line only)
# ---------------------------------------------------------------------------

_LAYERS = {                                  # layer: (colour, strokes of this kind)
    "Slab_Boundary": ("#191919", None),
    "Isar_Main": ("#257de0", "isar"),
    "Isar_SideArms": ("#00b894", "arm"),
    "Altwasser": ("#f47230", "oxbow"),
    "Danube": ("#5f6b7a", "danube"),
    "Floodplain": ("#b59b7c", "flood"),
    "Islands": ("#8aa37a", None),
    "Impacts": ("#191919", None),
    "Rims": ("#9c9c9c", None),
    "Junctions": ("#6a4ce2", None),
    "Validation_Errors": ("#ec4647", None),
}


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
        "curves": [{"name": n, "type": kind, "closed": False, "points": pts(q)}
                   for n, (kind, q) in zip(layout.names, layout.strokes)]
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
    """NURBS curves (degree 3 on every second sample) in millimetres, one layer each."""
    import rhino3dm as r3

    model = r3.File3dm()
    model.Settings.ModelUnitSystem = r3.UnitSystem.Millimeters
    index = {name: model.Layers.AddLayer(name, tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) + (255,))
             for name, (c, _) in _LAYERS.items()}

    def attributes(layer):
        a = r3.ObjectAttributes()
        a.LayerIndex = index[layer]
        return a

    def point(x, y):
        return r3.Point3d(scale * x, scale * y, 0.0)

    def curve(points, closed=False):
        cps = [point(x, y) for x, y in points[::2]]
        if closed:
            return r3.NurbsCurve.Create(True, 3, cps)
        cps[-1] = point(*points[-1])
        return r3.Curve.CreateControlPointCurve(cps, 3)

    half = 0.5 * layout.params["panel_size"]
    corners = [point(sx * half, sy * half) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
    model.Objects.AddPolyline(corners, attributes("Slab_Boundary"))
    for layer, (_, kind) in _LAYERS.items():
        for k, pts in layout.strokes:
            if k == kind:
                model.Objects.AddCurve(curve(pts), attributes(layer))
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
    """Top view: grooves at their true width, islands, stones with their rims, tightest walls."""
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
    groove = 2.0 * p["half_width"] * 0.98 * 7.8 * 72.0 / span     # groove width in points

    ax.add_patch(Rectangle((-half, -half), 2 * half, 2 * half, facecolor="#f3ebe0", edgecolor="#191919", lw=0.8))
    for outline in layout.islands:
        ax.add_patch(Polygon(outline, closed=True, facecolor="#dfe8d5", edgecolor="none"))
    labels = {"isar": "Isar", "arm": "side arms", "oxbow": "Altwasser", "danube": "Danube", "flood": "high-water lines"}
    for layer, (colour, kind) in _LAYERS.items():
        runs = [np.array(q) for k, q in layout.strokes if k == kind]
        for q in runs:
            ax.plot(q[:, 0], q[:, 1], color=colour, lw=groove, solid_capstyle="round")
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
    ax.add_patch(Polygon([[0, 0]], facecolor="#dfe8d5", label="islands"))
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
