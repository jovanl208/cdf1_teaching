"""
Geometry basics -- reusable Rhino.Geometry functions for Grasshopper.

Adding a new function with Copilot
-----------------------------------
1. Open this file and select this chat model, then ask Copilot something like:
   "Add a function here, all in Rhino geometry, that builds a <your shape/idea>.
   Follow the same style as create_cone / create_fractal_tree (defaults for
   optional inputs, a docstring listing params, return a Rhino.Geometry object)."
2. Once the function is added, ask Copilot:
   "Give me the Python code to use this function in a Grasshopper GHPython 3
   component, importing it from computational_design_and_fabrication."
3. Copy the snippet Copilot gives you into a GHPython component, wire up the
   inputs as sliders/panels, and set the output variable (e.g. `a`).
"""

import math
import random
import Rhino.Geometry as rg

_FLOOR_BOUNDARY_SIZE = 15

def create_cone(base_point=None, height=10.0, radius=5.0, cap_bottom=True):
    """
    Build a cone as a Brep.

    base_point : Rhino.Geometry.Point3d -- center of the cone's base circle
    height     : float -- cone height along the base plane's normal (Z by default)
    radius     : float -- base circle radius
    cap_bottom : bool  -- whether to cap the base circle (closed vs open cone)

    Returns a Rhino.Geometry.Brep.
    """
    if base_point is None:
        base_point = rg.Point3d(0, 0, 0)

    plane = rg.Plane(base_point, rg.Vector3d.ZAxis)
    cone = rg.Cone(plane, height, radius)
    return cone.ToBrep(cap_bottom)


def create_cube(base_point=None, length=10.0, width=5.0, height=5.0):
    """
    Build a cube as a Brep.

    base_point : Rhino.Geometry.Point3d -- bottom-left-front corner of the cube
    length     : float -- length of the cube along the X-axis
    width      : float -- width of the cube along the Y-axis
    height     : float -- height of the cube along the Z-axis

    Returns a Rhino.Geometry.Brep.
    """
    if base_point is None:
        base_point = rg.Point3d(0, 0, 0)

    corner1 = base_point
    corner2 = rg.Point3d(base_point.X + length, base_point.Y, base_point.Z)
    corner3 = rg.Point3d(base_point.X + length, base_point.Y + width, base_point.Z)
    corner4 = rg.Point3d(base_point.X, base_point.Y + width, base_point.Z)
    corner5 = rg.Point3d(base_point.X, base_point.Y, base_point.Z + height)
    corner6 = rg.Point3d(base_point.X + length, base_point.Y, base_point.Z + height)
    corner7 = rg.Point3d(base_point.X + length, base_point.Y + width, base_point.Z + height)
    corner8 = rg.Point3d(base_point.X, base_point.Y + width, base_point.Z + height)

    box_corners = [corner1, corner2, corner3, corner4,
                   corner5, corner6, corner7, corner8]

    box = rg.Box(rg.Plane.WorldXY,
                 rg.Interval(0, length),
                 rg.Interval(0, width),
                 rg.Interval(0, height))

    return box.ToBrep()

def create_sphere(center=None, radius=5.0):
    """
    Build a sphere as a Brep.

    center : Rhino.Geometry.Point3d -- the center of the sphere
    radius : float -- the radius of the sphere

    Returns a Rhino.Geometry.Brep.
    """
    if center is None:
        center = rg.Point3d(0, 0, 0)

    
    sphere = rg.Sphere(center, radius)
    return sphere.ToBrep()


def create_random_spheres(
    environment_size=5.0,
    density=0.01,
    min_radius=0.25,
    max_radius=0.5,
    seed=1,
    base_point=None,
    max_attempts=500,
):
    """Create seeded flower-like forms with spheres, stems, and joined box petals.

    ``environment_size`` may be one number for a cube or a three-item
    ``(length, width, height)`` sequence. ``density`` is the target fraction of
    the environment volume occupied by the spheres. The final sphere may make
    the actual density slightly exceed the target. Each sphere has a centered
    cylindrical stem extending from its bottom to the world plane at Z=0.
    Each stem's diameter is half its attached sphere's radius and extends
    slightly into its sphere. Stem placement
    is checked against every other sphere. Each sphere also gets three or four
    evenly spaced box petals, attached around the lower surface near the stem.
    Petals angle upward and outward at 45 degrees, scale with the sphere radius,
    and are Boolean-unioned where they overlap.

    Params:
        environment_size (float or sequence): Side length of a cubic environment,
            or its length, width, and height.
        density (float): Target volume coverage from 0 (empty) to 1.
        min_radius (float): Minimum sphere radius.
        max_radius (float): Maximum sphere radius.
        seed (int): Random seed; the same inputs produce the same layout.
        base_point (Point3d): Lower corner of the environment. Defaults to origin.
        max_attempts (int): Placement tries for each sphere before stopping.

    Returns:
        tuple: ``(spheres, stems, petals)``. Each item is a flat list of
        Rhino.Geometry.Brep; petals from all spheres are combined in one list.

    Example for a Grasshopper Python 3 component::

        from cdf import create_random_spheres
        spheres, stems, petals = create_random_spheres(
            environment_size=(5, 5, 5), density=0.01,
            min_radius=0.25, max_radius=0.5, seed=7
        )

    Raises:
        ValueError: If a parameter is outside its valid range.
        RuntimeError: If the requested density cannot be reached without overlap
            between spheres or between stems and other spheres within
            ``max_attempts``, or if Rhino cannot union the petals.
    """
    if isinstance(environment_size, (int, float)):
        environment_dimensions = (float(environment_size),) * 3
    else:
        try:
            environment_dimensions = tuple(float(size) for size in environment_size)
        except (TypeError, ValueError):
            raise ValueError(
                "environment_size must be a positive number or a sequence of three numbers."
            )
        if len(environment_dimensions) != 3:
            raise ValueError(
                "environment_size must be a positive number or a sequence of three numbers."
            )

    density = float(density)
    min_radius = float(min_radius)
    max_radius = float(max_radius)
    if any(not math.isfinite(size) or size <= 0 for size in environment_dimensions):
        raise ValueError("All environment dimensions must be finite and greater than zero.")
    if not math.isfinite(density) or density < 0 or density > 1:
        raise ValueError("density must be between 0 and 1.")
    if not math.isfinite(min_radius) or min_radius <= 0:
        raise ValueError("min_radius must be finite and greater than zero.")
    if not math.isfinite(max_radius) or max_radius < min_radius:
        raise ValueError("max_radius must be finite and at least min_radius.")
    if max_radius * 2.0 > min(environment_dimensions):
        raise ValueError("The largest sphere diameter must fit inside every environment dimension.")
    if int(max_attempts) != max_attempts or max_attempts <= 0:
        raise ValueError("max_attempts must be a positive integer.")

    if density == 0:
        return [], [], []

    if base_point is None:
        base_point = rg.Point3d(0, 0, 0)
    base_x, base_y, base_z = base_point.X, base_point.Y, base_point.Z
    length, width, height = environment_dimensions
    if base_z < 0:
        raise ValueError("base_point.Z must be at or above the world XY plane (Z=0).")
    target_volume = length * width * height * density
    occupied_volume = 0.0
    rng = random.Random(seed)
    spheres = []
    stems = []
    petals = []
    placed = []

    while occupied_volume < target_volume:
        candidate = None
        for _ in range(int(max_attempts)):
            radius = rng.uniform(min_radius, max_radius)
            x_margin = max(radius, 0.5)
            center_x = base_x + rng.uniform(x_margin, length - x_margin)
            center_y = base_y + rng.uniform(x_margin, width - x_margin)
            center_z = base_z + rng.uniform(radius, height - radius)
            if center_z - radius <= 0:
                continue

            stem_radius = radius / 4.0
            overlaps = any(
                (center_x - other_x) ** 2
                + (center_y - other_y) ** 2
                + (center_z - other_z) ** 2
                < (radius + other_radius) ** 2
                for other_x, other_y, other_z, other_radius in placed
            )
            if not overlaps:
                stem_top = center_z - radius
                for other_x, other_y, other_z, other_radius in placed:
                    other_stem_radius = other_radius / 4.0

                    radial_distance = math.sqrt(
                        (other_x - center_x) ** 2 + (other_y - center_y) ** 2
                    )
                    vertical_distance = max(
                        0.0, -other_z, other_z - stem_top
                    )
                    outside_stem = max(radial_distance - stem_radius, 0.0)
                    if (outside_stem ** 2 + vertical_distance ** 2
                            <= other_radius ** 2):
                        overlaps = True
                        break

                    other_stem_top = other_z - other_radius
                    radial_distance = math.sqrt(
                        (center_x - other_x) ** 2 + (center_y - other_y) ** 2
                    )
                    vertical_distance = max(
                        0.0, -center_z, center_z - other_stem_top
                    )
                    outside_stem = max(radial_distance - other_stem_radius, 0.0)
                    if (outside_stem ** 2 + vertical_distance ** 2
                            <= radius ** 2):
                        overlaps = True
                        break

            if not overlaps:
                candidate = (center_x, center_y, center_z, radius)
                break

        if candidate is None:
            raise RuntimeError(
                "Could not reach the requested density without overlaps. "
                "Lower density or increase max_attempts."
            )

        center_x, center_y, center_z, radius = candidate
        sphere = rg.Sphere(rg.Point3d(center_x, center_y, center_z), radius)
        spheres.append(sphere.ToBrep())
        stem_embed = radius * 0.2
        stem_top = center_z - radius + stem_embed
        stem_plane = rg.Plane(
            rg.Point3d(center_x, center_y, 0), rg.Vector3d.ZAxis
        )
        stem_circle = rg.Circle(stem_plane, radius / 4.0)
        stem = rg.Cylinder(stem_circle, stem_top)
        stems.append(stem.ToBrep(True, True))

        petal_count = rng.randint(3, 4)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        sphere_petals = []
        for i in range(petal_count):
            angle = phase + 2.0 * math.pi * i / petal_count
            horizontal = math.cos(math.radians(45.0))
            radial = rg.Vector3d(
                math.cos(angle) * horizontal,
                math.sin(angle) * horizontal,
                math.sin(math.radians(45.0)),
            )
            tangent = rg.Vector3d(-math.sin(angle), math.cos(angle), 0)
            attachment = rg.Point3d(
                center_x,
                center_y,
                center_z - radius - stem_embed - radius * 0.15,
            )
            petal_plane = rg.Plane(
                attachment,
                radial,
                tangent,
            )
            petal = rg.Box(
                petal_plane,
                rg.Interval(radius * 0.15, radius * 2.4),
                rg.Interval(-radius * 0.45, radius * 0.45),
                rg.Interval(-radius * 0.08, radius * 0.08),
            )
            sphere_petals.append(petal.ToBrep())

        joined_petals = rg.Brep.CreateBooleanUnion(sphere_petals, 0.001)
        if not joined_petals:
            raise RuntimeError(
                "Rhino could not union the overlapping petals. "
                "Check the model tolerance and petal geometry."
            )
        petals.extend(joined_petals)

        placed.append((center_x, center_y, center_z, radius))
        occupied_volume += (4.0 / 3.0) * math.pi * radius ** 3

    return spheres, stems, petals



def boolean_difference(brep_a, brep_b):
    """
    Perform a boolean difference operation between two Breps.

    brep_a : Rhino.Geometry.Brep -- the first Brep
    brep_b : Rhino.Geometry.Brep -- the second Brep to subtract from the first

    Returns a list of Rhino.Geometry.Brep resulting from the difference.
    """
    if brep_a is None or brep_b is None:
        raise ValueError("Both brep_a and brep_b must be provided.")

    result = rg.Brep.CreateBooleanDifference(brep_a, brep_b, 0.001)
    return result


def copy_brep_along_z(brep, distance, copy_count):
    """
    Create copies of a Brep, each offset in the +Z direction.

    brep : Rhino.Geometry.Brep -- the Brep to copy
    distance : float -- the Z spacing between consecutive copies
    copy_count : int -- the number of copies to create

    Returns a list of Rhino.Geometry.Brep copies; copy i is moved by distance * (i + 1).
    """
    if brep is None:
        raise ValueError("brep must be provided.")
    if copy_count < 0:
        raise ValueError("copy_count must not be negative.")

    copies = []
    for i in range(1, int(copy_count) + 1):
        copy = brep.DuplicateBrep()
        copy.Transform(rg.Transform.Translation(rg.Vector3d(0, 0, distance * i)))
        copies.append(copy)
    return copies

def copy_brep_along_y(brep, distance, copy_count):
    """
    Create copies of a Brep, each offset in the +Y direction.

    brep : Rhino.Geometry.Brep -- the Brep to copy
    distance : float -- the Y spacing between consecutive copies
    copy_count : int -- the number of copies to create

    Returns a list of Rhino.Geometry.Brep copies; copy i is moved by distance * (i + 1).
    """
    if brep is None:
        raise ValueError("brep must be provided.")
    if copy_count < 0:
        raise ValueError("copy_count must not be negative.")

    copies = []
    for i in range(1, int(copy_count) + 1):
        copy = brep.DuplicateBrep()
        copy.Transform(rg.Transform.Translation(rg.Vector3d(0, distance * i, 0)))
        copies.append(copy)
    return copies

def copy_brep_along_x(brep, distance, copy_count):
    """
    Create copies of a Brep, each offset in the +X direction.

    brep : Rhino.Geometry.Brep -- the Brep to copy
    distance : float -- the X spacing between consecutive copies
    copy_count : int -- the number of copies to create

    Returns a list of Rhino.Geometry.Brep copies; copy i is moved by distance * (i + 1).
    """
    if brep is None:
        raise ValueError("brep must be provided.")
    if copy_count < 0:
        raise ValueError("copy_count must not be negative.")

    copies = []
    for i in range(1, int(copy_count) + 1):
        copy = brep.DuplicateBrep()
        copy.Transform(rg.Transform.Translation(rg.Vector3d(distance * i, 0, 0)))
        copies.append(copy)
    return copies


def create_floor_tiles(
    tile_size=1.0,
    seed=1,
    branch_probability=0.25,
):
    """Create seeded floor tiles with a connected line network.

    The square boundary has a fixed side length of 15 model units and starts
    at the World XY origin. The original field is placed in the bottom-right
    quadrant of a 30-unit square. Three rotated copies fill the other
    quadrants. Each field's start tile is at its inner corner, so the four
    start tiles form a central 2x2 block, with each starting line oriented
    outward into its quadrant.
    If 15 is not an exact multiple of ``tile_size``, the unused strip along
    the top and right remains empty. Every grid cell is returned as a solid
    square tile, including cells whose pattern type is ``"blank"``. Pattern
    curves are lifted above the tiles. Eligible line tiles can become
    three-way junctions and grow an additional connected path toward the
    boundary.

    The line starts in the bottom-left tile and passes through it from its
    top edge to its right edge. Compatible extensions and boundary exits are
    explored in seeded random order, with backtracking from dead ends. Tile
    types cannot have exact 1-in-7 probabilities while also guaranteeing
    a connected line network.

    Args:
        tile_size (float): Side length of each square tile. Default 1.0.
        seed (int): Seed for a repeatable pattern. Default 1.
        branch_probability (float): Chance for each eligible line tile to
            grow a branch. Must be between 0 and 1. Default 0.2.

    Returns:
        tuple: ``(tile_solids, line_curves)``.
        ``tile_solids`` contains the bottom-right, top-right, top-left, and
        bottom-left fields, each in row-major order. ``line_curves`` contains
        the matching line or arc geometry, including the arms of three-way
        junctions, elevated above the tile tops.

    Example for a Grasshopper Python 3 component::

        from cdf import create_floor_tiles
        tile_solids, line_curves = create_floor_tiles(
            tile_size=1.0, seed=7, branch_probability=0.2
        )

    Raises:
        ValueError: If an input is invalid, or the fixed square cannot fit
            at least two tiles per side.
    """
    try:
        tile_size = float(tile_size)
    except (TypeError, ValueError):
        raise ValueError("tile_size must be a finite number greater than zero.")
    if not math.isfinite(tile_size) or tile_size <= 0:
        raise ValueError("tile_size must be a finite number greater than zero.")

    tile_thickness = 0.1
    line_lift = 0.01

    try:
        branch_probability = float(branch_probability)
    except (TypeError, ValueError):
        raise ValueError("branch_probability must be between 0 and 1.")
    if not math.isfinite(branch_probability) or not 0 <= branch_probability <= 1:
        raise ValueError("branch_probability must be between 0 and 1.")

    try:
        seed_value = int(seed)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("seed must be an integer.")
    if seed_value != seed:
        raise ValueError("seed must be an integer.")

    boundary_size = _FLOOR_BOUNDARY_SIZE
    min_x = min_y = 0.0
    tolerance = max(boundary_size, 1) * 1e-9
    tile_count = int(math.floor((boundary_size + tolerance) / tile_size))
    if tile_count < 2:
        raise ValueError("The fixed 15-unit square must fit at least two tiles per side.")

    line_z = tile_thickness + line_lift

    rng = random.Random(seed_value)
    anchor = (0, 0)
    north_start = (0, 1)
    east_start = (1, 0)
    reserved = {anchor, east_start}

    direction_steps = {
        "N": (0, 1),
        "E": (1, 0),
        "S": (0, -1),
        "W": (-1, 0),
    }

    def direction_between(start, end):
        if end[0] > start[0]:
            return "E"
        if end[0] < start[0]:
            return "W"
        if end[1] > start[1]:
            return "N"
        return "S"

    def find_branch(start, occupied, parent):
        route = [start]

        def search(position):
            previous = parent if len(route) == 1 else route[-2]
            blocked = occupied.union(route)
            choices = []

            for direction, (step_x, step_y) in direction_steps.items():
                next_position = (position[0] + step_x, position[1] + step_y)
                col, row = next_position
                if col < 0 or col >= tile_count or row < 0 or row >= tile_count:
                    if direction != direction_between(position, previous):
                        choices.append(("exit", direction))
                    continue
                if next_position in blocked:
                    continue
                if any(
                    (next_position[0] + dx, next_position[1] + dy) in blocked
                    and (next_position[0] + dx, next_position[1] + dy) != position
                    for dx, dy in direction_steps.values()
                ):
                    continue
                choices.append(("move", next_position))

            rng.shuffle(choices)
            for choice, value in choices:
                if choice == "exit":
                    return list(route), value
                route.append(value)
                result = search(value)
                if result is not None:
                    return result
                route.pop()
            return None

        return search(start)

    north_branch = find_branch(north_start, reserved, anchor)
    if north_branch is None:
        raise RuntimeError("Could not create a connected path from the start tile.")
    occupied = set(north_branch[0])
    occupied.add(anchor)

    east_branch = find_branch(east_start, occupied, anchor)
    if east_branch is None:
        raise RuntimeError("Could not complete the connected path through the start tile.")

    tile_ports = {anchor: {"N", "E"}}
    for branch, exit_direction, parent in (
        (north_branch[0], north_branch[1], anchor),
        (east_branch[0], east_branch[1], anchor),
    ):
        for index, position in enumerate(branch):
            previous = parent if index == 0 else branch[index - 1]
            next_position = branch[index + 1] if index + 1 < len(branch) else None
            ports = {direction_between(position, previous)}
            ports.add(
                direction_between(position, next_position)
                if next_position is not None
                else exit_direction
            )
            tile_ports[position] = ports

    branch_sources = list(tile_ports)
    rng.shuffle(branch_sources)
    while branch_sources:
        source = branch_sources.pop()
        if len(tile_ports[source]) != 2 or rng.random() >= branch_probability:
            continue

        occupied = set(tile_ports)
        available_starts = []
        for direction, (step_x, step_y) in direction_steps.items():
            if direction in tile_ports[source]:
                continue
            start = (source[0] + step_x, source[1] + step_y)
            col, row = start
            if col < 0 or col >= tile_count or row < 0 or row >= tile_count:
                continue
            if start in occupied:
                continue
            touches_other_tile = any(
                (start[0] + dx, start[1] + dy) in occupied
                and (start[0] + dx, start[1] + dy) != source
                for dx, dy in direction_steps.values()
            )
            if not touches_other_tile:
                available_starts.append((direction, start))

        rng.shuffle(available_starts)
        new_branch = None
        for direction, start in available_starts:
            result = find_branch(start, occupied, source)
            if result is not None:
                new_branch = (direction, result[0], result[1])
                break
        if new_branch is None:
            continue

        direction, branch, exit_direction = new_branch
        tile_ports[source].add(direction)
        for index, position in enumerate(branch):
            previous = source if index == 0 else branch[index - 1]
            next_position = branch[index + 1] if index + 1 < len(branch) else None
            ports = {direction_between(position, previous)}
            ports.add(
                direction_between(position, next_position)
                if next_position is not None
                else exit_direction
            )
            tile_ports[position] = ports
        branch_sources.extend(branch)

    type_by_ports = {
        frozenset(("N", "S")): "vertical",
        frozenset(("E", "W")): "horizontal",
        frozenset(("S", "E")): "curve_bottom_to_right",
        frozenset(("S", "W")): "curve_bottom_to_left",
        frozenset(("N", "E")): "curve_top_to_right",
        frozenset(("N", "W")): "curve_top_to_left",
    }
    tile_solids = []
    for row in range(tile_count):
        for col in range(tile_count):
            tile_plane = rg.Plane(
                rg.Point3d(col * tile_size, row * tile_size, 0),
                rg.Vector3d.ZAxis,
            )
            tile_box = rg.Box(
                tile_plane,
                rg.Interval(0, tile_size),
                rg.Interval(0, tile_size),
                rg.Interval(0, tile_thickness),
            )
            tile_solids.append(tile_box.ToBrep())

    line_curves = []
    half_size = tile_size / 2.0
    edge_order = ("N", "E", "S", "W")
    for (col, row), ports in sorted(
        tile_ports.items(),
        key=lambda item: (item[0][1], item[0][0]),
    ):
        center_x = min_x + (col + 0.5) * tile_size
        center_y = min_y + (row + 0.5) * tile_size
        edge_points = {
            "N": rg.Point3d(center_x, center_y + half_size, line_z),
            "E": rg.Point3d(center_x + half_size, center_y, line_z),
            "S": rg.Point3d(center_x, center_y - half_size, line_z),
            "W": rg.Point3d(center_x - half_size, center_y, line_z),
        }
        if len(ports) == 3:
            center = rg.Point3d(center_x, center_y, line_z)
            for direction in sorted(ports, key=edge_order.index):
                line_curves.append(rg.LineCurve(center, edge_points[direction]))
            continue

        first, second = sorted(ports, key=edge_order.index)
        if type_by_ports[frozenset(ports)] in ("vertical", "horizontal"):
            line_curves.append(rg.LineCurve(edge_points[first], edge_points[second]))
            continue

        corner_x = center_x + (half_size if "E" in ports else -half_size)
        corner_y = center_y + (half_size if "N" in ports else -half_size)
        midpoint = rg.Point3d(
            corner_x - (half_size / math.sqrt(2.0))
            * (1 if "E" in ports else -1),
            corner_y - (half_size / math.sqrt(2.0))
            * (1 if "N" in ports else -1),
            line_z,
        )
        arc = rg.Arc(edge_points[first], midpoint, edge_points[second])
        line_curves.append(rg.ArcCurve(arc))

    all_tile_solids = []
    all_line_curves = []
    placements = (
        (3.0 * math.pi / 2.0, boundary_size, boundary_size),
        (0.0, boundary_size, boundary_size),
        (math.pi / 2.0, boundary_size, boundary_size),
        (math.pi, boundary_size, boundary_size),
    )
    for angle, offset_x, offset_y in placements:
        rotation = rg.Transform.Rotation(
            angle,
            rg.Vector3d.ZAxis,
            rg.Point3d(0, 0, 0),
        )
        translation = rg.Transform.Translation(
            rg.Vector3d(offset_x, offset_y, 0)
        )

        for tile in tile_solids:
            duplicate = tile.DuplicateBrep()
            if not duplicate.Transform(rotation) or not duplicate.Transform(translation):
                raise RuntimeError("Rhino could not transform a copied floor tile.")
            all_tile_solids.append(duplicate)

        for curve in line_curves:
            duplicate = curve.DuplicateCurve()
            if not duplicate.Transform(rotation) or not duplicate.Transform(translation):
                raise RuntimeError("Rhino could not transform copied linework.")
            all_line_curves.append(duplicate)

    return all_tile_solids, all_line_curves
