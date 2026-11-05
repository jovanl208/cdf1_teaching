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
