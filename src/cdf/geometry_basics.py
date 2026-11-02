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