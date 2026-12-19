# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""The clay as a mesh, coloured as a map by the layout: water blue by depth, island
green, stones and gravel grey, strata on the sides. With the layout input unwired,
plain clay, darker the deeper it lies.

Meshed once per new volume. While carving (carving = True) a coarse preview
with about a quarter of the triangles; the full mesh when paused or finished.

Inputs:  volume (item), carving (bool), thickness, shade_depth (float, item), smooth (bool, item),
         layout (item, optional)
Outputs: mesh
"""
import scriptcontext as sc

from cdf.material_processes_1_relief import relief_mesh

mesh = None
if volume is not None:
    mode = "smooth" if smooth else "voxels"
    colours = layout.colours if layout is not None else None
    settings = (mode, bool(carving), thickness, shade_depth, id(layout))
    key = "clay-relief-mesh-{}".format(ghenv.Component.InstanceGuid)
    cached = sc.sticky.get(key)
    # Keep the volume itself: a new volume (new step, reset) is a new object.
    if cached is None or cached[0] is not volume or cached[1] != settings:
        mesh = relief_mesh(volume, thickness, shade_depth, mode, coarse=bool(carving), colours=colours)
        cached = (volume, settings, mesh)
        sc.sticky[key] = cached
    mesh = cached[2]
