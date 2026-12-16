# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""The clay as a mesh, darker the deeper it lies below the uncarved swell.

Meshed once per new volume. While carving (carving = True) a coarse preview
with about a quarter of the triangles; the full mesh when paused or finished.

Inputs:  volume (item), carving (bool), swell (item), shade_depth (float, item),
         smooth, indigo (bool: Prussian blue on paper, like the print, instead of clay)
Outputs: mesh
"""
import scriptcontext as sc

from cdf.material_processes_1_relief import relief_mesh

mesh = None
if volume is not None:
    mode = "smooth" if smooth else "voxels"
    palette = "indigo" if indigo else "clay"
    settings = (mode, bool(carving), shade_depth, palette)
    key = "clay-relief-mesh-{}".format(ghenv.Component.InstanceGuid)
    cached = sc.sticky.get(key)
    # Keep the volume itself: a new volume (new step, reset) is a new object.
    if cached is None or cached[0] is not volume or cached[1] != settings:
        mesh = relief_mesh(volume, swell.height, shade_depth, mode, coarse=bool(carving),
                           palette=palette)
        cached = (volume, settings, mesh)
        sc.sticky[key] = cached
    mesh = cached[2]
