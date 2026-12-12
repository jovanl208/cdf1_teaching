# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""The clay slab and the voxel grid all volumes share (with room above for the rims).

Inputs:  panel_size, thickness, voxel_size, headroom (float, item)
Outputs: grid (Grid), slab (Brep), report
"""
from cdf.material_processes_1_relief import relief_grid

grid, slab = relief_grid(panel_size, thickness, voxel_size, headroom or 0.0)
report = repr(grid)
