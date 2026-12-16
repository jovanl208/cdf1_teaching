# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""The substrate on the voxel grid all volumes share, written straight from the height field.

Inputs:  swell (item), voxel_size, headroom (float, item)
Outputs: grid (Grid), substrate (Volume), report
"""
from cdf.material_processes_1_wave import swell_volume

grid, substrate = swell_volume(swell, voxel_size, headroom or 0.0)
report = repr(grid)
