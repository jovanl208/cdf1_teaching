# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""The substrate: a slab with the wave bodies and Fuji built up on it (a height field).

Inputs:  composition (item), thickness, wave_height, fuji_height (float, item)
Outputs: swell (Swell), toolpaths (curves on the swell), kinds, beads (spray, points on the swell)
"""
from cdf.material_processes_1_wave import bead_points, toolpath_curves, wave_swell

swell = wave_swell(composition, thickness, wave_height, fuji_height)
toolpaths, kinds = toolpath_curves(composition, swell)
beads = bead_points(composition, swell)
