# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""The slab as a volume on the grid (same as 'clay to volume' in clay_carving.ghx).

Inputs:  slab (item), grid (item)
Outputs: substrate (Volume)
"""
from cdf.material_processes_1_volume import brep_to_volume

substrate = brep_to_volume(slab, grid)
