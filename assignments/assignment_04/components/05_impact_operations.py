# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""Per strike: ADD the rim, then CUT the crater, as implicit volumes on the grid.

Inputs:  strikes (list), grid (item)
Outputs: operations (Operation list)
"""
from cdf.material_processes_1_relief import impact_operations

operations = impact_operations(strikes, grid)
