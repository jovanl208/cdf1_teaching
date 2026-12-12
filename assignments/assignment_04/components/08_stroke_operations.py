# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""One CUT per stroke. Instant: each stroke is written into the grid when its turn comes.

Inputs:  strokes (list)
Outputs: operations (Operation list)
"""
from cdf.material_processes_1_relief import stroke_operations

operations = stroke_operations(strokes)
