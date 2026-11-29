"""
One invisible sandworm wanders through the tray. It is never drawn: only the
path it leaves behind is output. It swings side to side, drifts slowly, and
turns away from rocks and walls before it touches them.

Inputs:
    field   : object  output 'field' of step 2 (no type hint)
    steps   : int     (400)  maximum length of the trail, in steps (one cell each)
    seed    : int     (1)    same seed = same trail
Outputs:
    trails  : the worm's path as a curve (pass on to step 4)
"""
from cdf.material_processes_0 import sandworm_trails

WIGGLE = 0.35       # side-to-side swing (radians)
WAVE_LENGTH = 0.9   # length of one serpentine wave (m)

trails = sandworm_trails(
    field,
    count=1,
    steps=int(steps) if steps else 400,
    wiggle=WIGGLE,
    wiggle_length=WAVE_LENGTH,
    seed=int(seed) if seed is not None else 1,
)
