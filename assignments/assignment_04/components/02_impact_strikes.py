# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""Ball impacts: how deep each stone sinks, and the rim of displaced clay it raises.

Inputs:  layout (item), thickness, impact_depth, impact_angle, rim_fraction (float, item)
Outputs: strikes (Strike list), balls (Breps), headroom (tallest rim), report
"""
from cdf.material_processes_1_relief import impact_strikes, impact_summary, rim_headroom, strike_breps

strikes = impact_strikes(layout, thickness, impact_depth, impact_angle, rim_fraction)
balls = strike_breps(strikes)
headroom = rim_headroom(strikes)
report = impact_summary(strikes, thickness)
