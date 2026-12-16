# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""Spray: one ball impact per bead, struck in the direction the drop travels.

Inputs:  composition, swell (item), ball_radius, impact_depth, impact_angle, rim_fraction (float, item)
Outputs: strikes (Strike list), balls (display), headroom (room the rims need above the clay), report
"""
from cdf.material_processes_1_relief import impact_summary, rim_headroom, strike_breps
from cdf.material_processes_1_wave import spray_strikes

strikes = spray_strikes(composition, swell, ball_radius, impact_depth, impact_angle, rim_fraction)
balls = strike_breps(strikes)
headroom = rim_headroom(strikes)
report = impact_summary(strikes, swell.thickness)
