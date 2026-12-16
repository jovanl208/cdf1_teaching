# r: numpy, manifold3d==3.5.5, scikit-image==0.24.0
"""The composition: Hokusai's Great Wave rebuilt from one logarithmic spiral.

Inputs:  panel_width, growth, bands, claws, generations, spray (float, item)
Outputs: composition (Composition), guides (each wave's whole spiral, flat),
         eyes (the eyes of the curls), report
"""
from cdf.material_processes_1_wave import great_wave, guide_curves, wave_summary

composition = great_wave(panel_width, growth, int(bands), int(claws), int(generations), int(spray))
guides, eyes = guide_curves(composition)
report = wave_summary(composition)
