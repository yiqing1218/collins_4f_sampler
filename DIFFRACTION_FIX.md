# First-F diffraction correction

The previous natural single-FFT output spacing varied as wavelength*z/(N*dx).
Equal-size PNGs therefore showed different physical windows and misleading
apparent contraction. Removing size labels did not correct this. FFT norm
preservation alone cannot exclude sampling aliasing. Conversely, power leaving
a finite observation window is not a propagation failure.

The default CLI now uses a sequential fixed-grid spectral Fresnel chain with
lenses at F and 3F. This is a changed numerical algorithm, not a claim that the
old single-FFT Collins implementation was validated. Exact ASM remains selectable.
Observations do not modify the propagated source; only lenses and apertures do.
Longitudinal and transverse ASM phase calculations are separated in double
precision before casting to field dtype.

Validation:
- Analytic zero-phase Gaussian first-F radius: 60, 66.3066, 82.3788,
  103.7742, 127.8477, 153.3431 um at z=0,10,20,30,40,50 mm.
- Observation sampling gives the same final field as explicit F/lens/2F/lens/F.
- Binary aperture preserves complex values inside and zeroes the exterior.
- Original 1000x1000 chart, 2 um pixels: first-F central 2 mm field difference
  between padding 8 and 10 is 0.000128137 relative complex L2. This is a local
  first-leg convergence check, not proof of convergence of every 4F plane.
- Original chart full 21-plane run uses CPU, padding 8 (8000x8000), fixed exported
  3000x3000 observation window. Verification run saves previews and power metrics;
  normal configurations additionally save quantitative arrays.

Reproduce:
```
python verify_diffraction.py
python verify_diffraction.py --padding-check
python run_4f_collins.py --config configs/default.json --out outputs/sequential
```

Preview normalization is for visibility only. An arbitrary patterned field has
interference; every local bright fringe need not increase monotonically in size.
