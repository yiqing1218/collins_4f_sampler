# Collins 4F Complex-Field Sampler

For a fresh clone, initialize the submodules with `git submodule update --init --recursive`.
See [Linux server setup](docs/SERVER_SETUP_CN.md) for dependencies and smoke tests.

The CLI now defaults to the corrected `sequential` engine: free space F,
thin lens, free space 2F, thin lens, free space F. The full fixed grid has an
8x guard band by default; only exported fields are cropped to a fixed 3x input
window. Observation planes never crop the propagated state. `paraxial` uses
the spectral Fresnel propagator; `exact` uses ASM. Original single-FFT Collins
behavior is available with `propagation_engine: legacy_collins`.
See the first section of README_CN.md for current behavior; the older feature
descriptions below refer to the legacy implementation.

Physical-coordinate-aware 4F simulation using Collins/LCT propagation.

New optional features:

1. **Virtual-image back propagation** from the field immediately after lens 1 using a negative free-space Collins transform.
2. **Movable offset circular aperture** at any fixed `position_z_m` in `[0, 4f]`, followed by piecewise propagation from its filtered field.
3. **Independent ASM → lens phase → ASM → lens phase → ASM comparison** at the image plane.

The default 4F system uses `f=50 mm`, plane input phase, and stores raw complex/amplitude/intensity arrays with physical coordinates. PNG previews use independent percentile exposure only; raw arrays are unchanged.

Run the baseline:

```bash
python run_4f_collins.py --config configs/default.json --out outputs/default
```

Run both new features:

```bash
python run_4f_collins.py --config configs/features_example.json --out outputs/features
```

Key configuration:

```json
"virtual_image": {
  "enabled": true,
  "distance_from_lens_m": 0.05,
  "output_pixel_pitch_m": null
},
"fourier_aperture": {
  "enabled": true,
  "position_z_m": 0.075,
  "diameter_m": 0.004,
  "center_x_m": 0.0,
  "center_y_m": 0.0,
  "downstream_sampling_mode": "natural"
}
```

Set `input_total_power_w` to calibrate every `intensity_raw/*.npy` value in W/m². Set `display_percentile` (default `99.5`) for independently exposed preview PNGs and `overview_intensity.png`; raw data remain unchanged. Enable `asm_comparison` to write fixed-grid ASM fields and `asm_comparison/comparison.json`; it reports final-plane error after global-phase-only alignment, with no amplitude normalization.

`natural` is the robust default downstream sampling mode after the hard Fourier-plane aperture. `matched_unfiltered` is available only when the Collins sampling-risk criterion is safe; otherwise the program raises an error rather than silently producing aliased fields.

See `README_CN.md` for the full physical and numerical explanation.
