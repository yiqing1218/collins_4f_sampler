# Collins 4F Complex-Field Sampler

Physical-coordinate-aware 4F simulation using Collins/LCT propagation.

New optional features:

1. **Virtual-image back propagation** from the field immediately after lens 1 using a negative free-space Collins transform.
2. **Movable offset circular aperture** at any fixed `position_z_m` in `[0, 4f]`, followed by piecewise propagation from its filtered field.
3. **Independent ASM → lens phase → ASM → lens phase → ASM comparison** at the image plane.

The default 4F system uses `f=50 mm`, plane input phase, no per-frame amplitude normalization, and stores raw complex/amplitude/phase arrays with physical coordinates.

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

Set `input_total_power_w` to calibrate every `intensity_raw/*.npy` value in W/m². `overview_intensity_physical.png` uses one common physical axis across all planes, preserving their simulated FOV proportions. Enable `asm_comparison` to write fixed-grid ASM fields and `asm_comparison/comparison.json`; it reports final-plane error after global-phase-only alignment, with no amplitude normalization.

`natural` is the robust default downstream sampling mode after the hard Fourier-plane aperture. `matched_unfiltered` is available only when the Collins sampling-risk criterion is safe; otherwise the program raises an error rather than silently producing aliased fields.

See `README_CN.md` for the full physical and numerical explanation.
