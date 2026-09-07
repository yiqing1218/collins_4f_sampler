# Verification Results

Verification performed after adding the two new features:

1. virtual-image negative propagation from `lens1_after`;
2. configurable offset circular aperture in the Fourier plane.

## Commands

```bash
PYTHONPATH=. python -m compileall -q src run_4f_collins.py
PYTHONPATH=. pytest -q
PYTHONPATH=. python run_4f_collins.py --config configs/smoke.json --out <baseline_out>
PYTHONPATH=. python run_4f_collins.py --config configs/features_smoke.json --out <features_out>
```

## Results

- Python compile check: PASS
- Test suite: **14 passed**
- Baseline 4F CLI smoke run: PASS
- Feature-enabled CLI smoke run: PASS
- Feature output folders/files: PASS
- Fourier aperture power transmission in smoke case: `0.9725695425`
- Filtered downstream power remains constant (within numerical tolerance) from `z=2f` to `z=4f`: PASS
- Virtual-image branch power relative to the lens/input path in natural sampling: `0.9999997488`
- Downstream filtered propagation branch: `fourier_filtered_piecewise_natural`

## Numerical note

The implementation includes a differentiable Bluestein/Chirp-Z `collins_scaled_grid` for arbitrary output sampling, validated against the direct fixed-grid Collins quadrature at small N, including negative propagation distance.

For a hard Fourier-plane aperture, the default downstream mode is nevertheless `natural`. Attempting to force the unfiltered output sampling can violate the Collins sampling condition near the Fourier plane. The optional `matched_unfiltered` mode therefore checks

\[
R=\frac{N\Delta x_{in}\Delta x_{out}}{\lambda |B|}
\]

and raises an error when `R > 1` instead of silently returning a strongly aliased field.
