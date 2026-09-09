# SGD Hologram Optimization Design

## Goal

Add a phase-only hologram optimizer with two selectable, directly comparable forward models:

1. `real_asm`: optimize the hologram against a real image reconstructed by angular-spectrum propagation.
2. `virtual_custom`: optimize the hologram against an apparent virtual image reconstructed through an eyepiece, one fixed eye pupil, and pupil-to-virtual-plane back-propagation.

The first version is monochrome, scalar, coherent, and uses one fixed pupil state. It does not model the crystalline LCOS stack, eye lens, retina, aberrations, polarization, or RGB wavelength multiplexing.

## User-facing entry point

Add a new command without changing the behavior of `run_4f_collins.py`:

```powershell
python optimize_hologram_sgd.py --config configs/optimize_real_asm.json --out outputs/optimization_real
python optimize_hologram_sgd.py --config configs/optimize_virtual_custom.json --out outputs/optimization_virtual
```

Both configurations select the forward model with:

```json
"optimization": {
  "mode": "real_asm"
}
```

or:

```json
"optimization": {
  "mode": "virtual_custom"
}
```

Both modes share the target, SLM, optimizer, logging, and output definitions so their results can be compared without hidden preprocessing differences.

## Modules

### `src/optimization.py`

Owns the common optimization workflow:

- load or generate the target intensity;
- construct the illumination amplitude;
- initialize the trainable phase;
- dispatch to the selected forward model;
- calculate the reconstruction loss;
- update the phase with `torch.optim.SGD`;
- checkpoint and save quantitative outputs.

The trainable parameter is an unconstrained real tensor `phase_parameter`. The displayed phase is wrapped into the phase-only interval with:

```python
phase = torch.remainder(phase_parameter, 2.0 * math.pi)
u_slm = illumination_amplitude * torch.exp(1j * phase)
```

Wrapping preserves a phase-only LCOS-SLM model. Phase quantization is outside the first-version scope.

### `src/optimization_propagation.py`

Contains small differentiable forward operators with no file I/O:

- `propagate_real_asm(...)`
- `propagate_virtual_custom(...)`
- `virtual_image_distance(...)`

Returning the complex reconstructed field keeps intensity conversion and loss calculation common to both modes.

### `src/optimization_io.py`

Loads target images and saves phase, intensity, loss history, configuration, and summary data. Quantitative arrays are saved without display normalization. PNG normalization is used only for visualization and is recorded in the summary.

### `optimize_hologram_sgd.py`

Parses `--config` and `--out`, calls the optimizer, prints progress, and reports the final result. It does not duplicate optical calculations.

## Input and target contract

The target is a square 2D intensity distribution with values in `[0,1]`.

- If `target.image_path` is supplied, load the image as grayscale, resize it to `n x n`, convert to float, and normalize its maximum to one.
- If it is omitted, use the repository's deterministic `make_test_intensity(n)` target.
- The target physical pixel pitch is the reconstruction-plane pixel pitch.

Illumination is a uniform amplitude by default. The first version also permits `illumination.amplitude_path` for a square amplitude array matching the SLM size. Illumination power normalization is not mixed with per-iteration target normalization.

## Forward model 1: real image by ASM

For wavelength `lambda`, SLM pixel pitch `dx`, and configured real-image distance `z_r`:

```text
U_S = A_illum exp(i phi)
U_R = ASM(U_S, lambda, dx, z_r)
I_R = |U_R|^2
```

The implementation reuses `src.asm.angular_spectrum_propagate`. The propagation model is configurable as `paraxial` or `exact`. The default is `paraxial` for speed and consistency with the Collins paraxial model.

The propagation operates on a centered zero-padded computational canvas. Only the centered `n x n` target window contributes to image loss; the full padded field is retained throughout propagation.

## Forward model 2: custom virtual image with eyepiece and pupil

Coordinate convention:

- SLM plane: `z = 0`.
- Real-image reference plane: `z = z_r`.
- Eyepiece plane: `z = z_e`, with `a = z_e - z_r`.
- Pupil plane: `z = z_p = z_e + d`, where `d` is the eye relief.
- Apparent virtual-image plane: `z = z_v = z_e - b`.

Required physical condition:

```text
0 < a < f_e
```

The eyepiece produces a virtual image at distance:

```text
b = f_e * a / (f_e - a)
```

with geometrical magnification:

```text
m = b / a = f_e / (f_e - a)
```

The differentiable forward chain is:

```text
U_S  = A_illum exp(i phi)
U_E- = Collins(U_S, M_S_to_E)
U_E+ = U_E- * L(f_e)
U_P  = Collins(U_E+, P(d))
U_PM = U_P * pupil_mask
U_V  = Collins(U_PM, P(-(d + b)))
I_V  = |U_V|^2
```

`M_S_to_E` is free-space propagation from the SLM to the eyepiece in the first version. It is represented as an ABCD propagation matrix so a future relay can replace it without changing the optimizer interface.

The final negative propagation deliberately contains no lens phase. It is an apparent-image back-projection of the pupil-sampled outgoing wavefront, not physical reverse propagation through the eyepiece. The eyepiece remains in the forward computation graph, so automatic differentiation includes its conjugate/adjoint action when gradients return to the SLM.

The pupil mask is a fixed circular amplitude aperture defined by diameter and physical `(x,y)` center on the pupil-plane grid. The implementation reuses `src.optics.circular_aperture_mask`.

The pupil-to-virtual distance is `d + b`, not only `b`. A configuration may explicitly set `virtual_image.distance_from_eyepiece_m`; when omitted it is calculated from `a` and `f_e`. If explicitly set, the summary records that the lens equation was overridden.

## Collins sampling

Use `src.collins.collins_scaled_grid` for the custom propagation so every segment remains differentiable and each plane has an explicit physical pixel pitch.

The configuration specifies:

- SLM pixel pitch;
- eyepiece-plane pixel pitch;
- pupil-plane pixel pitch;
- virtual-image target pixel pitch.

The pupil mask is sampled using the actual pupil-plane pitch returned by the propagation metadata. Natural-grid propagation is not used implicitly because its plane-dependent pitch could silently change pupil diameter and target scale.

Every nonzero-`B` segment must pass the existing Collins sampling-risk check. Unsafe configurations fail with an actionable error rather than returning aliased images. The computational field must be zero-padded before propagation, and convergence should be checked by increasing padding or canvas size.

## Loss and SGD update

The first-version image loss compares amplitude, which is generally better conditioned than raw coherent intensity:

```text
L_image = mean((sqrt(I_recon + eps) - sqrt(I_target + eps))^2)
```

An optional power term prevents good-looking results that deliver negligible energy through the fixed pupil:

```text
L_power = (mean(I_recon) - target_mean_intensity)^2
L_total = L_image + power_weight * L_power
```

No per-iteration or per-pupil peak normalization is allowed. A single scalar target gain may be configured, and its value is saved.

Optimization uses `torch.optim.SGD` with configurable learning rate, momentum, weight decay, iteration count, initialization seed, and checkpoint interval. Defaults favor a stable smoke run rather than claiming production-quality convergence.

## Configuration structure

Both example configurations include these top-level sections:

```json
{
  "n": 256,
  "wavelength_m": 5.32e-7,
  "pixel_pitch_m": 6.4e-6,
  "padding_factor": 2,
  "device": "auto",
  "target": {},
  "illumination": {},
  "optimization": {},
  "real_image": {},
  "eyepiece": {},
  "pupil": {},
  "virtual_image": {}
}
```

`real_asm` ignores eyepiece, pupil, and virtual-image sections after validating that they are not required. `virtual_custom` requires all three.

## Outputs

Each run writes:

```text
config_used.json
summary.json
loss_history.csv
hologram/
  phase_raw.npy
  phase.png
reconstruction/
  complex_field.npy
  intensity_raw.npy
  intensity_float32.tiff
  intensity.png
target/
  intensity_raw.npy
  intensity.png
checkpoints/
  iteration_XXXX.npz
```

`summary.json` records the propagation mode, geometry, pixel pitches, pupil state, loss definition, initial/final loss, run time, device, seed, and whether the virtual distance was calculated or overridden.

Checkpoint writes are atomic: write a temporary file in the output directory and rename it after completion. Resume is outside the first-version scope; checkpoints are diagnostic and recoverable phase snapshots.

## Validation and errors

Configuration validation rejects:

- nonpositive wavelength, pixel pitch, focal length, propagation distance, pupil diameter, or iteration count;
- `padding_factor < 1`;
- `z_e <= z_r`;
- `z_e - z_r >= f_e` when virtual distance is derived;
- a pupil that does not intersect the computational pupil grid;
- mismatched target or illumination shapes;
- unsafe Collins fixed-grid sampling;
- unknown mode, propagation model, or optimizer option.

## Tests

Add focused CPU tests using small arrays:

1. ASM mode returns the expected shape and finite complex values.
2. Virtual-distance and magnification formulas match the thin-lens equation.
3. The custom forward model applies the fixed offset pupil and blocks all samples outside it.
4. Gradients from both modes reach the phase tensor and remain finite.
5. A deterministic short SGD run reduces reconstruction loss in both modes.
6. Invalid virtual-image geometry is rejected.
7. Pupil-to-virtual propagation uses `-(eye_relief + b)`.
8. CLI smoke runs create all required quantitative files and metadata.

Full-resolution GPU convergence, experimental LCOS calibration, and human-eye retinal validation are explicitly not established by these CPU tests.

## Compatibility and change boundaries

- Existing simulation commands and configuration files keep their current behavior.
- Existing user modifications in `src/asm.py`, `src/pipeline.py`, `run_4f_collins.py`, README files, configurations, and generated outputs are preserved.
- New optimization code calls existing optical primitives through their public functions and does not rewrite the current simulation pipeline.
- Documentation will describe the two optimization modes and their physical limitations without claiming experimental validation.
