# SGD Hologram Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add one phase-only SGD optimizer with an ASM real-image mode and an eyepiece-plus-fixed-pupil custom virtual-image mode.

**Architecture:** A new CLI calls a common optimizer that owns target preparation, phase updates, loss calculation, checkpoints, and outputs. Two pure differentiable forward functions provide the real ASM and custom virtual propagation models while reusing the repository's existing ASM, thin-lens, Collins, and circular-aperture primitives.

**Tech Stack:** Python 3.12+, PyTorch, NumPy, Pillow, pytest

**Spec:** `docs/superpowers/specs/2026-09-09-sgd-hologram-optimization-design.md`

## Global Constraints

- Preserve all existing simulation commands and configuration behavior.
- Optimize one monochrome coherent phase-only hologram for one fixed pupil state.
- Use `torch.optim.SGD`; do not silently substitute Adam.
- Keep quantitative NPY/TIFF values unnormalized; normalize only PNG previews.
- Use explicit physical pixel pitches at all Collins planes.
- Reject invalid virtual geometry and unsafe Collins sampling.
- Do not claim GPU convergence, LCOS calibration, retinal validation, RGB support, or experimental validation.
- Preserve unrelated and pre-existing working-tree changes.

## File Map

- Create `src/optimization_propagation.py`: differentiable real and virtual forward operators plus virtual-image geometry.
- Create `src/optimization_io.py`: target/illumination loading and atomic quantitative output helpers.
- Create `src/optimization.py`: configuration validation, phase-only SGD loop, loss, checkpoints, and run summary.
- Create `optimize_hologram_sgd.py`: CLI entry point.
- Create `configs/optimize_real_asm.json`: reproducible real-image example.
- Create `configs/optimize_virtual_custom.json`: reproducible fixed-pupil virtual-image example.
- Create `tests/test_optimization_propagation.py`: propagation, geometry, mask, sampling, and gradient tests.
- Create `tests/test_optimization.py`: SGD decrease, output contract, and validation tests.
- Modify `README_CN.md`: commands, optical chain, parameters, and validation boundary.

---

### Task 1: Differentiable propagation operators

**Files:**
- Create: `src/optimization_propagation.py`
- Create: `tests/test_optimization_propagation.py`

**Interfaces:**
- Produces: `VirtualImageGeometry`, `derive_virtual_image_geometry(...)`, `propagate_real_asm(...)`, `propagate_virtual_custom(...)`.
- Consumes: `src.asm.angular_spectrum_propagate`, `src.asm.thin_lens_phase`, `src.abcd.propagation_matrix`, `src.collins.collins_scaled_grid`, `src.collins.fixed_grid_sampling_risk`, and `src.optics.circular_aperture_mask`.

- [ ] **Step 1: Write geometry and real-ASM failing tests**

```python
def test_derive_virtual_geometry_uses_thin_lens_equation():
    g = derive_virtual_image_geometry(
        real_image_z_m=0.04,
        eyepiece_z_m=0.08,
        focal_length_m=0.05,
        eye_relief_m=0.02,
    )
    assert math.isclose(g.distance_from_eyepiece_m, 0.2)
    assert math.isclose(g.pupil_to_virtual_m, 0.22)
    assert math.isclose(g.magnification, 5.0)


def test_real_asm_forward_is_differentiable():
    phase = torch.zeros((32, 32), requires_grad=True)
    u = torch.exp(1j * phase)
    out, meta = propagate_real_asm(
        u, wavelength_m=532e-9, dx_m=8e-6,
        distance_m=0.04, propagation_model="paraxial",
    )
    torch.mean(torch.abs(out) ** 2).backward()
    assert phase.grad is not None
    assert torch.isfinite(phase.grad).all()
    assert meta["distance_m"] == 0.04
```

- [ ] **Step 2: Run the focused tests and verify missing imports fail**

Run: `python -m pytest tests/test_optimization_propagation.py -q`

Expected: collection fails because `src.optimization_propagation` does not exist.

- [ ] **Step 3: Implement geometry and real ASM propagation**

Create an immutable dataclass:

```python
@dataclass(frozen=True)
class VirtualImageGeometry:
    object_distance_m: float
    distance_from_eyepiece_m: float
    eye_relief_m: float
    pupil_to_virtual_m: float
    magnification: float
    distance_source: str
```

`derive_virtual_image_geometry` must require `eyepiece_z_m > real_image_z_m`, require `0 < a < f_e` when no override is supplied, calculate `b=f_e*a/(f_e-a)`, and use `pupil_to_virtual_m=eye_relief_m+b`. An explicit positive override sets `distance_source="config_override"` and magnification `b/a`.

`propagate_real_asm` delegates directly to `angular_spectrum_propagate` and returns the field plus metadata containing mode, distance, input/output pitch, and propagation model.

- [ ] **Step 4: Add custom virtual-forward failing tests**

```python
def test_virtual_forward_applies_fixed_offset_pupil_and_negative_total_distance():
    u = torch.ones((32, 32), dtype=torch.complex64, requires_grad=True)
    out, meta, mask = propagate_virtual_custom(
        u,
        wavelength_m=532e-9,
        dx_slm_m=8e-6,
        dx_eyepiece_m=8e-6,
        dx_pupil_m=8e-6,
        dx_virtual_m=8e-6,
        real_image_z_m=0.04,
        eyepiece_z_m=0.08,
        eyepiece_focal_length_m=0.05,
        eye_relief_m=0.02,
        pupil_diameter_m=64e-6,
        pupil_center_x_m=16e-6,
        pupil_center_y_m=-8e-6,
    )
    assert meta["pupil_to_virtual_propagation_m"] == pytest.approx(-0.22)
    assert mask[15, 18] == 1
    assert mask[0, 0] == 0
    torch.mean(torch.abs(out) ** 2).backward()
    assert torch.isfinite(u.grad.real).all()
```

- [ ] **Step 5: Implement scaled-Collins segment propagation and mask application**

Add a private `_scaled_free_space` that constructs `P(z)`, checks

```python
risk = fixed_grid_sampling_risk(n, dx_in_m, dx_out_m, wavelength_m, z_m)
if risk > 1.0:
    raise ValueError(f"unsafe Collins sampling: risk={risk:.3f} > 1")
```

then calls `collins_scaled_grid`. `propagate_virtual_custom` executes SLM-to-eyepiece free space, thin-lens multiplication, eyepiece-to-pupil free space, fixed circular mask multiplication, and pupil-to-virtual free space with the negative total distance. Return the reconstructed field, a complete metadata dictionary, and the sampled pupil mask.

- [ ] **Step 6: Run focused propagation tests**

Run: `python -m pytest tests/test_optimization_propagation.py -q`

Expected: all tests pass.

- [ ] **Step 7: Commit the propagation unit**

```powershell
git add src/optimization_propagation.py tests/test_optimization_propagation.py
git commit -m "feat: add differentiable hologram propagation modes"
```

---

### Task 2: Target and output I/O

**Files:**
- Create: `src/optimization_io.py`
- Create: `tests/test_optimization.py`

**Interfaces:**
- Produces: `load_target_intensity(...)`, `load_illumination_amplitude(...)`, `save_optimization_outputs(...)`, and `save_checkpoint_atomic(...)`.
- Consumes: `src.input_field.make_test_intensity` and quantitative image helpers from `src.io_utils`.

- [ ] **Step 1: Write failing tests for generated/file targets and atomic checkpoints**

```python
def test_target_defaults_to_repository_chart():
    target = load_target_intensity({}, n=32, device=torch.device("cpu"))
    assert target.shape == (32, 32)
    assert target.dtype == torch.float32
    assert 0.0 <= float(target.min()) <= float(target.max()) <= 1.0


def test_atomic_checkpoint_contains_phase_and_iteration(tmp_path):
    path = save_checkpoint_atomic(tmp_path, iteration=7, phase=np.zeros((8, 8), np.float32))
    data = np.load(path)
    assert int(data["iteration"]) == 7
    assert not list(tmp_path.glob("*.tmp.npz"))
```

- [ ] **Step 2: Verify focused tests fail on missing I/O functions**

Run: `python -m pytest tests/test_optimization.py -q`

Expected: collection fails because `src.optimization_io` does not exist.

- [ ] **Step 3: Implement target and illumination loading**

For image targets, use Pillow grayscale conversion and bilinear resize, convert to `[0,1]`, and divide by the maximum only once during loading. For `.npy` illumination amplitude, require a finite, nonnegative `n x n` float array. Default illumination is an all-ones amplitude tensor.

- [ ] **Step 4: Implement atomic checkpoint and final-output writers**

Write checkpoints to `iteration_XXXX.tmp.npz`, close the archive, then call `os.replace(temp_path, final_path)`. Save raw arrays before previews. `save_optimization_outputs` must create the exact directory contract in the spec and write `loss_history.csv`, `config_used.json`, and `summary.json` with UTF-8 JSON.

- [ ] **Step 5: Run focused I/O tests**

Run: `python -m pytest tests/test_optimization.py -q`

Expected: I/O tests pass; optimizer tests added in Task 3 may still fail.

- [ ] **Step 6: Commit the I/O unit**

```powershell
git add src/optimization_io.py tests/test_optimization.py
git commit -m "feat: add hologram optimization data outputs"
```

---

### Task 3: Common phase-only SGD optimizer

**Files:**
- Create: `src/optimization.py`
- Modify: `tests/test_optimization.py`

**Interfaces:**
- Produces: `validate_optimization_config(cfg)`, `amplitude_mse_loss(...)`, and `run_hologram_optimization(cfg, out_dir)`.
- Consumes: all Task 1 propagation interfaces and Task 2 I/O interfaces.

- [ ] **Step 1: Write failing validation and gradient-update tests**

```python
def test_virtual_mode_rejects_eyepiece_outside_virtual_geometry():
    cfg = make_virtual_config()
    cfg["real_image"]["distance_m"] = 0.04
    cfg["eyepiece"]["distance_from_slm_m"] = 0.10
    cfg["eyepiece"]["focal_length_m"] = 0.05
    with pytest.raises(ValueError, match="inside the eyepiece focal length"):
        validate_optimization_config(cfg)


@pytest.mark.parametrize("mode", ["real_asm", "virtual_custom"])
def test_short_sgd_run_reduces_loss_and_writes_outputs(tmp_path, mode):
    cfg = make_smoke_config(mode, iterations=20)
    result = run_hologram_optimization(cfg, tmp_path / mode)
    assert result["final_loss"] < result["initial_loss"]
    assert (tmp_path / mode / "hologram" / "phase_raw.npy").exists()
    assert (tmp_path / mode / "reconstruction" / "intensity_raw.npy").exists()
    assert (tmp_path / mode / "loss_history.csv").exists()
```

- [ ] **Step 2: Run focused tests and verify optimizer imports fail**

Run: `python -m pytest tests/test_optimization.py -q`

Expected: failure because `src.optimization` does not exist.

- [ ] **Step 3: Implement validation and canvas helpers**

Validate mode, dimensions, distances, pixel pitches, SGD options, target gain, and virtual geometry before creating output files. Pad the `n x n` SLM field into a centered `padding_factor*n` canvas and crop the same centered `n x n` reconstruction window for loss and final output.

- [ ] **Step 4: Implement the phase-only SGD loop**

Use deterministic initialization:

```python
generator = torch.Generator(device=device).manual_seed(seed)
phase_parameter = torch.nn.Parameter(
    2.0 * math.pi * torch.rand((n, n), generator=generator, device=device)
)
optimizer = torch.optim.SGD(
    [phase_parameter], lr=learning_rate,
    momentum=momentum, weight_decay=weight_decay,
)
```

For every iteration, wrap the phase, build the phase-only field, pad it, dispatch the selected propagation, crop, compute amplitude MSE plus optional power loss, check that the loss is finite, call `zero_grad`, `backward`, and `step`, and append loss components. Capture iteration zero before updates so `initial_loss` is unambiguous. Save checkpoints only after completed iterations.

- [ ] **Step 5: Save final reconstruction and auditable metadata**

Run one final no-gradient forward pass with the optimized wrapped phase. Save the unpadded hologram phase, cropped target/reconstruction, full configuration, loss history, fixed pupil metadata for virtual mode, geometry source, pixel pitches, timing, seed, device, and explicit validation-boundary notes.

- [ ] **Step 6: Run optimizer tests and tune only deterministic smoke defaults if needed**

Run: `python -m pytest tests/test_optimization.py -q`

Expected: both 20-iteration CPU smoke optimizations have finite gradients, reduce their own defined loss, and write the complete output contract.

- [ ] **Step 7: Commit the optimizer unit**

```powershell
git add src/optimization.py tests/test_optimization.py
git commit -m "feat: optimize phase-only holograms with SGD"
```

---

### Task 4: CLI, example configurations, and documentation

**Files:**
- Create: `optimize_hologram_sgd.py`
- Create: `configs/optimize_real_asm.json`
- Create: `configs/optimize_virtual_custom.json`
- Modify: `README_CN.md`
- Modify: `tests/test_optimization.py`

**Interfaces:**
- Produces: user-facing commands and reproducible smoke configurations.
- Consumes: `run_hologram_optimization(cfg, out_dir)`.

- [ ] **Step 1: Write a failing CLI smoke test**

```python
def test_cli_smoke_creates_summary(tmp_path):
    completed = subprocess.run(
        [sys.executable, "optimize_hologram_sgd.py", "--config", str(config_path), "--out", str(tmp_path / "run")],
        cwd=PROJECT_ROOT, text=True, capture_output=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert (tmp_path / "run" / "summary.json").exists()
```

- [ ] **Step 2: Verify the CLI test fails because the script is missing**

Run: `python -m pytest tests/test_optimization.py::test_cli_smoke_creates_summary -q`

Expected: nonzero subprocess return code because `optimize_hologram_sgd.py` does not exist.

- [ ] **Step 3: Implement the CLI**

Parse required JSON with UTF-8, call `run_hologram_optimization`, and print a concise JSON summary. Return a normal nonzero Python exit on validation or runtime error; do not swallow exceptions.

- [ ] **Step 4: Add two example configurations**

Use small, sampling-safe defaults that complete on CPU. Both configurations share `n`, wavelength, SLM pitch, target, seed, SGD settings, checkpoint interval, and preview settings. The virtual configuration additionally specifies eyepiece position/focal length, eye relief, explicit plane pitches, and one fixed circular pupil.

- [ ] **Step 5: Document commands and physical semantics**

Add a Chinese README section containing the two commands, the exact custom virtual chain, the condition `0 < z_e-z_r < f_e`, the formula `b=f_e*a/(f_e-a)`, the final propagation distance `-(eye_relief+b)`, and the warning that the no-lens negative step is only the apparent virtual-image reconstruction while the eyepiece remains in the gradient graph.

- [ ] **Step 6: Run focused CLI and full regression tests**

Run:

```powershell
python -m pytest tests/test_optimization_propagation.py tests/test_optimization.py -q
python -m pytest -q
```

Expected: all tests pass, including existing tests.

- [ ] **Step 7: Run both example optimizations**

Run:

```powershell
python optimize_hologram_sgd.py --config configs/optimize_real_asm.json --out outputs/optimization_real_smoke
python optimize_hologram_sgd.py --config configs/optimize_virtual_custom.json --out outputs/optimization_virtual_smoke
```

Expected: both commands finish, report finite decreasing loss, and write phase, target, reconstruction, loss history, configuration, and summary files.

- [ ] **Step 8: Inspect results and repository hygiene**

Run:

```powershell
python -m compileall -q src optimize_hologram_sgd.py tests
git diff --check
git status --short
```

Open both final reconstruction PNGs and loss curves or inspect representative raw-array statistics. Confirm no unrelated user file was deleted or overwritten.

- [ ] **Step 9: Commit the user-facing integration**

```powershell
git add optimize_hologram_sgd.py configs/optimize_real_asm.json configs/optimize_virtual_custom.json README_CN.md tests/test_optimization.py
git commit -m "feat: expose real and virtual SGD hologram optimization"
```
