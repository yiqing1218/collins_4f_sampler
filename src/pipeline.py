from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from .abcd import (
    four_f_matrix_between_z,
    four_f_matrix_at_z,
    propagation_matrix,
    sample_positions,
)
from .asm import angular_spectrum_propagate, thin_lens_phase
from .collins import collins_natural_grid, collins_scaled_grid, fixed_grid_sampling_risk, natural_output_pitch
from .input_field import make_initial_field
from .io_utils import (
    array_to_uint16_percentile,
    phase_to_uint16,
    save_float32_tiff,
    save_gray_png16,
    save_overview_uint16,
)
from .optics import circular_aperture_mask


def resolve_device(requested: str) -> torch.device:
    requested = str(requested).lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("config requests CUDA, but torch.cuda.is_available() is False")
    return torch.device(requested)


def plane_label(z: float, f: float, tol: float = 1e-10) -> str:
    if abs(z) <= tol:
        return "input_plane"
    if abs(z - f) <= tol:
        return "lens1_after"
    if abs(z - 2.0 * f) <= tol:
        return "fourier_plane"
    if abs(z - 3.0 * f) <= tol:
        return "lens2_after"
    if abs(z - 4.0 * f) <= tol:
        return "image_plane"
    return "intermediate"


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _stem(index: int, z_m: float) -> str:
    return f"{index:02d}_z{1e3 * float(z_m):06.1f}mm"


def _power(amplitude: np.ndarray, dx_m: float) -> float:
    return float(np.sum(np.square(amplitude, dtype=np.float64)) * (float(dx_m) ** 2))


def _carrier_like(u: torch.Tensor, wavelength: float, distance_m: float) -> torch.Tensor:
    phase = (2.0 * math.pi / float(wavelength)) * float(distance_m)
    return torch.exp(torch.tensor(1j * phase, device=u.device, dtype=u.dtype))


def _direct_input_to_z(
    u0: torch.Tensor,
    z: float,
    f: float,
    wavelength: float,
    dx0: float,
    *,
    output_dx_m: float | None = None,
):
    M = four_f_matrix_at_z(float(z), f)
    A, B, C, D = (float(M[0, 0]), float(M[0, 1]), float(M[1, 0]), float(M[1, 1]))
    if output_dx_m is None:
        u, meta = collins_natural_grid(
            u0,
            wavelength=wavelength,
            dx_in=dx0,
            A=A,
            B=B,
            C=C,
            D=D,
        )
    else:
        output_dx = float(output_dx_m)
        if abs(B) > 1e-12:
            risk = fixed_grid_sampling_risk(int(u0.shape[-1]), dx0, output_dx, wavelength, B)
            if risk > 1.0:
                raise ValueError(
                    f"fixed-grid Collins sampling is unsafe at z={z*1e3:.3f} mm "
                    f"(risk={risk:.3f} > 1). Increase pixel_pitch_m, reduce sample_count, or use natural sampling."
                )
        u, meta = collins_scaled_grid(
            u0,
            wavelength=wavelength,
            dx_in=dx0,
            dx_out=output_dx,
            A=A,
            B=B,
            C=C,
            D=D,
        )
    if float(z) != 0.0:
        u = u * _carrier_like(u, wavelength, float(z))
    return u, meta, (A, B, C, D)


def _target_dx_from_input(n: int, z: float, f: float, wavelength: float, dx0: float) -> float:
    M = four_f_matrix_at_z(float(z), f)
    B = float(M[0, 1])
    if abs(B) <= 1e-12:
        return float(dx0)
    return natural_output_pitch(n, dx0, wavelength, B)


def _field_arrays(u: torch.Tensor):
    u_np = u.detach().cpu().numpy().astype(np.complex64, copy=False)
    amp = np.abs(u_np).astype(np.float32, copy=False)
    phase = np.angle(u_np).astype(np.float32, copy=False)
    return u_np, amp, phase


def _save_branch_field(
    directory: Path,
    u: torch.Tensor,
    *,
    dx_m: float,
    save_complex: bool = True,
    prefix: str = "",
) -> tuple[Path, Path, float, float]:
    directory.mkdir(parents=True, exist_ok=True)
    u_np, amp, phase = _field_arrays(u)
    p = f"{prefix}_" if prefix else ""
    amp_path = directory / f"{p}amplitude_raw.npy"
    intensity_path = directory / f"{p}intensity_raw.npy"
    phase_path = directory / f"{p}phase_raw.npy"
    np.save(amp_path, amp)
    np.save(intensity_path, np.square(amp, dtype=np.float32))
    np.save(phase_path, phase)
    save_float32_tiff(amp, directory / f"{p}amplitude_float32.tiff")
    save_float32_tiff(np.square(amp, dtype=np.float32), directory / f"{p}intensity_float32.tiff")
    if save_complex:
        np.save(directory / f"{p}complex_field.npy", u_np)
    x = (np.arange(u.shape[-1], dtype=np.float64) - (u.shape[-1] // 2)) * float(dx_m)
    np.save(directory / f"{p}x_m.npy", x)
    return amp_path, phase_path, float(amp.max()), _power(amp, dx_m)


def _pad_centered_field(u: torch.Tensor, factor: int) -> torch.Tensor:
    """Zero-pad a square field symmetrically for optional ASM guard bands."""
    factor = int(factor)
    if factor < 1:
        raise ValueError("ASM padding_factor must be >= 1")
    if factor == 1:
        return u.clone()
    n = int(u.shape[-1])
    padded_n = n * factor
    start = (padded_n - n) // 2
    out = torch.zeros((padded_n, padded_n), dtype=u.dtype, device=u.device)
    out[start:start + n, start:start + n] = u
    return out


def _crop_centered_field(u: torch.Tensor, n: int) -> torch.Tensor:
    start = (int(u.shape[-1]) - int(n)) // 2
    return u[start:start + n, start:start + n].clone()


def _run_asm_4f_comparison(
    *,
    u0: torch.Tensor,
    positions: np.ndarray,
    n: int,
    wavelength_m: float,
    dx_m: float,
    focal_length_m: float,
    aperture_enabled: bool,
    aperture_z_m: float,
    aperture_diameter_m: float,
    aperture_center_x_m: float,
    aperture_center_y_m: float,
    padding_factor: int,
    propagation_model: str,
    out_dir: Path,
    collins_image: np.ndarray,
) -> dict[str, Any]:
    """Run ASM-lens-ASM-lens-ASM on a fixed grid and save a direct end-plane check."""
    asm_dir = out_dir / "asm_comparison"
    complex_dir = asm_dir / "complex_field"
    amp_dir = asm_dir / "amplitude_raw"
    intensity_dir = asm_dir / "intensity_raw"
    phase_dir = asm_dir / "phase_raw"
    coord_dir = asm_dir / "coordinates"
    for directory in [complex_dir, amp_dir, intensity_dir, phase_dir, coord_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    u = _pad_centered_field(u0, padding_factor)
    padded_n = int(u.shape[-1])
    lens = thin_lens_phase(
        padded_n,
        wavelength_m=wavelength_m,
        dx_m=dx_m,
        focal_length_m=focal_length_m,
        device=u.device,
        dtype=u.dtype,
    )
    aperture_mask = None
    if aperture_enabled:
        aperture_mask = circular_aperture_mask(
            padded_n,
            dx_m=dx_m,
            diameter_m=aperture_diameter_m,
            center_x_m=aperture_center_x_m,
            center_y_m=aperture_center_y_m,
            device=u.device,
            dtype=torch.float32,
        ).to(dtype=u.dtype)

    targets = {round(float(z), 14): idx for idx, z in enumerate(positions)}
    f1_z = round(float(focal_length_m), 14)
    f2_z = round(3.0 * float(focal_length_m), 14)
    events = {0.0, f1_z, f2_z, round(4.0 * float(focal_length_m), 14)}
    events.update(round(float(z), 14) for z in positions)
    if aperture_enabled:
        events.add(round(float(aperture_z_m), 14))
    current_z = 0.0
    asm_fields: dict[int, np.ndarray] = {}
    tol = 1e-12
    for event_z in sorted(events):
        if event_z < current_z - tol:
            raise RuntimeError("ASM event ordering is invalid")
        if event_z > current_z + tol:
            u = angular_spectrum_propagate(
                u, wavelength_m=wavelength_m, dx_m=dx_m, distance_m=event_z - current_z,
                model=propagation_model,
            )
        current_z = event_z
        if abs(event_z - f1_z) <= tol or abs(event_z - f2_z) <= tol:
            u = u * lens
        if aperture_enabled and abs(event_z - round(float(aperture_z_m), 14)) <= tol:
            u = u * aperture_mask
        target_index = targets.get(round(event_z, 14))
        if target_index is not None:
            field = _crop_centered_field(u, n)
            field_np, amplitude, phase = _field_arrays(field)
            stem = _stem(target_index, positions[target_index])
            np.save(complex_dir / f"{stem}.npy", field_np)
            np.save(amp_dir / f"{stem}.npy", amplitude)
            np.save(intensity_dir / f"{stem}.npy", np.square(amplitude, dtype=np.float32))
            np.save(phase_dir / f"{stem}.npy", phase)
            np.save(coord_dir / f"{stem}_x_m.npy", (np.arange(n, dtype=np.float64) - (n // 2)) * dx_m)
            asm_fields[target_index] = field_np

    image_index = len(positions) - 1
    asm_image = asm_fields[image_index]
    collins = np.asarray(collins_image, dtype=np.complex64)
    overlap = np.sum(np.conj(collins) * asm_image, dtype=np.complex128)
    global_phase_rad = float(np.angle(overlap))
    # Minimize ||U_Collins - exp(i*phi) U_ASM||.  With
    # overlap=<U_Collins, U_ASM>, the optimum is phi=-arg(overlap).
    asm_phase_aligned = asm_image * np.exp(-1j * global_phase_rad)
    difference = collins - asm_phase_aligned
    collins_power = _power(np.abs(collins).astype(np.float32), dx_m)
    asm_power = _power(np.abs(asm_image).astype(np.float32), dx_m)
    comparison = {
        "enabled": True,
        "method": "ASM-lens_phase-ASM-lens_phase-ASM",
        "propagation_model": propagation_model,
        "padding_factor": int(padding_factor),
        "fixed_grid_pixel_pitch_m": float(dx_m),
        "fixed_grid_field_width_m": float(n * dx_m),
        "comparison_plane": "image_plane_z_4f",
        "global_phase_alignment_rad": global_phase_rad,
        "relative_complex_l2_error_after_global_phase_alignment": float(
            np.linalg.norm(difference.ravel()) / np.linalg.norm(collins.ravel())
        ),
        "collins_image_total_power_w": collins_power,
        "asm_image_total_power_w": asm_power,
        "power_ratio_asm_over_collins": asm_power / collins_power if collins_power > 0.0 else float("nan"),
        "note": "Only one global phase is removed for complex-field comparison; neither field nor intensity is amplitude-normalized.",
    }
    with open(asm_dir / "comparison.json", "w", encoding="utf-8") as fh:
        json.dump(comparison, fh, indent=2, ensure_ascii=False)
    return comparison


def _write_branch_png(directory: Path, amp_path: Path, phase_path: Path, percentile: float, prefix: str = "") -> None:
    p = f"{prefix}_" if prefix else ""
    amp = np.load(amp_path)
    phase = np.load(phase_path)
    save_gray_png16(array_to_uint16_percentile(amp, percentile=percentile), directory / f"{p}amplitude.png")
    save_gray_png16(phase_to_uint16(phase), directory / f"{p}phase.png")


def run_simulation(cfg: Dict[str, Any], out_dir: str | Path) -> Dict[str, Any]:
    """Run a physical-coordinate-aware ideal 4F Collins simulation.

    Optional extensions:
      1. Back-propagate the field immediately after lens 1 to a virtual-image
         plane using a negative free-space Collins transform.
      2. Apply an offset circular aperture in the Fourier plane. Downstream
         planes are then propagated piecewise from the filtered Fourier field
         using a differentiable scaled Collins transform, while retaining the
         physical output pitch of the unfiltered direct 4F trajectory.

    Quantitative amplitude data are never normalized or log-scaled.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    amp_png_dir = out_dir / "amplitude_png"
    intensity_png_dir = out_dir / "intensity_png"
    amp_raw_dir = out_dir / "amplitude_raw"
    amp_tif_dir = out_dir / "amplitude_float32_tiff"
    intensity_raw_dir = out_dir / "intensity_raw"
    intensity_tif_dir = out_dir / "intensity_float32_tiff"
    phase_png_dir = out_dir / "phase_png"
    phase_raw_dir = out_dir / "phase_raw"
    complex_dir = out_dir / "complex_field"
    coord_dir = out_dir / "coordinates"
    input_dir = out_dir / "input"
    for d in [
        amp_png_dir, intensity_png_dir, amp_raw_dir, amp_tif_dir, intensity_raw_dir, intensity_tif_dir,
        phase_png_dir, phase_raw_dir, complex_dir, coord_dir, input_dir,
    ]:
        d.mkdir(parents=True, exist_ok=True)

    n = int(cfg.get("n", 1000))
    wl = float(cfg.get("wavelength_m", 532e-9))
    dx0 = float(cfg.get("pixel_pitch_m", 2.0e-6))
    f = float(cfg.get("focal_length_m", 50e-3))
    count = int(cfg.get("sample_count", 21))
    save_raw_complex = bool(cfg.get("save_raw_complex", True))
    save_overview = bool(cfg.get("save_overview", True))
    display_percentile = float(cfg.get("display_percentile", 99.5))
    sampling_grid_mode = str(cfg.get("sampling_grid_mode", "natural")).lower()
    input_total_power_w = float(cfg.get("input_total_power_w", 1.0e-3))
    device = resolve_device(cfg.get("device", "auto"))

    virtual_cfg = dict(cfg.get("virtual_image", {}) or {})
    virtual_enabled = bool(virtual_cfg.get("enabled", False))
    virtual_distance = float(virtual_cfg.get("distance_from_lens_m", f))
    virtual_dx_cfg = virtual_cfg.get("output_pixel_pitch_m", None)

    # ``fourier_aperture`` remains a compatible configuration name.  Its
    # optional position_z_m turns it into a general movable spatial aperture.
    aperture_cfg = dict(cfg.get("circular_aperture", cfg.get("fourier_aperture", {})) or {})
    aperture_enabled = bool(aperture_cfg.get("enabled", False))
    aperture_diameter = float(aperture_cfg.get("diameter_m", 2.0e-3))
    aperture_cx = float(aperture_cfg.get("center_x_m", 0.0))
    aperture_cy = float(aperture_cfg.get("center_y_m", 0.0))
    aperture_z = float(aperture_cfg.get("position_z_m", 2.0 * f))
    aperture_downstream_sampling = str(aperture_cfg.get("downstream_sampling_mode", "natural")).lower()
    if aperture_downstream_sampling not in {"fixed", "natural", "matched_unfiltered"}:
        raise ValueError("fourier_aperture.downstream_sampling_mode must be fixed, natural, or matched_unfiltered")

    if n < 32:
        raise ValueError("n must be >= 32")
    if wl <= 0 or dx0 <= 0 or f <= 0:
        raise ValueError("wavelength, pixel pitch and focal length must be positive")
    if input_total_power_w <= 0.0 or not math.isfinite(input_total_power_w):
        raise ValueError("input_total_power_w must be finite and positive")
    if count < 2:
        raise ValueError("sample_count must be >= 2")
    if sampling_grid_mode not in {"fixed", "natural"}:
        raise ValueError("sampling_grid_mode must be 'fixed' or 'natural'")
    if not 0.0 < display_percentile <= 100.0:
        raise ValueError("display_percentile must lie in (0, 100]")
    if virtual_enabled and virtual_distance <= 0.0:
        raise ValueError("virtual_image.distance_from_lens_m must be positive")
    if aperture_enabled and aperture_diameter <= 0.0:
        raise ValueError("fourier_aperture.diameter_m must be positive")
    if aperture_enabled and not (0.0 <= aperture_z <= 4.0 * f):
        raise ValueError("fourier_aperture.position_z_m must lie inside [0, 4f]")

    asm_cfg = dict(cfg.get("asm_comparison", {}) or {})
    asm_enabled = bool(asm_cfg.get("enabled", False))
    asm_padding_factor = int(asm_cfg.get("padding_factor", 1))
    asm_propagation_model = str(asm_cfg.get("propagation_model", "exact")).lower()
    if asm_enabled and asm_padding_factor < 1:
        raise ValueError("asm_comparison.padding_factor must be >= 1")
    if asm_enabled and asm_propagation_model not in {"exact", "paraxial"}:
        raise ValueError("asm_comparison.propagation_model must be 'exact' or 'paraxial'")

    relative_intensity, initial_phase, u0 = make_initial_field(n, device=device)
    relative_power = float(torch.sum(relative_intensity.to(torch.float64)).item() * (dx0 ** 2))
    irradiance_scale = input_total_power_w / relative_power
    intensity = relative_intensity * irradiance_scale
    u0 = u0 * math.sqrt(irradiance_scale)
    input_intensity = intensity.detach().cpu().numpy().astype(np.float32, copy=False)
    input_amplitude = np.sqrt(input_intensity, dtype=np.float32)
    input_phase_np = initial_phase.detach().cpu().numpy().astype(np.float32, copy=False)
    np.save(input_dir / "initial_intensity.npy", input_intensity)
    np.save(input_dir / "initial_intensity_w_per_m2.npy", input_intensity)
    np.save(input_dir / "initial_pattern_relative_intensity.npy", relative_intensity.detach().cpu().numpy().astype(np.float32))
    np.save(input_dir / "initial_amplitude.npy", input_amplitude)
    np.save(input_dir / "initial_phase.npy", input_phase_np)
    save_float32_tiff(input_amplitude, input_dir / "initial_amplitude_float32.tiff")
    if save_raw_complex:
        np.save(input_dir / "initial_complex_field.npy", u0.detach().cpu().numpy().astype(np.complex64))

    positions = sample_positions(f, count=count)
    rows: list[dict[str, Any]] = []
    amp_paths: list[Path] = []
    phase_paths: list[Path] = []
    labels: list[str] = []
    input_power = _power(input_amplitude, dx0)
    image_plane_field: np.ndarray | None = None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Cache lens-1-after for the virtual-image branch.
    u_lens1 = None
    lens1_dx = None
    if virtual_enabled:
        u_lens1, lens1_meta, _ = _direct_input_to_z(
            u0, f, f, wl, dx0, output_dx_m=dx0 if sampling_grid_mode == "fixed" else None
        )
        lens1_dx = float(lens1_meta["dx_out_m"])

    # Cache and filter the configured aperture plane once.  It becomes the
    # source for every downstream plane, preventing cumulative propagation
    # error even when the aperture is not located at the Fourier plane.
    u_aperture_before = None
    u_aperture_after = None
    aperture_dx = natural_output_pitch(n, dx0, wl, f)
    filter_info: dict[str, Any] = {"enabled": aperture_enabled}
    filter_amp_paths: list[tuple[Path, Path, str]] = []
    if aperture_enabled:
        filter_dir = out_dir / "fourier_filter"
        filter_dir.mkdir(parents=True, exist_ok=True)
        u_aperture_before, aperture_meta, _ = _direct_input_to_z(
            u0, aperture_z, f, wl, dx0, output_dx_m=dx0 if sampling_grid_mode == "fixed" else None
        )
        aperture_dx = float(aperture_meta["dx_out_m"])
        if asm_enabled:
            required_asm_padding = int(math.ceil(aperture_dx / dx0 - 1e-12))
            if asm_padding_factor < required_asm_padding:
                raise ValueError(
                    "asm_comparison.padding_factor is too small to represent the Collins aperture-plane "
                    f"field of view (need >= {required_asm_padding}, got {asm_padding_factor})."
                )
        mask = circular_aperture_mask(
            n,
            dx_m=aperture_dx,
            diameter_m=aperture_diameter,
            center_x_m=aperture_cx,
            center_y_m=aperture_cy,
            device=device,
            dtype=torch.float32,
        )
        u_aperture_after = u_aperture_before * mask.to(dtype=u_aperture_before.dtype)
        np.save(filter_dir / "mask.npy", mask.detach().cpu().numpy().astype(np.float32))
        save_gray_png16((mask.detach().cpu().numpy().astype(np.uint16) * 65535), filter_dir / "mask.png")
        before_amp, before_phase, before_max, before_power = _save_branch_field(
            filter_dir, u_aperture_before, dx_m=aperture_dx, save_complex=True, prefix="before_filter"
        )
        after_amp, after_phase, after_max, after_power = _save_branch_field(
            filter_dir, u_aperture_after, dx_m=aperture_dx, save_complex=True, prefix="after_filter"
        )
        # Short aliases are convenient for downstream analysis scripts.
        np.save(filter_dir / "before_filter_complex.npy", u_aperture_before.detach().cpu().numpy().astype(np.complex64))
        np.save(filter_dir / "after_filter_complex.npy", u_aperture_after.detach().cpu().numpy().astype(np.complex64))
        filter_amp_paths.extend([
            (before_amp, before_phase, "before_filter"),
            (after_amp, after_phase, "after_filter"),
        ])
        filter_info = {
            "enabled": True,
            "diameter_m": aperture_diameter,
            "center_x_m": aperture_cx,
            "center_y_m": aperture_cy,
            "position_z_m": aperture_z,
            "position_z_mm": aperture_z * 1e3,
            "aperture_plane_pixel_pitch_m": aperture_dx,
            "aperture_plane_field_width_m": n * aperture_dx,
            "fourier_plane_pixel_pitch_m": aperture_dx if abs(aperture_z - 2.0 * f) <= 1e-12 else None,
            "fourier_plane_field_width_m": n * aperture_dx if abs(aperture_z - 2.0 * f) <= 1e-12 else None,
            "power_before": before_power,
            "power_after": after_power,
            "power_transmission": after_power / before_power if before_power > 0 else float("nan"),
            "downstream_sampling_mode": aperture_downstream_sampling,
        }
        with open(filter_dir / "metadata.json", "w", encoding="utf-8") as fh:
            json.dump(filter_info, fh, indent=2, ensure_ascii=False)

    # Main 21-plane trajectory.
    for idx, z in enumerate(positions):
        zf = float(z)
        M_total = four_f_matrix_at_z(zf, f)
        A, B, C, D = (float(M_total[0, 0]), float(M_total[0, 1]), float(M_total[1, 0]), float(M_total[1, 1]))
        filter_applied = bool(aperture_enabled and zf >= aperture_z - 1e-12)

        _sync(device)
        t0 = time.perf_counter()
        if not filter_applied:
            u, meta, _ = _direct_input_to_z(
                u0, zf, f, wl, dx0, output_dx_m=dx0 if sampling_grid_mode == "fixed" else None
            )
            branch = f"direct_input_collins_{sampling_grid_mode}_grid"
        elif abs(zf - aperture_z) <= 1e-12:
            assert u_aperture_after is not None
            u = u_aperture_after.clone()
            target_dx = aperture_dx
            meta = {
                "dx_out_m": target_dx,
                "field_width_m": n * target_dx,
            }
            branch = "aperture_filtered_piecewise_natural"
        else:
            assert u_aperture_after is not None
            M_seg = four_f_matrix_between_z(aperture_z, zf, f)
            As, Bs, Cs, Ds = (float(M_seg[0, 0]), float(M_seg[0, 1]), float(M_seg[1, 0]), float(M_seg[1, 1]))
            if aperture_downstream_sampling == "natural":
                # The hard Fourier-plane aperture breaks the single global ABCD
                # system.  A fresh natural-grid Collins transform is numerically
                # stable and power-preserving for each downstream segment.
                u, meta = collins_natural_grid(
                    u_aperture_after,
                    wavelength=wl,
                    dx_in=aperture_dx,
                    A=As,
                    B=Bs,
                    C=Cs,
                    D=Ds,
                )
                branch = "aperture_filtered_piecewise_natural"
            else:
                target_dx = dx0 if sampling_grid_mode == "fixed" else _target_dx_from_input(n, zf, f, wl, dx0)
                risk = fixed_grid_sampling_risk(n, aperture_dx, target_dx, wl, Bs)
                if risk > 1.0:
                    raise ValueError(
                        f"matched_unfiltered Collins sampling is unsafe at z={zf*1e3:.1f} mm "
                        f"(risk={risk:.3f} > 1). Use downstream_sampling_mode='natural'."
                    )
                u, meta = collins_scaled_grid(
                    u_aperture_after,
                    wavelength=wl,
                    dx_in=aperture_dx,
                    dx_out=target_dx,
                    A=As,
                    B=Bs,
                    C=Cs,
                    D=Ds,
                )
                branch = "aperture_filtered_piecewise_fixed_grid" if sampling_grid_mode == "fixed" else "aperture_filtered_piecewise_matched"
            u = u * _carrier_like(u, wl, zf - aperture_z)
        _sync(device)
        latency_ms = (time.perf_counter() - t0) * 1e3

        dx_out = float(meta["dx_out_m"])
        width_m = float(meta["field_width_m"])
        u_np, amplitude, phase = _field_arrays(u)
        stem = _stem(idx, zf)

        amp_npy = amp_raw_dir / f"{stem}.npy"
        intensity_npy = intensity_raw_dir / f"{stem}.npy"
        phase_npy = phase_raw_dir / f"{stem}.npy"
        np.save(amp_npy, amplitude)
        np.save(intensity_npy, np.square(amplitude, dtype=np.float32))
        np.save(phase_npy, phase)
        x_coords = (np.arange(n, dtype=np.float64) - (n // 2)) * dx_out
        np.save(coord_dir / f"{stem}_x_m.npy", x_coords)
        save_float32_tiff(amplitude, amp_tif_dir / f"{stem}.tiff")
        save_float32_tiff(np.square(amplitude, dtype=np.float32), intensity_tif_dir / f"{stem}.tiff")
        if save_raw_complex:
            np.save(complex_dir / f"{stem}.npy", u_np)
        if idx == count - 1:
            image_plane_field = u_np.copy()

        amp_max = float(amplitude.max())
        power = _power(amplitude, dx_out)
        label = plane_label(zf, f)
        width_mm = 1e3 * width_m
        labels.append(f"{1e3*zf:.0f} mm\n{label}")
        amp_paths.append(amp_npy)
        phase_paths.append(phase_npy)

        rows.append({
            "index": idx,
            "z_m": zf,
            "z_mm": zf * 1e3,
            "plane": label,
            "A": A,
            "B_m": B,
            "C_per_m": C,
            "D": D,
            "dx_m": dx_out,
            "dx_um": dx_out * 1e6,
            "field_width_m": width_m,
            "field_width_mm": width_mm,
            "latency_ms": latency_ms,
            "amplitude_max": amp_max,
            "amplitude_mean": float(amplitude.mean()),
            "total_power": power,
            "power_relative_to_input": power / input_power if input_power > 0 else float("nan"),
            "filter_applied": filter_applied,
            "propagation_branch": branch,
        })
        print(
            f"[{idx+1:02d}/{count}] z={zf*1e3:6.1f} mm  {label:14s}  "
            f"dx={dx_out*1e6:9.4f} um  FOV={width_mm:9.4f} mm  "
            f"|U|max={amp_max:10.5g}  P/Pin={rows[-1]['power_relative_to_input']:.6f}  "
            f"{branch:28s} {latency_ms:8.3f} ms"
        )
        del u, u_np, amplitude, phase

    # Virtual image from immediately after lens 1 by negative propagation.
    virtual_info: dict[str, Any] = {"enabled": virtual_enabled}
    virtual_render = None
    if virtual_enabled:
        assert u_lens1 is not None and lens1_dx is not None
        virtual_dir = out_dir / "virtual_image"
        if virtual_dx_cfg is None:
            virtual_dx = natural_output_pitch(n, lens1_dx, wl, -virtual_distance)
            virtual_dx_source = "natural_collins_sampling"
        else:
            virtual_dx = float(virtual_dx_cfg)
            if virtual_dx <= 0.0:
                raise ValueError("virtual_image.output_pixel_pitch_m must be positive or null")
            virtual_dx_source = "config"
        Pneg = propagation_matrix(-virtual_distance)
        t0 = time.perf_counter()
        _sync(device)
        u_virtual, vmeta = collins_scaled_grid(
            u_lens1,
            wavelength=wl,
            dx_in=lens1_dx,
            dx_out=virtual_dx,
            A=float(Pneg[0, 0]),
            B=float(Pneg[0, 1]),
            C=float(Pneg[1, 0]),
            D=float(Pneg[1, 1]),
        )
        u_virtual = u_virtual * _carrier_like(u_virtual, wl, -virtual_distance)
        _sync(device)
        vlat_ms = (time.perf_counter() - t0) * 1e3
        v_amp, v_phase, v_max, v_power = _save_branch_field(
            virtual_dir, u_virtual, dx_m=virtual_dx, save_complex=True
        )
        virtual_render = (virtual_dir, v_amp, v_phase)
        virtual_info = {
            "enabled": True,
            "source_plane": "lens1_after",
            "lens_z_m": f,
            "distance_from_lens_m": virtual_distance,
            "propagation_distance_m": -virtual_distance,
            "virtual_global_z_m": f - virtual_distance,
            "input_pixel_pitch_m": lens1_dx,
            "output_pixel_pitch_m": virtual_dx,
            "output_pixel_pitch_source": virtual_dx_source,
            "field_width_m": float(vmeta["field_width_m"]),
            "latency_ms": vlat_ms,
            "total_power": v_power,
            "power_relative_to_input": v_power / input_power if input_power > 0 else float("nan"),
        }
        with open(virtual_dir / "metadata.json", "w", encoding="utf-8") as fh:
            json.dump(virtual_info, fh, indent=2, ensure_ascii=False)

    # Each visualization has an independent robust exposure.  This improves
    # readability only; raw amplitude/intensity files are never rescaled.
    amp_thumbs: list[np.ndarray] = []
    intensity_thumbs: list[np.ndarray] = []
    phase_thumbs: list[np.ndarray] = []
    for amp_path, phase_path, row in zip(amp_paths, phase_paths, rows):
        amp = np.load(amp_path)
        intensity = np.square(amp, dtype=np.float32)
        phase = np.load(phase_path)
        amp_u16 = array_to_uint16_percentile(amp, percentile=display_percentile)
        intensity_u16 = array_to_uint16_percentile(intensity, percentile=display_percentile)
        phase_u16 = phase_to_uint16(phase)
        stem = _stem(int(row["index"]), float(row["z_m"]))
        save_gray_png16(amp_u16, amp_png_dir / f"{stem}.png")
        save_gray_png16(intensity_u16, intensity_png_dir / f"{stem}.png")
        save_gray_png16(phase_u16, phase_png_dir / f"{stem}.png")
        amp_thumbs.append(amp_u16)
        intensity_thumbs.append(intensity_u16)
        phase_thumbs.append(phase_u16)

    if aperture_enabled:
        filter_dir = out_dir / "fourier_filter"
        for a, p, prefix in filter_amp_paths:
            _write_branch_png(filter_dir, a, p, display_percentile, prefix=prefix)
    if virtual_render is not None:
        vdir, a, p = virtual_render
        _write_branch_png(vdir, a, p, display_percentile)

    with open(out_dir / "sampling_positions.csv", "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if save_overview:
        save_overview_uint16(amp_thumbs, labels, out_dir / "overview_amplitude.png")
        save_overview_uint16(intensity_thumbs, labels, out_dir / "overview_intensity.png")
        save_overview_uint16(phase_thumbs, labels, out_dir / "overview_phase.png")

    asm_info: dict[str, Any] = {"enabled": False}
    if asm_enabled:
        assert image_plane_field is not None
        asm_info = _run_asm_4f_comparison(
            u0=u0,
            positions=positions,
            n=n,
            wavelength_m=wl,
            dx_m=dx0,
            focal_length_m=f,
            aperture_enabled=aperture_enabled,
            aperture_z_m=aperture_z,
            aperture_diameter_m=aperture_diameter,
            aperture_center_x_m=aperture_cx,
            aperture_center_y_m=aperture_cy,
            padding_factor=asm_padding_factor,
            propagation_model=asm_propagation_model,
            out_dir=out_dir,
            collins_image=image_plane_field,
        )

    peak_mem_mb = None
    if device.type == "cuda":
        peak_mem_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))

    summary = {
        "method": "physical Collins/LCT 4F with optional negative virtual-image propagation and movable circular aperture",
        "sampling_mode": (
            ("fixed_grid_scaled_collins" if sampling_grid_mode == "fixed" else "natural_fft_collins")
            if not aperture_enabled
            else f"{sampling_grid_mode}_grid_collins_plus_movable_aperture_{aperture_downstream_sampling}"
        ),
        "input_phase": "plane_zero_phase",
        "n": n,
        "wavelength_m": wl,
        "input_pixel_pitch_m": dx0,
        "input_field_width_m": n * dx0,
        "input_total_power_w": input_total_power_w,
        "measured_input_total_power_w": input_power,
        "input_irradiance_scale_w_per_m2_per_relative_unit": irradiance_scale,
        "intensity_units": "W/m^2",
        "amplitude_units": "sqrt(W/m^2)",
        "focal_length_m": f,
        "total_4f_length_m": 4.0 * f,
        "sample_count": count,
        "sample_spacing_m": float(positions[1] - positions[0]),
        "fourier_plane_pixel_pitch_m": natural_output_pitch(n, dx0, wl, f),
        "fourier_plane_field_width_m": n * natural_output_pitch(n, dx0, wl, f),
        "amplitude_data_normalized": False,
        "display_normalization": "per_plane_linear_percentile",
        "display_percentile": display_percentile,
        "display_note": "PNG and overview images are independently normalized for visibility; quantitative NPY/TIFF values remain absolute and unnormalized.",
        "quantitative_amplitude_outputs": ["amplitude_raw/*.npy", "amplitude_float32_tiff/*.tiff"],
        "quantitative_intensity_outputs": ["intensity_raw/*.npy", "intensity_float32_tiff/*.tiff"],
        "virtual_image": virtual_info,
        "fourier_aperture": filter_info,
        "asm_comparison": asm_info,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_cuda_memory_mb": peak_mem_mb,
        "global_phase_note": "Known free-space longitudinal carriers exp(i*k*z) are included. Constant material phase from physical lens center thickness is not modeled.",
        "lens_plane_convention": "Samples at z=f and z=3f are immediately after the ideal thin-lens action.",
        "filter_note": "When enabled, the circular aperture is applied at its configured position_z_m. Every downstream plane is computed directly from that filtered field (not cumulatively). Natural Collins sampling is the robust default; matched-unfiltered scaling is allowed only when its sampling-risk criterion is <=1.",
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f_json:
        json.dump(summary, f_json, indent=2, ensure_ascii=False)
    return summary
