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
    four_f_matrix_at_z,
    four_f_matrix_from_fourier_to_z,
    propagation_matrix,
    sample_positions,
)
from .collins import collins_natural_grid, collins_scaled_grid, fixed_grid_sampling_risk, natural_output_pitch
from .input_field import make_initial_field
from .io_utils import (
    amplitude_to_uint16_linear,
    phase_to_uint16,
    save_float32_tiff,
    save_gray_png16,
    save_overview_uint16,
    save_physical_amplitude_overview,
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


def _direct_input_to_z(u0: torch.Tensor, z: float, f: float, wavelength: float, dx0: float):
    M = four_f_matrix_at_z(float(z), f)
    A, B, C, D = (float(M[0, 0]), float(M[0, 1]), float(M[1, 0]), float(M[1, 1]))
    u, meta = collins_natural_grid(
        u0,
        wavelength=wavelength,
        dx_in=dx0,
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
    phase_path = directory / f"{p}phase_raw.npy"
    np.save(amp_path, amp)
    np.save(phase_path, phase)
    save_float32_tiff(amp, directory / f"{p}amplitude_float32.tiff")
    if save_complex:
        np.save(directory / f"{p}complex_field.npy", u_np)
    x = (np.arange(u.shape[-1], dtype=np.float64) - (u.shape[-1] // 2)) * float(dx_m)
    np.save(directory / f"{p}x_m.npy", x)
    return amp_path, phase_path, float(amp.max()), _power(amp, dx_m)


def _write_branch_png(directory: Path, amp_path: Path, phase_path: Path, display_max: float, prefix: str = "") -> None:
    p = f"{prefix}_" if prefix else ""
    amp = np.load(amp_path)
    phase = np.load(phase_path)
    save_gray_png16(amplitude_to_uint16_linear(amp, display_max), directory / f"{p}amplitude.png")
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
    amp_raw_dir = out_dir / "amplitude_raw"
    amp_tif_dir = out_dir / "amplitude_float32_tiff"
    phase_png_dir = out_dir / "phase_png"
    phase_raw_dir = out_dir / "phase_raw"
    complex_dir = out_dir / "complex_field"
    coord_dir = out_dir / "coordinates"
    input_dir = out_dir / "input"
    for d in [amp_png_dir, amp_raw_dir, amp_tif_dir, phase_png_dir, phase_raw_dir, complex_dir, coord_dir, input_dir]:
        d.mkdir(parents=True, exist_ok=True)

    n = int(cfg.get("n", 1000))
    wl = float(cfg.get("wavelength_m", 532e-9))
    dx0 = float(cfg.get("pixel_pitch_m", 2.0e-6))
    f = float(cfg.get("focal_length_m", 50e-3))
    count = int(cfg.get("sample_count", 21))
    save_raw_complex = bool(cfg.get("save_raw_complex", True))
    save_overview = bool(cfg.get("save_overview", True))
    requested_display_max = cfg.get("display_amplitude_max", None)
    device = resolve_device(cfg.get("device", "auto"))

    virtual_cfg = dict(cfg.get("virtual_image", {}) or {})
    virtual_enabled = bool(virtual_cfg.get("enabled", False))
    virtual_distance = float(virtual_cfg.get("distance_from_lens_m", f))
    virtual_dx_cfg = virtual_cfg.get("output_pixel_pitch_m", None)

    aperture_cfg = dict(cfg.get("fourier_aperture", {}) or {})
    aperture_enabled = bool(aperture_cfg.get("enabled", False))
    aperture_diameter = float(aperture_cfg.get("diameter_m", 2.0e-3))
    aperture_cx = float(aperture_cfg.get("center_x_m", 0.0))
    aperture_cy = float(aperture_cfg.get("center_y_m", 0.0))
    aperture_downstream_sampling = str(aperture_cfg.get("downstream_sampling_mode", "natural")).lower()
    if aperture_downstream_sampling not in {"natural", "matched_unfiltered"}:
        raise ValueError("fourier_aperture.downstream_sampling_mode must be natural or matched_unfiltered")

    if n < 32:
        raise ValueError("n must be >= 32")
    if wl <= 0 or dx0 <= 0 or f <= 0:
        raise ValueError("wavelength, pixel pitch and focal length must be positive")
    if count < 2:
        raise ValueError("sample_count must be >= 2")
    if virtual_enabled and virtual_distance <= 0.0:
        raise ValueError("virtual_image.distance_from_lens_m must be positive")
    if aperture_enabled and aperture_diameter <= 0.0:
        raise ValueError("fourier_aperture.diameter_m must be positive")

    intensity, initial_phase, u0 = make_initial_field(n, device=device)
    input_intensity = intensity.detach().cpu().numpy().astype(np.float32, copy=False)
    input_amplitude = np.sqrt(input_intensity, dtype=np.float32)
    input_phase_np = initial_phase.detach().cpu().numpy().astype(np.float32, copy=False)
    np.save(input_dir / "initial_intensity.npy", input_intensity)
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
    widths_mm: list[float] = []
    global_amp_max = 0.0
    input_power = _power(input_amplitude, dx0)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Cache lens-1-after for the virtual-image branch.
    u_lens1 = None
    lens1_dx = None
    if virtual_enabled:
        u_lens1, lens1_meta, _ = _direct_input_to_z(u0, f, f, wl, dx0)
        lens1_dx = float(lens1_meta["dx_out_m"])

    # Cache and filter the Fourier plane once. It becomes the source for every
    # downstream filtered plane, preventing cumulative propagation error.
    u_fourier_before = None
    u_fourier_after = None
    fourier_dx = natural_output_pitch(n, dx0, wl, f)
    filter_info: dict[str, Any] = {"enabled": aperture_enabled}
    filter_amp_paths: list[tuple[Path, Path, str]] = []
    if aperture_enabled:
        filter_dir = out_dir / "fourier_filter"
        filter_dir.mkdir(parents=True, exist_ok=True)
        u_fourier_before, fourier_meta, _ = _direct_input_to_z(u0, 2.0 * f, f, wl, dx0)
        fourier_dx = float(fourier_meta["dx_out_m"])
        mask = circular_aperture_mask(
            n,
            dx_m=fourier_dx,
            diameter_m=aperture_diameter,
            center_x_m=aperture_cx,
            center_y_m=aperture_cy,
            device=device,
            dtype=torch.float32,
        )
        u_fourier_after = u_fourier_before * mask.to(dtype=u_fourier_before.dtype)
        np.save(filter_dir / "mask.npy", mask.detach().cpu().numpy().astype(np.float32))
        save_gray_png16((mask.detach().cpu().numpy().astype(np.uint16) * 65535), filter_dir / "mask.png")
        before_amp, before_phase, before_max, before_power = _save_branch_field(
            filter_dir, u_fourier_before, dx_m=fourier_dx, save_complex=True, prefix="before_filter"
        )
        after_amp, after_phase, after_max, after_power = _save_branch_field(
            filter_dir, u_fourier_after, dx_m=fourier_dx, save_complex=True, prefix="after_filter"
        )
        # Short aliases are convenient for downstream analysis scripts.
        np.save(filter_dir / "before_filter_complex.npy", u_fourier_before.detach().cpu().numpy().astype(np.complex64))
        np.save(filter_dir / "after_filter_complex.npy", u_fourier_after.detach().cpu().numpy().astype(np.complex64))
        filter_amp_paths.extend([
            (before_amp, before_phase, "before_filter"),
            (after_amp, after_phase, "after_filter"),
        ])
        global_amp_max = max(global_amp_max, before_max, after_max)
        filter_info = {
            "enabled": True,
            "diameter_m": aperture_diameter,
            "center_x_m": aperture_cx,
            "center_y_m": aperture_cy,
            "fourier_plane_pixel_pitch_m": fourier_dx,
            "fourier_plane_field_width_m": n * fourier_dx,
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
        filter_applied = bool(aperture_enabled and zf >= 2.0 * f - 1e-12)

        _sync(device)
        t0 = time.perf_counter()
        if not filter_applied:
            u, meta, _ = _direct_input_to_z(u0, zf, f, wl, dx0)
            branch = "direct_input_collins"
        elif abs(zf - 2.0 * f) <= 1e-12:
            assert u_fourier_after is not None
            u = u_fourier_after.clone()
            target_dx = fourier_dx
            meta = {
                "dx_out_m": target_dx,
                "field_width_m": n * target_dx,
            }
            branch = "fourier_filtered_piecewise_natural"
        else:
            assert u_fourier_after is not None
            M_seg = four_f_matrix_from_fourier_to_z(zf, f)
            As, Bs, Cs, Ds = (float(M_seg[0, 0]), float(M_seg[0, 1]), float(M_seg[1, 0]), float(M_seg[1, 1]))
            if aperture_downstream_sampling == "natural":
                # The hard Fourier-plane aperture breaks the single global ABCD
                # system.  A fresh natural-grid Collins transform is numerically
                # stable and power-preserving for each downstream segment.
                u, meta = collins_natural_grid(
                    u_fourier_after,
                    wavelength=wl,
                    dx_in=fourier_dx,
                    A=As,
                    B=Bs,
                    C=Cs,
                    D=Ds,
                )
                branch = "fourier_filtered_piecewise_natural"
            else:
                target_dx = _target_dx_from_input(n, zf, f, wl, dx0)
                risk = fixed_grid_sampling_risk(n, fourier_dx, target_dx, wl, Bs)
                if risk > 1.0:
                    raise ValueError(
                        f"matched_unfiltered Collins sampling is unsafe at z={zf*1e3:.1f} mm "
                        f"(risk={risk:.3f} > 1). Use downstream_sampling_mode='natural'."
                    )
                u, meta = collins_scaled_grid(
                    u_fourier_after,
                    wavelength=wl,
                    dx_in=fourier_dx,
                    dx_out=target_dx,
                    A=As,
                    B=Bs,
                    C=Cs,
                    D=Ds,
                )
                branch = "fourier_filtered_piecewise_matched"
            u = u * _carrier_like(u, wl, zf - 2.0 * f)
        _sync(device)
        latency_ms = (time.perf_counter() - t0) * 1e3

        dx_out = float(meta["dx_out_m"])
        width_m = float(meta["field_width_m"])
        u_np, amplitude, phase = _field_arrays(u)
        stem = _stem(idx, zf)

        amp_npy = amp_raw_dir / f"{stem}.npy"
        phase_npy = phase_raw_dir / f"{stem}.npy"
        np.save(amp_npy, amplitude)
        np.save(phase_npy, phase)
        x_coords = (np.arange(n, dtype=np.float64) - (n // 2)) * dx_out
        np.save(coord_dir / f"{stem}_x_m.npy", x_coords)
        save_float32_tiff(amplitude, amp_tif_dir / f"{stem}.tiff")
        if save_raw_complex:
            np.save(complex_dir / f"{stem}.npy", u_np)

        amp_max = float(amplitude.max())
        global_amp_max = max(global_amp_max, amp_max)
        power = _power(amplitude, dx_out)
        label = plane_label(zf, f)
        width_mm = 1e3 * width_m
        labels.append(f"{1e3*zf:.0f} mm\n{label}")
        widths_mm.append(width_mm)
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
        global_amp_max = max(global_amp_max, v_max)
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

    # Shared linear display scale across main sequence and optional feature fields.
    if requested_display_max is None:
        display_max = global_amp_max if global_amp_max > 0 else 1.0
        display_scale_source = "global_max_across_main_and_feature_fields"
    else:
        display_max = float(requested_display_max)
        if not np.isfinite(display_max) or display_max <= 0:
            raise ValueError("display_amplitude_max must be positive or null")
        display_scale_source = "config_display_amplitude_max"

    amp_thumbs: list[np.ndarray] = []
    phase_thumbs: list[np.ndarray] = []
    for amp_path, phase_path, row in zip(amp_paths, phase_paths, rows):
        amp = np.load(amp_path)
        phase = np.load(phase_path)
        amp_u16 = amplitude_to_uint16_linear(amp, display_max)
        phase_u16 = phase_to_uint16(phase)
        stem = _stem(int(row["index"]), float(row["z_m"]))
        save_gray_png16(amp_u16, amp_png_dir / f"{stem}.png")
        save_gray_png16(phase_u16, phase_png_dir / f"{stem}.png")
        amp_thumbs.append(amp_u16)
        phase_thumbs.append(phase_u16)

    if aperture_enabled:
        filter_dir = out_dir / "fourier_filter"
        for a, p, prefix in filter_amp_paths:
            _write_branch_png(filter_dir, a, p, display_max, prefix=prefix)
    if virtual_render is not None:
        vdir, a, p = virtual_render
        _write_branch_png(vdir, a, p, display_max)

    with open(out_dir / "sampling_positions.csv", "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if save_overview:
        save_overview_uint16(amp_thumbs, labels, out_dir / "overview_amplitude.png")
        save_overview_uint16(phase_thumbs, labels, out_dir / "overview_phase.png")
        save_physical_amplitude_overview(
            amp_paths,
            widths_mm,
            labels,
            display_max,
            out_dir / "overview_amplitude_physical.png",
        )

    peak_mem_mb = None
    if device.type == "cuda":
        peak_mem_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))

    summary = {
        "method": "physical Collins/LCT 4F with optional negative virtual-image propagation and Fourier-plane aperture",
        "sampling_mode": (
            "natural_fft_collins"
            if not aperture_enabled
            else f"natural_fft_collins_plus_fourier_filter_{aperture_downstream_sampling}"
        ),
        "input_phase": "plane_zero_phase",
        "n": n,
        "wavelength_m": wl,
        "input_pixel_pitch_m": dx0,
        "input_field_width_m": n * dx0,
        "focal_length_m": f,
        "total_4f_length_m": 4.0 * f,
        "sample_count": count,
        "sample_spacing_m": float(positions[1] - positions[0]),
        "fourier_plane_pixel_pitch_m": fourier_dx,
        "fourier_plane_field_width_m": n * fourier_dx,
        "amplitude_data_normalized": False,
        "amplitude_png_log_scale": False,
        "amplitude_png_shared_linear_display_max": display_max,
        "amplitude_png_display_scale_source": display_scale_source,
        "quantitative_amplitude_outputs": ["amplitude_raw/*.npy", "amplitude_float32_tiff/*.tiff"],
        "virtual_image": virtual_info,
        "fourier_aperture": filter_info,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_cuda_memory_mb": peak_mem_mb,
        "global_phase_note": "Known free-space longitudinal carriers exp(i*k*z) are included. Constant material phase from physical lens center thickness is not modeled.",
        "lens_plane_convention": "Samples at z=f and z=3f are immediately after the ideal thin-lens action.",
        "filter_note": "When enabled, the circular aperture is applied at z=2f. Every downstream plane is computed directly from that filtered Fourier field (not cumulatively). Natural Collins sampling is the robust default; matched-unfiltered scaling is allowed only when its sampling-risk criterion is <=1.",
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f_json:
        json.dump(summary, f_json, indent=2, ensure_ascii=False)
    return summary
