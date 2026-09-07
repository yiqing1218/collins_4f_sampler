from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from .abcd import four_f_matrix_at_z, sample_positions
from .collins import collins_natural_grid, natural_output_pitch
from .input_field import make_initial_field
from .io_utils import (
    amplitude_to_uint16_linear,
    phase_to_uint16,
    save_float32_tiff,
    save_gray_png16,
    save_overview_uint16,
    save_physical_amplitude_overview,
)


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


def run_simulation(cfg: Dict[str, Any], out_dir: str | Path) -> Dict[str, Any]:
    """Run the 21-plane ideal 4F simulation with physical Collins sampling.

    Quantitative amplitude values are never normalized.  Raw float32 NPY and
    float32 TIFF outputs store |U| directly.  PNGs are only display products
    and use one shared *linear* scale across all planes (no log and no
    per-frame normalization).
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

    if n < 32:
        raise ValueError("n must be >= 32")
    if wl <= 0 or dx0 <= 0 or f <= 0:
        raise ValueError("wavelength, pixel pitch and focal length must be positive")
    if count < 2:
        raise ValueError("sample_count must be >= 2")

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

    # First pass: compute and store quantitative data. No normalization here.
    for idx, z in enumerate(positions):
        M = four_f_matrix_at_z(float(z), f)
        A, B, C, D = float(M[0, 0]), float(M[0, 1]), float(M[1, 0]), float(M[1, 1])

        _sync(device)
        t0 = time.perf_counter()
        u, meta = collins_natural_grid(
            u0,
            wavelength=wl,
            dx_in=dx0,
            A=A,
            B=B,
            C=C,
            D=D,
        )
        # Restore the known free-space longitudinal carrier exp(i k z).
        # A thin ideal lens may add an unknown constant phase from center
        # thickness; that physically irrelevant material constant is not modeled.
        if float(z) != 0.0:
            carrier = torch.exp(torch.tensor(1j * (2.0 * np.pi / wl) * float(z), device=u.device, dtype=u.dtype))
            u = u * carrier
        _sync(device)
        latency_ms = (time.perf_counter() - t0) * 1e3

        dx_out = float(meta["dx_out_m"])
        width_m = float(meta["field_width_m"])
        u_np = u.detach().cpu().numpy().astype(np.complex64, copy=False)
        amplitude = np.abs(u_np).astype(np.float32, copy=False)
        phase = np.angle(u_np).astype(np.float32, copy=False)
        stem = _stem(idx, z)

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
        label = plane_label(float(z), f)
        width_mm = 1e3 * width_m
        labels.append(f"{1e3*z:.0f} mm\n{label}")
        widths_mm.append(width_mm)
        amp_paths.append(amp_npy)
        phase_paths.append(phase_npy)

        rows.append({
            "index": idx,
            "z_m": float(z),
            "z_mm": float(z * 1e3),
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
        })

        print(
            f"[{idx+1:02d}/{count}] z={z*1e3:6.1f} mm  {label:14s}  "
            f"dx={dx_out*1e6:9.4f} um  FOV={width_mm:9.4f} mm  "
            f"|U|max={amp_max:10.5g}  P/Pin={rows[-1]['power_relative_to_input']:.6f}  "
            f"{latency_ms:8.3f} ms"
        )
        del u, u_np, amplitude, phase

    # A PNG cannot directly store arbitrary floating-point amplitude values.
    # Therefore all PNGs use one shared LINEAR display scale. Quantitative
    # values remain in the NPY/TIFF files unchanged.
    if requested_display_max is None:
        display_max = global_amp_max if global_amp_max > 0 else 1.0
        display_scale_source = "global_max_across_all_21_planes"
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

    fourier_dx = natural_output_pitch(n, dx0, wl, f)
    summary = {
        "method": "single-FFT Collins/LCT with natural physical output sampling",
        "sampling_mode": "natural_fft_collins",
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
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_cuda_memory_mb": peak_mem_mb,
        "global_phase_note": "The known free-space longitudinal carrier exp(i*k*z) is included. Any constant phase due to physical lens center thickness is not modeled by the ideal thin-lens approximation.",
        "lens_plane_convention": "Samples at z=f and z=3f are immediately after the ideal thin-lens action.",
        "physical_sampling_note": "For B!=0, dx_out=lambda*|B|/(N*dx_in). The 4f endpoints use the input pitch because B=0 and the system is identity/parity there.",
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f_json:
        json.dump(summary, f_json, indent=2, ensure_ascii=False)
    return summary
