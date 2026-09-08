"""Fixed-grid angular-spectrum propagation and ideal thin-lens modulation."""

from __future__ import annotations

import math

import torch


def angular_spectrum_propagate(
    u: torch.Tensor,
    *,
    wavelength_m: float,
    dx_m: float,
    distance_m: float,
    model: str = "exact",
) -> torch.Tensor:
    """Propagate a square scalar field on an unchanged physical ASM grid.

    ``model='exact'`` retains evanescent components as exponentially decaying
    terms.  ``model='paraxial'`` uses the Fresnel transfer function, which is
    the physically matched reference for a paraxial Collins/LCT comparison.
    """
    if u.ndim != 2 or u.shape[-1] != u.shape[-2]:
        raise ValueError("u must have shape [N, N]")
    wavelength = float(wavelength_m)
    dx = float(dx_m)
    distance = float(distance_m)
    if wavelength <= 0.0 or dx <= 0.0:
        raise ValueError("wavelength_m and dx_m must be positive")
    model = str(model).lower()
    if model not in {"exact", "paraxial"}:
        raise ValueError("model must be 'exact' or 'paraxial'")
    if distance == 0.0:
        return u.clone()

    n = int(u.shape[-1])
    real_dtype = torch.float64 if u.dtype == torch.complex128 else torch.float32
    complex_dtype = torch.complex128 if u.dtype == torch.complex128 else torch.complex64
    freq = torch.fft.fftfreq(n, d=dx, device=u.device, dtype=real_dtype)
    fy, fx = torch.meshgrid(freq, freq, indexing="ij")
    k = 2.0 * math.pi / wavelength
    if model == "paraxial":
        transfer = torch.exp(1j * k * distance - 1j * math.pi * wavelength * distance * (fx * fx + fy * fy))
    else:
        argument = 1.0 - (wavelength * wavelength) * (fx * fx + fy * fy)
        propagating = torch.sqrt(torch.clamp(argument, min=0.0))
        evanescent = torch.sqrt(torch.clamp(-argument, min=0.0))
        transfer = torch.exp(1j * k * distance * propagating - k * abs(distance) * evanescent)
    transfer = transfer.to(complex_dtype)
    return torch.fft.ifft2(torch.fft.fft2(u.to(complex_dtype)) * transfer)


def thin_lens_phase(
    n: int,
    *,
    wavelength_m: float,
    dx_m: float,
    focal_length_m: float,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    """Complex transmittance of an ideal paraxial thin lens."""
    n = int(n)
    wavelength = float(wavelength_m)
    dx = float(dx_m)
    focal_length = float(focal_length_m)
    if n <= 0 or wavelength <= 0.0 or dx <= 0.0 or focal_length <= 0.0:
        raise ValueError("n, wavelength_m, dx_m and focal_length_m must be positive")
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    coords = (torch.arange(n, device=device, dtype=real_dtype) - (n // 2)) * dx
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    phase = -(math.pi / (wavelength * focal_length)) * (x * x + y * y)
    return torch.exp(1j * phase).to(dtype)
