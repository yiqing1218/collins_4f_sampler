"""Fixed-grid angular-spectrum propagation and ideal thin-lens modulation."""

from __future__ import annotations

import math

import torch
from NH.propagation_ASM import propagation_ASM


def angular_spectrum_propagate(
    u: torch.Tensor,
    *,
    wavelength_m: float,
    dx_m: float,
    distance_m: float,
    model: str = "exact",
) -> torch.Tensor:
    """Propagate a square scalar field on an unchanged physical ASM grid.

    The exact mode uses NH's band-limited angular-spectrum transfer. The
    caller owns the physical padding of this fixed-grid adapter.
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

    return propagation_ASM(u, (dx, dx), wavelength, distance, linear_conv=False,
                           bandlimit=(model == "exact"), model=model)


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
    real_dtype = torch.float64
    coords = (torch.arange(n, device=device, dtype=real_dtype) - (n // 2)) * dx
    h = torch.exp(-1j * math.pi / (wavelength * focal_length) * coords.square()).to(dtype)
    return h[:,None] * h[None,:]
