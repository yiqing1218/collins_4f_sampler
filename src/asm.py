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
    # Evaluate phase in float64: k*z is large and float32 loses transverse
    # phase detail when added to the longitudinal carrier.
    real_dtype = torch.float64
    complex_dtype = torch.complex128 if u.dtype == torch.complex128 else torch.complex64
    freq = torch.fft.fftfreq(n, d=dx, device=u.device, dtype=real_dtype)
    if model == "paraxial":
        # Separable Fresnel kernel avoids several full double-precision grids.
        h = torch.exp(-1j * math.pi * wavelength * distance * freq.square()).to(complex_dtype)
        spectrum = torch.fft.fft2(u.to(complex_dtype))
        spectrum *= h[:, None]
        spectrum *= h[None, :]
        carrier = complex(math.cos(2*math.pi*distance/wavelength), math.sin(2*math.pi*distance/wavelength))
        return torch.fft.ifft2(spectrum) * carrier
    k = 2.0 * math.pi / wavelength
    spectrum = torch.fft.fft2(u.to(complex_dtype))
    # Row blocks bound temporary memory even on large padded reference grids.
    for start in range(0, n, 128):
        q = wavelength**2 * (freq[start:start+128,None]**2 + freq[None,:]**2)
        argument = 1.0 - q
        propagating = torch.sqrt(torch.clamp(argument, min=0.0))
        evanescent = torch.sqrt(torch.clamp(-argument, min=0.0))
        delta = -q / (1.0 + propagating)
        delta = torch.where(argument >= 0, delta, -torch.ones_like(delta))
        transfer = torch.exp(1j * k * distance * delta - k * abs(distance) * evanescent)
        spectrum[start:start+128] *= transfer.to(complex_dtype)
    return torch.fft.ifft2(spectrum) * complex(math.cos(k*distance), math.sin(k*distance))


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
