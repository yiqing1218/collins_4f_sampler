from __future__ import annotations

import math
from typing import Dict, Tuple

import torch


def centered_coordinates(n: int, dx: float, device, dtype) -> torch.Tensor:
    return (torch.arange(n, device=device, dtype=dtype) - (n // 2)) * float(dx)


def centered_fft2_physical(u: torch.Tensor, dx: float) -> torch.Tensor:
    """Centered approximation to the continuous 2-D Fourier transform.

    The returned samples approximate
        integral u(x,y) exp[-i2pi(fx*x+fy*y)] dx dy
    on the FFT-matched frequency grid.
    """
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(u, dim=(-2, -1))),
        dim=(-2, -1),
    ) * (float(dx) ** 2)


def parity_transform(u: torch.Tensor) -> torch.Tensor:
    """Coordinate inversion u(x,y) -> u(-x,-y) on a centered periodic grid."""
    v = torch.flip(u, dims=(-2, -1))
    return torch.roll(v, shifts=(1, 1), dims=(-2, -1))


def _complex_dtype_for(u: torch.Tensor):
    return torch.complex128 if u.dtype == torch.complex128 else torch.complex64


def natural_output_pitch(n: int, dx_in: float, wavelength: float, B: float) -> float:
    """Natural output pitch of the single-FFT Collins transform.

    For B != 0,
        dx_out = lambda * |B| / (N * dx_in).
    """
    n = int(n)
    if n <= 0:
        raise ValueError("n must be positive")
    dx_in = float(dx_in)
    wavelength = float(wavelength)
    B = float(B)
    if dx_in <= 0.0 or wavelength <= 0.0:
        raise ValueError("wavelength and dx_in must be positive")
    if abs(B) <= 0.0:
        raise ValueError("natural_output_pitch requires B != 0")
    return wavelength * abs(B) / (float(n) * dx_in)


def collins_natural_grid(
    u: torch.Tensor,
    *,
    wavelength: float,
    dx_in: float,
    A: float,
    B: float,
    C: float,
    D: float,
    b_epsilon: float = 1e-12,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Single-FFT Collins/LCT propagation on its natural physical output grid.

    For B != 0 this evaluates
        U2 = exp[i*pi*D/(lambda B) r2^2] /(i lambda B)
             * FT{ U1 * exp[i*pi*A/(lambda B) r1^2] }
    with the physical output coordinate mapping
        x2 = lambda * B * fx.

    The magnitude of the output pitch is
        dx_out = lambda*|B|/(N*dx_in).

    A spatially uniform longitudinal carrier phase is intentionally omitted.
    It has no effect on amplitude/intensity and only adds a global phase.

    For B=0, the two endpoint cases used by the ideal unit-magnification 4F
    system are handled exactly: identity at z=0 and parity at z=4f.
    """
    if u.ndim != 2 or u.shape[-1] != u.shape[-2]:
        raise ValueError("u must have shape [N,N]")
    n = int(u.shape[-1])
    wl = float(wavelength)
    dx_in = float(dx_in)
    if wl <= 0.0 or dx_in <= 0.0:
        raise ValueError("wavelength and dx_in must be positive")

    if abs(float(B)) <= b_epsilon:
        meta = {
            "A": float(A), "B_m": float(B), "C_per_m": float(C), "D": float(D),
            "dx_in_m": dx_in, "dx_out_m": dx_in,
            "field_width_m": n * dx_in,
            "coordinate_orientation": 1.0,
        }
        if abs(A - 1.0) < 1e-9 and abs(D - 1.0) < 1e-9 and abs(C) < 1e-9:
            return u.clone(), meta
        if abs(A + 1.0) < 1e-9 and abs(D + 1.0) < 1e-9 and abs(C) < 1e-9:
            return parity_transform(u), meta
        raise NotImplementedError("general B=0 LCT is not required by this ideal 4F sampler")

    real_dtype = torch.float64 if u.dtype == torch.complex128 else torch.float32
    complex_dtype = _complex_dtype_for(u)
    device = u.device
    Bf = float(B)

    dx_out = natural_output_pitch(n, dx_in, wl, Bf)
    # The physical coordinate orientation reverses for negative B. The current
    # 4F trajectory has B>=0, but retaining the sign makes metadata explicit.
    orientation = 1.0 if Bf > 0.0 else -1.0

    x1 = centered_coordinates(n, dx_in, device, real_dtype)
    x2 = centered_coordinates(n, dx_out, device, real_dtype) * orientation
    X1, Y1 = torch.meshgrid(x1, x1, indexing="xy")
    X2, Y2 = torch.meshgrid(x2, x2, indexing="xy")

    qin_phase = (math.pi * float(A) / (wl * Bf)) * (X1 * X1 + Y1 * Y1)
    qout_phase = (math.pi * float(D) / (wl * Bf)) * (X2 * X2 + Y2 * Y2)
    qin = torch.exp(1j * qin_phase).to(complex_dtype)
    qout = torch.exp(1j * qout_phase).to(complex_dtype)

    spectrum = centered_fft2_physical(u.to(complex_dtype) * qin, dx=dx_in)
    out = qout * spectrum / (1j * wl * Bf)

    meta = {
        "A": float(A), "B_m": Bf, "C_per_m": float(C), "D": float(D),
        "dx_in_m": dx_in, "dx_out_m": dx_out,
        "field_width_m": n * dx_out,
        "coordinate_orientation": orientation,
    }
    return out, meta


# Kept for comparison/debugging with the previous implementation.
def fixed_grid_sampling_risk(n: int, dx_in: float, dx_out: float, wavelength: float, B: float) -> float:
    if abs(float(B)) <= 0.0:
        return 0.0
    return float(n) * float(dx_in) * float(dx_out) / (float(wavelength) * abs(float(B)))


def collins_fixed_grid(
    u: torch.Tensor,
    *,
    wavelength: float,
    dx_in: float,
    dx_out: float,
    A: float,
    B: float,
    C: float,
    D: float,
    b_epsilon: float = 1e-12,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Legacy separable fixed-grid Collins quadrature.

    Retained only as a diagnostic reference. The main 4F sampler now uses
    :func:`collins_natural_grid` so each plane carries its natural physical
    pixel pitch.
    """
    if u.ndim != 2 or u.shape[-1] != u.shape[-2]:
        raise ValueError("u must have shape [N,N]")
    n = int(u.shape[-1])
    wl = float(wavelength)
    if wl <= 0.0 or dx_in <= 0.0 or dx_out <= 0.0:
        raise ValueError("wavelength and pixel pitches must be positive")

    meta = {
        "A": float(A), "B_m": float(B), "C_per_m": float(C), "D": float(D),
        "dx_in_m": float(dx_in), "dx_out_m": float(dx_out),
        "field_width_m": n * float(dx_out),
    }

    if abs(B) <= b_epsilon:
        if abs(A - 1.0) < 1e-9 and abs(D - 1.0) < 1e-9 and abs(C) < 1e-9:
            return u.clone(), meta
        if abs(A + 1.0) < 1e-9 and abs(D + 1.0) < 1e-9 and abs(C) < 1e-9:
            return parity_transform(u), meta
        raise NotImplementedError("general B=0 LCT is not required by this 4F sampler")

    real_dtype = torch.float64 if u.dtype == torch.complex128 else torch.float32
    complex_dtype = _complex_dtype_for(u)
    device = u.device

    x1 = centered_coordinates(n, dx_in, device, real_dtype)
    x2 = centered_coordinates(n, dx_out, device, real_dtype)
    X1, Y1 = torch.meshgrid(x1, x1, indexing="xy")
    X2, Y2 = torch.meshgrid(x2, x2, indexing="xy")

    qin_phase = (math.pi * float(A) / (wl * float(B))) * (X1 * X1 + Y1 * Y1)
    qout_phase = (math.pi * float(D) / (wl * float(B))) * (X2 * X2 + Y2 * Y2)
    qin = torch.exp(1j * qin_phase).to(complex_dtype)
    qout = torch.exp(1j * qout_phase).to(complex_dtype)

    phase_1d = (-2.0 * math.pi / (wl * float(B))) * (x2[:, None] * x1[None, :])
    K = torch.exp(1j * phase_1d).to(complex_dtype)
    g = u.to(complex_dtype) * qin
    integral = (K @ g @ K.transpose(0, 1)) * (float(dx_in) ** 2)
    out = qout * integral / (1j * wl * float(B))
    return out, meta
