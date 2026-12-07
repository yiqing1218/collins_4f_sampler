"""Paraxial rectangular propagation and independent physical pixel integration."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.fft import next_fast_len

from src.abcd import propagation_matrix, thin_lens_matrix
from src.collins import _next_pow2_at_least


def axis_coords(n, step, device, center=0):
    """Cell centers, with the same physical boundaries at every refinement."""
    return (
        torch.arange(n, device=device, dtype=torch.float64) - (n - 1) / 2
    ) * step + center


def axes(shape, sizes, device):
    return [
        axis_coords(n, size / n, device) for n, size in zip(shape, sizes, strict=True)
    ]


def eyepiece_abcd(z1, z2, focal):
    return propagation_matrix(z2) @ thin_lens_matrix(focal) @ propagation_matrix(z1)


def physical_field(phase, illumination=1):
    return torch.exp(1j * phase) * illumination


def zoh(field, scale):
    return field.repeat_interleave(scale, dim=-2).repeat_interleave(scale, dim=-1)


def separable(field, matrices):
    left, right = matrices
    return left @ field @ right.transpose(-1, -2)


class AxisCZT:
    """Rectangular extension of Collins' Bluestein sum, with cached chirps."""

    def __init__(self, x, q, lambda_b, dtype):
        self.n, self.m = len(x), len(q)
        self.length = _next_pow2_at_least(self.n + self.m - 1)
        dx = float(x[1] - x[0])
        dq = float(q[1] - q[0])
        n = torch.arange(self.n, device=x.device, dtype=x.dtype)
        m = torch.arange(self.m, device=x.device, dtype=x.dtype)
        a = math.pi * dx * dq / lambda_b
        self.before = torch.exp(
            -1j * (a * n.square() + 2 * math.pi * dx * q[0] * n / lambda_b)
        ).to(dtype)
        self.after = torch.exp(
            -1j * (a * m.square() + 2 * math.pi * x[0] * q / lambda_b)
        ).to(dtype)
        kernel = torch.zeros(self.length, device=x.device, dtype=dtype)
        kernel[: self.m] = torch.exp(1j * a * m.square()).to(dtype)
        kernel[-(self.n - 1) :] = torch.exp(1j * a * n[1:].flip(0).square()).to(dtype)
        self.kernel = torch.fft.fft(kernel)

    def __call__(self, field):
        spectrum = torch.fft.fft(field * self.before, n=self.length)
        return torch.fft.ifft(spectrum * self.kernel)[..., : self.m] * self.after


def sample_axis(field, x, q, *, periodic=False):
    """Eight-point interpolation along physical coordinates on a uniform grid."""
    dx = float(x[1] - x[0])
    pos = (q - x[0]) / dx
    idx = pos.floor().long()
    offsets = range(-3, 5)
    result = torch.zeros(
        (*field.shape[:-1], len(q)), device=x.device, dtype=field.dtype
    )
    for j in offsets:
        weight = torch.ones_like(pos)
        for k in offsets:
            if j != k:
                weight *= (pos - idx - k) / (j - k)
        at = idx + j
        if periodic:
            values = field[..., at.remainder(len(x))]
        else:
            inside = (at >= 0) & (at < len(x))
            values = field[..., at.clamp(0, len(x) - 1)] * inside
        result += values * weight.to(field.real.dtype)
    return result


def abcd_axes(inputs, outputs, scale, wavelength, matrix, method, dtype, quadrature=0):
    """One-dimensional operators from physical pixel values to output samples.

    R uses independent Gauss–Legendre integration on actual pixel footprints.
    The midpoint CDI path explicitly expands and transforms each subpixel.
    """
    (a, b), (c, d) = matrix
    operators = []
    for x, q in zip(inputs, outputs, strict=True):
        pitch = float(x[1] - x[0])
        if abs(b) <= 1e-12:
            # B=0 images the piecewise-constant pixel footprints, also on a
            # nonmatched output grid and with negative magnification.
            pixel = torch.floor((q / a - x[0]) / pitch + 0.5).long()
            source_pixels = torch.arange(len(x), device=x.device)
            base = (pixel[:, None] == source_pixels).to(dtype)
            chirp = torch.exp(1j * math.pi * c / (wavelength * a) * q.square()).to(
                dtype
            )
            operators.append(base * (chirp / math.sqrt(abs(a)))[:, None])
            continue
        lb = wavelength * b
        normalization = np.exp(-1j * np.sign(b) * math.pi / 4) / math.sqrt(abs(lb))
        chirp_out = torch.exp(1j * math.pi * d / lb * q.square())
        if method == "R":
            nodes, weights = np.polynomial.legendre.leggauss(quadrature)
            # Integrate in double precision even when the output is used in c64.
            value = torch.zeros(
                (len(x), len(q)), device=x.device, dtype=torch.complex128
            )
            for t, weight in zip(nodes, weights, strict=True):
                xx = (x + (pitch * t / 2))[:, None]
                arg = (math.pi / lb) * (a * xx.square() - 2 * xx * q)
                value += torch.exp(1j * arg) * (weight * pitch / 2)
        elif method == "CDI-CZT":
            xx = axis_coords(len(x) * scale, pitch / scale, x.device)
            basis = torch.eye(len(x), device=x.device, dtype=dtype).repeat_interleave(
                scale, dim=-1
            )
            chirp_in = torch.exp(1j * math.pi * a / lb * xx.square()).to(dtype)
            value = AxisCZT(xx, q, lb, dtype)(basis * chirp_in) * (pitch / scale)
        else:
            raise ValueError(method)
        operators.append(
            (value * (normalization * chirp_out).to(value.dtype))
            .T.to(dtype)
            .contiguous()
        )
    return operators


def asm_transfer(n, dx, wavelength, distance, bandlimit, device, dtype):
    """Carrier-free paraxial ASM with a window-dependent phase-slope bound."""
    freq = torch.fft.fftfreq(n, d=dx, device=device, dtype=torch.float64)
    transfer = torch.exp(-1j * math.pi * wavelength * distance * freq.square()).to(
        dtype
    )
    if bandlimit and distance:
        cutoff = n * dx / (2 * wavelength * abs(distance))
        transfer = transfer * (freq.abs() <= cutoff)
    return transfer


def asm_axis(x, outputs, scale, wavelength, z1, distances, focal, window, dtype):
    """Factor the rectangular FFT ASM exactly into x/y 1D operators.

    Batching physical one-pixel responses performs ZOH before the same circular
    FFTs as the full 2D solver. The same grid is retained through the lens.
    """
    pitch = float(x[1] - x[0])
    dx = pitch / scale
    samples = len(x) * scale
    n = (
        samples
        if window is None
        else next_fast_len(max(samples, math.ceil(window / dx)))
    )
    before = (n - samples) // 2
    padded_x = axis_coords(n, dx, x.device, center=(n - samples - 2 * before) * dx / 2)
    lens = torch.exp(-1j * math.pi / (wavelength * focal) * padded_x.square()).to(dtype)
    transfers = [
        asm_transfer(n, dx, wavelength, z, window is not None, x.device, dtype)
        for z in [z1, *distances]
    ]
    basis = torch.eye(len(x), device=x.device, dtype=dtype)
    sampled = [[] for _ in outputs]
    for block in basis.split(24):
        block = F.pad(
            block.repeat_interleave(scale, dim=-1), (before, n - samples - before)
        )
        lens_in = torch.fft.ifft(torch.fft.fft(block) * transfers[0])
        lens_out_spectrum = torch.fft.fft(lens_in * lens)
        for result, q, transfer in zip(sampled, outputs, transfers[1:], strict=True):
            field = torch.fft.ifft(lens_out_spectrum * transfer)
            result.append(sample_axis(field, padded_x, q, periodic=True))
    return [torch.cat(blocks).T.contiguous() for blocks in sampled], n


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def intensity(field):
    return field.real.square() + field.imag.square()


def field_errors(candidate, reference, data_range):
    overlap = (candidate.conj() * reference).sum()
    alignment = overlap / overlap.abs().clamp_min(1e-30)
    norm = torch.linalg.vector_norm
    candidate_i, reference_i = intensity(candidate), intensity(reference)
    mse = (candidate_i - reference_i).square().mean().item()
    return {
        "intensity_PSNR_dB": float("inf")
        if mse == 0
        else 10 * math.log10(data_range**2 / mse),
        "complex_NRMSE": float(
            norm(candidate * alignment - reference) / norm(reference)
        ),
        "intensity_NRMSE": float(norm(candidate_i - reference_i) / norm(reference_i)),
        "relative_energy_error": float(candidate_i.sum() / reference_i.sum() - 1),
        "global_phase_alignment_rad": float(torch.angle(alignment)),
    }
