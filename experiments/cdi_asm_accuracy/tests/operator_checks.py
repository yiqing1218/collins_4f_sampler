"""Preflight tests. All execute via run.py --stage check."""

import numpy as np
import torch

from src.abcd import propagation_matrix
from accuracy_optics import (
    AxisCZT,
    abcd_axes,
    axis_coords,
    physical_field,
    sample_axis,
    zoh,
    asm_transfer,
)


def operator_tests(cfg, device):
    p = cfg["physical"]
    wl, pitch = p["wavelength_m"], p["pixel_pitch_m"]
    shape = tuple(p["slm_shape"])
    phi = (
        torch.arange(np.prod(shape), device=device, dtype=torch.float64).reshape(shape)
        / 500
    )
    field = physical_field(phi)
    for s in p["scales"]:
        fine = zoh(field, s)
        assert fine.shape == (shape[0] * s, shape[1] * s)
        torch.testing.assert_close(fine[::s, ::s], field)
        for n in shape:
            x = axis_coords(n * s, pitch / s, device)
            torch.testing.assert_close(
                x.reshape(n, s).mean(1), axis_coords(n, pitch, device)
            )
            assert abs((len(x) * pitch / s) - n * pitch) < 1e-15

    x = axis_coords(31, pitch, device)
    q = torch.linspace(-6e-4, 7e-4, 53, device=device, dtype=x.dtype)
    for b in (0.1, -0.1):
        plan = AxisCZT(x, q, wl * b, torch.complex128)
        torch.testing.assert_close(
            plan(torch.eye(len(x), device=device, dtype=torch.complex128)),
            torch.exp(-2j * torch.pi * x[:, None] * q / (wl * b)),
            atol=5e-13,
            rtol=5e-13,
        )
    eye = torch.eye(len(x), dtype=torch.complex128, device=device)
    for a in (1, -2):
        image = torch.tensor(a, device=device)
        matrix = np.array([[a, 0], [0, 1 / a]])
        out = abcd_axes(
            [x, x], [image * x, image * x], 1, wl, matrix, "CDI-CZT", torch.complex128
        )
        torch.testing.assert_close(
            out[0].T, eye / np.sqrt(abs(a)), atol=3e-13, rtol=3e-13
        )
    mapped = torch.cat([x[:2] - 0.25 * pitch, x[-1:] + 0.75 * pitch])
    mat = np.array([[-2.0, 0.0], [3.0, -0.5]])
    sampled = abcd_axes(
        [x, x], [-2 * mapped, -2 * mapped], 1, wl, mat, "CDI-CZT", eye.dtype
    )[0]
    expected = torch.cat([eye[:2], eye[-1:] * 0], dim=0)
    expected *= (
        torch.exp(1j * torch.pi * (3 / (-2 * wl)) * (-2 * mapped).square()) / np.sqrt(2)
    )[:, None]
    torch.testing.assert_close(sampled, expected, atol=5e-13, rtol=5e-13)
    for bandlimit in (False, True):
        h0 = asm_transfer(len(x), pitch, wl, 0, bandlimit, x.device, eye.dtype)
        torch.testing.assert_close(torch.fft.ifft(torch.fft.fft(eye) * h0), eye)
        h = asm_transfer(len(x), pitch, wl, 0.001, bandlimit, x.device, eye.dtype)
        plane = torch.exp(
            2j
            * torch.pi
            * torch.arange(len(x), device=device, dtype=x.dtype)
            * 2
            / len(x)
        )
        expected = torch.exp(
            torch.tensor(
                -1j * torch.pi * wl * 0.001 * (2 / (len(x) * pitch)) ** 2,
                dtype=eye.dtype,
                device=device,
            )
        )
        torch.testing.assert_close(
            torch.fft.ifft(torch.fft.fft(plane) * h), plane * expected
        )
        torch.testing.assert_close(
            torch.fft.ifft(torch.fft.fft(torch.ones_like(plane)) * h),
            torch.ones_like(plane),
        )
        torch.testing.assert_close(sample_axis(plane, x, x, periodic=True), plane)
    mat = propagation_matrix(0.1)
    assert mat[0, 1] == 0.1
    return [
        "固定 SLM 物理窗口与 ZOH",
        "带限与无补零 ASM 零距离/常量/光栅",
        "矩形 CZT 正负 B 与直接傅里叶核",
        "B=0 成像缩放及坐标",
    ]
