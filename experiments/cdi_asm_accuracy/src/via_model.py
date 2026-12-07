"""Pupil-limited observations at a fixed camera sensor, with depth refocus."""

from __future__ import annotations

import math

import numpy as np
import torch

from accuracy_optics import (
    AxisCZT,
    abcd_axes,
    asm_axis,
    axes,
    axis_coords,
    eyepiece_abcd,
    physical_field,
    separable,
)


def disk_weights(n, diameter):
    """Exact disk–square intersection fractions from a quadrant primitive."""
    step = diameter / n
    edge = np.linspace(-1, 1, n + 1)
    x, y = edge[None, :], edge[:, None]
    a, b = abs(x), abs(y)
    split = np.minimum(a, np.sqrt(np.maximum(0, 1 - b * b)))

    def primitive(t):
        return 0.5 * (t * np.sqrt(np.maximum(0, 1 - t * t)) + np.arcsin(t))

    primitive_xy = np.sign(x * y) * (b * split + primitive(a) - primitive(split))
    area = np.diff(np.diff(primitive_xy, axis=0), axis=1)
    return np.clip(area * (diameter / 2) ** 2 / step**2, 0, 1)


def angular_axes(cfg, device):
    height, width = cfg["physical"]["output_shape"]
    angle = cfg["via"]["reference_angle_width_rad"]
    return axes((height, width), (angle * height / width, angle), device)


def setup_shared(cfg, device):
    """Deterministic synthetic three-layer target and one CPU-generated phase."""
    p, v, o = (cfg[key] for key in ("physical", "via", "optimization"))
    ys, xs = angular_axes(cfg, device)
    y, x = torch.meshgrid(ys / ys[-1], xs / xs[-1], indexing="ij")

    def edge(signed_distance):
        return torch.sigmoid(signed_distance / 0.035)

    # Three distinct, soft-edged grayscale layers defined in angular coordinates.
    ring = edge(
        0.085 - abs(torch.sqrt(((x + 0.38) * 1.45) ** 2 + (y + 0.10) ** 2) - 0.37)
    )
    diamond = edge(0.59 - 1.37 * abs(x - 0.02) - abs(y - 0.26))
    diamond *= 0.65 + 0.35 * edge(0.12 - abs(y - 0.26))
    upright = edge(0.12 - abs(x - 0.40) * 1.45) * edge(0.37 - abs(y + 0.19))
    crossbar = edge(0.37 - abs(x - 0.40) * 1.45) * edge(0.12 - abs(y + 0.19))
    target = (
        torch.stack([ring, diamond, torch.maximum(upright, crossbar)]).float()
        * v["target_peak"]
    )
    generator = torch.Generator(device="cpu").manual_seed(o["seed"])
    initial = 2 * math.pi * torch.rand(p["slm_shape"], generator=generator).to(device)
    return initial, target


def slm_axes(cfg, device):
    p = cfg["physical"]
    return [axis_coords(n, p["pixel_pitch_m"], device) for n in p["slm_shape"]]


class Camera:
    """Circular pupil -> adjustable thin eye lens -> fixed-distance sensor.

    Sensor coordinates register each view to the same physical virtual plane.
    The train path uses batched CZTs, and R uses direct quadrature matrices.
    """

    def __init__(self, cfg, pupil_local, weights, dtype, direct):
        v, p = cfg["via"], cfg["physical"]
        v_sensor, wavelength = v["sensor_distance_m"], p["wavelength_m"]
        angles = angular_axes(cfg, pupil_local.device)
        nominal_z = v["eye_relief_m"]
        step = v["pupil_diameter_m"] / len(pupil_local)
        self.direct = direct
        self.target_sensor_yx = []
        self.local_focal_length = []
        self.weights = weights
        y_kernels, x_kernels = [], []
        for px, py, pz in v["pupils"].values():
            self.target_sensor_yx.append([])
            self.local_focal_length.append([])
            for depth in v["depths_m"].values():
                distance = depth + nominal_z + pz
                self.local_focal_length[-1].append(1 / (1 / v_sensor + 1 / distance))
                qy, qx = [
                    v_sensor * (center - theta * (depth + nominal_z)) / distance
                    for theta, center in zip(angles, (py, px), strict=True)
                ]
                self.target_sensor_yx[-1].append((qy, qx))
                # Free-space input chirp cancels the sensor-distance part of the lens.
                before = torch.exp(
                    -1j * math.pi * pupil_local.square() / (wavelength * distance)
                )
                for q, kernels in ((qy, y_kernels), (qx, x_kernels)):
                    lb = wavelength * v_sensor
                    after = torch.exp(1j * math.pi * q.square() / lb - 1j * math.pi / 4)
                    after *= step / math.sqrt(lb)
                    if direct:
                        kernel = torch.exp(
                            -2j * math.pi * q[:, None] * pupil_local / lb
                        )
                        kernels.append((after[:, None] * kernel * before).to(dtype))
                    else:
                        plan = AxisCZT(pupil_local, q, lb, dtype)
                        plan.before *= before.to(dtype)
                        plan.after *= after.to(dtype)
                        kernels.append(plan)
        if direct:
            self.y = torch.stack(y_kernels)
            self.x = torch.stack(x_kernels)
        else:
            self.y, self.x = (self.pack(plans) for plans in (y_kernels, x_kernels))
        self.depth_count = len(v["depths_m"])
        self.pupil_count = len(v["pupils"])

    @staticmethod
    def pack(plans):
        return (
            plans[0].length,
            torch.stack([p.before for p in plans])[:, None, :],
            torch.stack([p.kernel for p in plans])[:, None, :],
            torch.stack([p.after for p in plans])[:, None, :],
        )

    @staticmethod
    def transform(field, plan):
        length, before, kernel, after = plan
        return (
            torch.fft.ifft(torch.fft.fft(field * before, n=length) * kernel)[
                ..., : after.shape[-1]
            ]
            * after
        )

    def __call__(self, pupil_field):
        field = (pupil_field * self.weights).repeat_interleave(self.depth_count, dim=0)
        if self.direct:
            image = separable(field, (self.y, self.x))
        else:
            image = self.transform(field, self.x)
            image = self.transform(
                image.transpose(-1, -2).contiguous(), self.y
            ).transpose(-1, -2)
        return image.reshape(self.pupil_count, self.depth_count, *image.shape[-2:])


class ViaSystem:
    """Changing the SLM refinement only changes the pre-pupil integration."""

    def __init__(
        self,
        cfg,
        device,
        method,
        scale=1,
        *,
        samples=None,
        order=None,
        dtype=torch.complex64,
    ):
        p, v = cfg["physical"], cfg["via"]
        if samples is None:
            samples = v["training_pupil_samples"]
        wavelength, focal = p["wavelength_m"], p["focal_length_m"]
        z1 = v["slm_to_lens_m"]
        pupil_local = axis_coords(samples, v["pupil_diameter_m"] / samples, device)
        self.pupil_step = v["pupil_diameter_m"] / samples
        self.weights = torch.as_tensor(
            disk_weights(samples, v["pupil_diameter_m"]),
            device=device,
            dtype=pupil_local.to(dtype).real.dtype,
        )
        yx = slm_axes(cfg, device)
        states = list(v["pupils"].values())
        distances = [v["eye_relief_m"] + pz for px, py, pz in states]
        outputs = [[pupil_local + py, pupil_local + px] for px, py, pz in states]
        self.padded_shape = None
        if method == "ASM-BL":
            window = cfg["propagation"]["asm_window_m"]
            y, ny = asm_axis(
                yx[0],
                [q[0] for q in outputs],
                scale,
                wavelength,
                z1,
                distances,
                focal,
                window,
                dtype,
            )
            x, nx = asm_axis(
                yx[1],
                [q[1] for q in outputs],
                scale,
                wavelength,
                z1,
                distances,
                focal,
                window,
                dtype,
            )
            self.padded_shape = [ny, nx]
        else:
            y, x = zip(
                *(
                    abcd_axes(
                        yx,
                        q,
                        scale,
                        wavelength,
                        eyepiece_abcd(z1, z, focal),
                        method,
                        dtype,
                        quadrature=order,
                    )
                    for q, z in zip(outputs, distances, strict=True)
                ),
                strict=True,
            )
        self.pupil_operators = torch.stack(list(y)), torch.stack(list(x))
        self.camera = Camera(
            cfg, pupil_local, self.weights, dtype, direct=(method == "R")
        )
        self.dtype = dtype

    def pupil(self, field):
        return separable(field.to(self.dtype), self.pupil_operators)

    def __call__(self, phase):
        return self.camera(self.pupil(physical_field(phase)))
