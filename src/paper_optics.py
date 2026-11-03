"""Shared physical grid, propagation solvers, and thin-eyepiece wavefront models."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .asm import angular_spectrum_propagate, thin_lens_phase
from .collins import collins_scaled_grid, fixed_grid_sampling_risk
from .optics import circular_aperture_mask


METHODS = ("fresnel_fft", "asm_exact", "collins")
METHOD_LABELS = {
    "fresnel_fft": "Fresnel FFT",
    "asm_exact": "Full ASM",
    "collins": "Collins",
}


def positive(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return result


@dataclass
class Eyepiece:
    """Ideal thin lens plus unit-RMS Zernike OPD coefficients in metres.

    Aberrations describe a chosen wavefront, not an identified glass prescription.
    A measured OPD map may be added on the full computational grid.
    """

    focal_length_m: float
    clear_diameter_m: float
    aberrations_m: dict[str, float] = field(default_factory=dict)
    opd_path: str | None = None

    def __post_init__(self):
        positive(self.focal_length_m, "eyepiece focal length")
        positive(self.clear_diameter_m, "eyepiece clear diameter")


def wavefront_opd(n: int, dx_m: float, lens: Eyepiece, *, device) -> torch.Tensor:
    """Return disk-normalized OPD; x is horizontal, y is vertical (both centred)."""
    coords = (torch.arange(n, device=device, dtype=torch.float64) - n // 2) * dx_m
    y, x = torch.meshgrid(
        coords / (lens.clear_diameter_m / 2),
        coords / (lens.clear_diameter_m / 2),
        indexing="ij",
    )
    r2 = x * x + y * y
    modes = {
        "defocus": math.sqrt(3) * (2 * r2 - 1),
        "astigmatism_x": math.sqrt(6) * (x * x - y * y),
        "astigmatism_45": math.sqrt(6) * 2 * x * y,
        "coma_x": math.sqrt(8) * (3 * r2 - 2) * x,
        "coma_y": math.sqrt(8) * (3 * r2 - 2) * y,
        "spherical": math.sqrt(5) * (6 * r2 * r2 - 6 * r2 + 1),
    }
    opd = torch.zeros_like(r2)
    for name, coefficient in lens.aberrations_m.items():
        if name not in modes or not math.isfinite(float(coefficient)):
            raise ValueError(f"unsupported or non-finite aberration: {name}")
        opd = opd + float(coefficient) * modes[name]
    if lens.opd_path:
        measured = np.load(Path(lens.opd_path), allow_pickle=False)
        if measured.shape != (n, n) or not np.isfinite(measured).all():
            raise ValueError(
                "measured OPD must be finite and match the full computational grid"
            )
        opd = opd + torch.as_tensor(measured, device=device, dtype=opd.dtype)
    return torch.where(r2 <= 1, opd, 0)


def propagate(
    u: torch.Tensor,
    method: str,
    *,
    wavelength_m: float,
    dx_m: float,
    distance_m: float,
    support_width_m: float | None = None,
) -> torch.Tensor:
    """Use identical input/output coordinates for all three numerical solvers."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if not math.isfinite(float(distance_m)):
        raise ValueError("propagation distance must be finite")
    if method != "collins":
        return angular_spectrum_propagate(
            u,
            wavelength_m=wavelength_m,
            dx_m=dx_m,
            distance_m=distance_m,
            model="exact" if method == "asm_exact" else "paraxial",
        )
    if distance_m == 0:
        return u.clone()
    # Only this physical support may be consumed. Guard-band quadrature
    # replicas outside it are discarded by the next physical aperture.
    effective_n = (
        u.shape[-1]
        if support_width_m is None
        else positive(support_width_m, "support width") / dx_m
    )
    risk = fixed_grid_sampling_risk(effective_n, dx_m, dx_m, wavelength_m, distance_m)
    if risk > 1 + 1e-12:
        raise ValueError(
            f"unsafe Collins sampling: risk={risk:.4g}; reduce grid/pitch or increase distance"
        )
    out, _ = collins_scaled_grid(
        u,
        wavelength=wavelength_m,
        dx_in=dx_m,
        dx_out=dx_m,
        A=1.0,
        B=distance_m,
        C=0.0,
        D=1.0,
    )
    phase = 2 * math.pi * distance_m / wavelength_m
    return out * complex(math.cos(phase), math.sin(phase))


@dataclass
class OpticalSystem:
    """SLM -> thin eyepiece -> circular pupil -> apparent virtual planes.

    Distances are measured from the SLM except virtual-plane distances, which
    are positive lengths from the eyepiece towards the virtual image side.
    The full padded field is retained; only returned observations are cropped.
    """

    n: int
    padding_factor: int
    pixel_pitch_m: float
    eyepiece_z_m: float
    real_image_z_m: float
    eye_relief_m: float
    pupil_diameter_m: float
    eyepiece: Eyepiece
    pupil_center_x_m: float = 0.0
    pupil_center_y_m: float = 0.0
    output_pixel_pitch_m: float | None = None

    def __post_init__(self):
        if self.n < 16 or self.padding_factor < 1:
            raise ValueError("n >= 16 and padding_factor >= 1 are required")
        for name in (
            "pixel_pitch_m",
            "eyepiece_z_m",
            "real_image_z_m",
            "eye_relief_m",
            "pupil_diameter_m",
        ):
            positive(getattr(self, name), name)
        if (
            not 0
            < self.eyepiece_z_m - self.real_image_z_m
            < self.eyepiece.focal_length_m
        ):
            raise ValueError("real image must be inside the eyepiece focal length")
        if not all(
            math.isfinite(v) for v in (self.pupil_center_x_m, self.pupil_center_y_m)
        ):
            raise ValueError("pupil centres must be finite")
        positive(self.observation_pitch_m, "observation pixel pitch")
        indices = [
            self.canvas_n // 2
            - self.n // 2 * self.observation_pitch_m / self.pixel_pitch_m,
            self.canvas_n // 2
            + (self.n - 1 - self.n // 2)
            * self.observation_pitch_m
            / self.pixel_pitch_m,
        ]
        if min(indices) < 0 or max(indices) > self.canvas_n - 1:
            raise ValueError(
                "observation window exceeds the computation grid; increase padding_factor"
            )
        if (
            max(self.eyepiece.clear_diameter_m, self.pupil_support_width_m)
            >= self.canvas_n * self.pixel_pitch_m
        ):
            raise ValueError(
                "physical lens/pupil aperture exceeds the computation grid; increase padding_factor"
            )

    @property
    def canvas_n(self) -> int:
        return self.n * self.padding_factor

    @property
    def pupil_support_width_m(self) -> float:
        return self.pupil_diameter_m + 2 * max(
            abs(self.pupil_center_x_m), abs(self.pupil_center_y_m)
        )

    @property
    def observation_pitch_m(self) -> float:
        return (
            self.pixel_pitch_m
            if self.output_pixel_pitch_m is None
            else self.output_pixel_pitch_m
        )

    @property
    def magnification(self) -> float:
        a = self.eyepiece_z_m - self.real_image_z_m
        return self.eyepiece.focal_length_m / (self.eyepiece.focal_length_m - a)

    @property
    def virtual_distance_m(self) -> float:
        return self.magnification * (self.eyepiece_z_m - self.real_image_z_m)

    @classmethod
    def from_config(cls, cfg: dict) -> OpticalSystem:
        optical = cfg["optics"]
        return cls(
            n=int(cfg["n"]),
            padding_factor=int(cfg["padding_factor"]),
            pixel_pitch_m=float(cfg["pixel_pitch_m"]),
            output_pixel_pitch_m=cfg.get("output_pixel_pitch_m"),
            eyepiece=Eyepiece(**optical["eyepiece"]),
            **{key: value for key, value in optical.items() if key != "eyepiece"},
        )

    def validate_sampling(
        self, wavelengths: list[float], distances: list[float], methods=METHODS
    ):
        """Check the lens and the actually consumed Collins supports."""
        wavelength_min = min(positive(wl, "wavelength") for wl in wavelengths)
        coords = (
            torch.arange(self.canvas_n, dtype=torch.float64) - self.canvas_n // 2
        ) * self.pixel_pitch_m
        y, x = torch.meshgrid(coords, coords, indexing="ij")
        opd = wavefront_opd(
            self.canvas_n, self.pixel_pitch_m, self.eyepiece, device="cpu"
        )
        phase = (
            -math.pi * (x * x + y * y) / (wavelength_min * self.eyepiece.focal_length_m)
            + 2 * math.pi * opd / wavelength_min
        )
        mask = x * x + y * y <= (self.eyepiece.clear_diameter_m / 2) ** 2
        for axis in (0, 1):
            inside = mask.narrow(axis, 0, self.canvas_n - 1) & mask.narrow(
                axis, 1, self.canvas_n - 1
            )
            if bool((abs(torch.diff(phase, dim=axis))[inside] > math.pi).any()):
                raise ValueError(
                    "undersampled lens phase/OPD; reduce pixel pitch or aperture"
                )
        if "collins" not in methods:
            return
        lens_width = self.eyepiece.clear_diameter_m
        pupil_width = self.pupil_support_width_m
        segments = [
            (self.eyepiece_z_m, max(self.n * self.pixel_pitch_m, lens_width)),
            (self.eye_relief_m, max(lens_width, pupil_width)),
        ]
        segments += [
            (
                self.eye_relief_m + positive(b, "virtual distance"),
                max(pupil_width, self.n * self.observation_pitch_m),
            )
            for b in distances
        ]
        for wavelength in wavelengths:
            positive(wavelength, "wavelength")
            for z, width in segments:
                risk = fixed_grid_sampling_risk(
                    width / self.pixel_pitch_m,
                    self.pixel_pitch_m,
                    self.pixel_pitch_m,
                    wavelength,
                    z,
                )
                if risk > 1 + 1e-12:
                    raise ValueError(
                        f"unsafe Collins sampling at z={z:g} m: risk={risk:.4g}"
                    )

    def lens_transmittance(self, wavelength_m: float, *, device, dtype):
        lens = self.eyepiece
        opd = wavefront_opd(self.canvas_n, self.pixel_pitch_m, lens, device=device)
        mask = circular_aperture_mask(
            self.canvas_n,
            dx_m=self.pixel_pitch_m,
            diameter_m=lens.clear_diameter_m,
            device=device,
        )
        ideal = thin_lens_phase(
            self.canvas_n,
            wavelength_m=wavelength_m,
            dx_m=self.pixel_pitch_m,
            focal_length_m=lens.focal_length_m,
            device=device,
            dtype=dtype,
        )
        return ideal * torch.exp(2j * math.pi * opd / wavelength_m).to(dtype) * mask

    def pupil_field(
        self,
        phase: torch.Tensor,
        *,
        wavelength_m: float,
        method: str,
        illumination: torch.Tensor | None = None,
    ):
        if phase.shape != (self.n, self.n):
            raise ValueError("phase must match the configured SLM grid")
        u = torch.exp(1j * phase)
        if illumination is not None:
            if illumination.shape != phase.shape:
                raise ValueError("illumination must match phase")
            u = u * illumination
        before = self.canvas_n // 2 - self.n // 2
        after = self.canvas_n - self.n - before
        u = F.pad(u, (before, after, before, after))

        def p(field, z, width):
            return propagate(
                field,
                method,
                wavelength_m=wavelength_m,
                dx_m=self.pixel_pitch_m,
                distance_m=z,
                support_width_m=width,
            )

        lens_width = self.eyepiece.clear_diameter_m
        u = p(u, self.eyepiece_z_m, max(self.n * self.pixel_pitch_m, lens_width))
        u = u * self.lens_transmittance(wavelength_m, device=u.device, dtype=u.dtype)
        u = p(u, self.eye_relief_m, max(lens_width, self.pupil_support_width_m))
        mask = circular_aperture_mask(
            self.canvas_n,
            dx_m=self.pixel_pitch_m,
            diameter_m=self.pupil_diameter_m,
            center_x_m=self.pupil_center_x_m,
            center_y_m=self.pupil_center_y_m,
            device=u.device,
        )
        if not bool(torch.any(mask > 0)):
            raise ValueError("pupil does not intersect the computational grid")
        return u * mask

    def reconstruct(
        self,
        phase: torch.Tensor,
        *,
        wavelength_m: float,
        method: str,
        distances_m: list[float] | None = None,
        illumination: torch.Tensor | None = None,
        full_grid: bool = False,
    ):
        distances = (
            distances_m if distances_m is not None else [self.virtual_distance_m]
        )
        u = self.pupil_field(
            phase, wavelength_m=wavelength_m, method=method, illumination=illumination
        )
        fields = []
        start = self.canvas_n // 2 - self.n // 2
        for distance in distances:
            v = propagate(
                u,
                method,
                wavelength_m=wavelength_m,
                dx_m=self.pixel_pitch_m,
                distance_m=-(
                    self.eye_relief_m + positive(distance, "virtual distance")
                ),
                support_width_m=max(
                    self.pupil_support_width_m,
                    self.canvas_n * self.pixel_pitch_m
                    if full_grid
                    else self.n * self.observation_pitch_m,
                ),
            )
            if full_grid:
                fields.append(v)
            elif self.observation_pitch_m == self.pixel_pitch_m:
                fields.append(v[start : start + self.n, start : start + self.n])
            else:
                # Sampling an observation never changes the propagated state.
                positions = (
                    torch.arange(self.n, device=v.device, dtype=v.real.dtype)
                    - self.n // 2
                )
                positions = (
                    positions * self.observation_pitch_m / self.pixel_pitch_m
                    + self.canvas_n // 2
                )
                normalized = positions * 2 / (self.canvas_n - 1) - 1
                gy, gx = torch.meshgrid(normalized, normalized, indexing="ij")
                grid = torch.stack([gx, gy], -1)[None]
                channels = torch.stack([v.real, v.imag])[None]
                sampled = F.grid_sample(
                    channels, grid, mode="bilinear", align_corners=True
                )[0]
                fields.append(torch.complex(sampled[0], sampled[1]))
        return torch.stack(fields)
