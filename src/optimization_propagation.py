"""Differentiable propagation operators for phase-only hologram optimization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch

from .abcd import propagation_matrix
from .asm import angular_spectrum_propagate, thin_lens_phase
from .collins import collins_scaled_grid, fixed_grid_sampling_risk
from .optics import circular_aperture_mask


@dataclass(frozen=True)
class VirtualImageGeometry:
    """Paraxial eyepiece geometry for one apparent virtual-image plane."""

    object_distance_m: float
    distance_from_eyepiece_m: float
    eye_relief_m: float
    pupil_to_virtual_m: float
    magnification: float
    distance_source: str


def derive_virtual_image_geometry(
    *,
    real_image_z_m: float,
    eyepiece_z_m: float,
    focal_length_m: float,
    eye_relief_m: float,
    distance_from_eyepiece_override_m: float | None = None,
) -> VirtualImageGeometry:
    """Derive apparent-image distance and magnification from thin-lens geometry."""
    real_z = float(real_image_z_m)
    eyepiece_z = float(eyepiece_z_m)
    focal_length = float(focal_length_m)
    eye_relief = float(eye_relief_m)
    if not all(math.isfinite(v) for v in (real_z, eyepiece_z, focal_length, eye_relief)):
        raise ValueError("virtual-image geometry values must be finite")
    if focal_length <= 0.0:
        raise ValueError("eyepiece focal length must be positive")
    if eye_relief <= 0.0:
        raise ValueError("eye relief must be positive")
    object_distance = eyepiece_z - real_z
    if object_distance <= 0.0:
        raise ValueError("eyepiece must be downstream of the real-image plane")

    if distance_from_eyepiece_override_m is None:
        if object_distance >= focal_length:
            raise ValueError("real-image plane must lie inside the eyepiece focal length")
        virtual_distance = focal_length * object_distance / (focal_length - object_distance)
        source = "thin_lens_equation"
    else:
        virtual_distance = float(distance_from_eyepiece_override_m)
        if not math.isfinite(virtual_distance) or virtual_distance <= 0.0:
            raise ValueError("virtual-image distance override must be finite and positive")
        source = "config_override"

    return VirtualImageGeometry(
        object_distance_m=object_distance,
        distance_from_eyepiece_m=virtual_distance,
        eye_relief_m=eye_relief,
        pupil_to_virtual_m=eye_relief + virtual_distance,
        magnification=virtual_distance / object_distance,
        distance_source=source,
    )


def _validate_square_field(field: torch.Tensor) -> None:
    if field.ndim != 2 or field.shape[0] != field.shape[1]:
        raise ValueError("field must be a square 2D tensor")
    if not field.is_complex():
        raise ValueError("field must be complex-valued")


def propagate_real_asm(
    field: torch.Tensor,
    *,
    wavelength_m: float,
    dx_m: float,
    distance_m: float,
    propagation_model: str = "paraxial",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Propagate an SLM field to a real image on one fixed ASM grid."""
    _validate_square_field(field)
    output = angular_spectrum_propagate(
        field,
        wavelength_m=float(wavelength_m),
        dx_m=float(dx_m),
        distance_m=float(distance_m),
        model=str(propagation_model),
    )
    return output, {
        "mode": "real_asm",
        "distance_m": float(distance_m),
        "input_pixel_pitch_m": float(dx_m),
        "output_pixel_pitch_m": float(dx_m),
        "propagation_model": str(propagation_model),
    }


def _scaled_free_space(
    field: torch.Tensor,
    *,
    wavelength_m: float,
    dx_in_m: float,
    dx_out_m: float,
    distance_m: float,
    segment_name: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    distance = float(distance_m)
    wavelength = float(wavelength_m)
    dx_in = float(dx_in_m)
    dx_out = float(dx_out_m)
    if not all(math.isfinite(v) for v in (distance, wavelength, dx_in, dx_out)):
        raise ValueError(f"{segment_name} propagation values must be finite")
    if distance == 0.0:
        raise ValueError(f"{segment_name} propagation distance must be nonzero")
    if wavelength <= 0.0 or dx_in <= 0.0 or dx_out <= 0.0:
        raise ValueError(f"{segment_name} wavelength and pixel pitches must be positive")

    n = int(field.shape[-1])
    risk = fixed_grid_sampling_risk(n, dx_in, dx_out, wavelength, distance)
    if risk > 1.0 + 1e-12:
        raise ValueError(
            f"unsafe Collins sampling in {segment_name}: risk={risk:.3f} > 1; "
            "increase propagation distance, reduce canvas size/pixel pitch, or change plane sampling"
        )
    matrix = propagation_matrix(distance)
    output, metadata = collins_scaled_grid(
        field,
        wavelength=wavelength,
        dx_in=dx_in,
        dx_out=dx_out,
        A=float(matrix[0, 0]),
        B=float(matrix[0, 1]),
        C=float(matrix[1, 0]),
        D=float(matrix[1, 1]),
    )
    return output, {
        "name": segment_name,
        "distance_m": distance,
        "sampling_risk": risk,
        **metadata,
    }


def propagate_virtual_custom(
    field: torch.Tensor,
    *,
    wavelength_m: float,
    dx_slm_m: float,
    dx_eyepiece_m: float,
    dx_pupil_m: float,
    dx_virtual_m: float,
    real_image_z_m: float,
    eyepiece_z_m: float,
    eyepiece_focal_length_m: float,
    eye_relief_m: float,
    pupil_diameter_m: float,
    pupil_center_x_m: float = 0.0,
    pupil_center_y_m: float = 0.0,
    virtual_distance_from_eyepiece_m: float | None = None,
) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor]:
    """Propagate through an eyepiece and one fixed pupil to an apparent virtual plane."""
    _validate_square_field(field)
    geometry = derive_virtual_image_geometry(
        real_image_z_m=real_image_z_m,
        eyepiece_z_m=eyepiece_z_m,
        focal_length_m=eyepiece_focal_length_m,
        eye_relief_m=eye_relief_m,
        distance_from_eyepiece_override_m=virtual_distance_from_eyepiece_m,
    )

    eyepiece_input, slm_to_eyepiece = _scaled_free_space(
        field,
        wavelength_m=wavelength_m,
        dx_in_m=dx_slm_m,
        dx_out_m=dx_eyepiece_m,
        distance_m=eyepiece_z_m,
        segment_name="slm_to_eyepiece",
    )
    lens = thin_lens_phase(
        int(field.shape[-1]),
        wavelength_m=float(wavelength_m),
        dx_m=float(dx_eyepiece_m),
        focal_length_m=float(eyepiece_focal_length_m),
        device=field.device,
        dtype=field.dtype,
    )
    eyepiece_output = eyepiece_input * lens
    pupil_field, eyepiece_to_pupil = _scaled_free_space(
        eyepiece_output,
        wavelength_m=wavelength_m,
        dx_in_m=dx_eyepiece_m,
        dx_out_m=dx_pupil_m,
        distance_m=eye_relief_m,
        segment_name="eyepiece_to_pupil",
    )
    pupil_mask = circular_aperture_mask(
        int(field.shape[-1]),
        dx_m=float(dx_pupil_m),
        diameter_m=float(pupil_diameter_m),
        center_x_m=float(pupil_center_x_m),
        center_y_m=float(pupil_center_y_m),
        device=field.device,
        dtype=pupil_field.real.dtype,
    )
    if not bool(torch.any(pupil_mask > 0).item()):
        raise ValueError("fixed pupil does not intersect the computational pupil grid")
    pupil_sampled = pupil_field * pupil_mask
    virtual_field, pupil_to_virtual = _scaled_free_space(
        pupil_sampled,
        wavelength_m=wavelength_m,
        dx_in_m=dx_pupil_m,
        dx_out_m=dx_virtual_m,
        distance_m=-geometry.pupil_to_virtual_m,
        segment_name="pupil_to_apparent_virtual_image",
    )

    metadata: dict[str, Any] = {
        "mode": "virtual_custom",
        "geometry": asdict(geometry),
        "virtual_distance_source": geometry.distance_source,
        "pupil_to_virtual_propagation_m": -geometry.pupil_to_virtual_m,
        "pupil_diameter_m": float(pupil_diameter_m),
        "pupil_center_x_m": float(pupil_center_x_m),
        "pupil_center_y_m": float(pupil_center_y_m),
        "pupil_transmission_samples": int(torch.count_nonzero(pupil_mask).item()),
        "segments": [slm_to_eyepiece, eyepiece_to_pupil, pupil_to_virtual],
        "plane_pixel_pitches_m": {
            "slm": float(dx_slm_m),
            "eyepiece": float(dx_eyepiece_m),
            "pupil": float(dx_pupil_m),
            "virtual": float(dx_virtual_m),
        },
    }
    return virtual_field, metadata, pupil_mask
