import math

import pytest
import torch

from src.optimization_propagation import (
    derive_virtual_image_geometry,
    propagate_real_asm,
    propagate_virtual_custom,
)


def test_derive_virtual_geometry_uses_thin_lens_equation_and_eye_relief():
    geometry = derive_virtual_image_geometry(
        real_image_z_m=0.04,
        eyepiece_z_m=0.08,
        focal_length_m=0.05,
        eye_relief_m=0.02,
    )

    assert math.isclose(geometry.object_distance_m, 0.04)
    assert math.isclose(geometry.distance_from_eyepiece_m, 0.20)
    assert math.isclose(geometry.pupil_to_virtual_m, 0.22)
    assert math.isclose(geometry.magnification, 5.0)
    assert geometry.distance_source == "thin_lens_equation"


def test_virtual_geometry_rejects_object_outside_eyepiece_focal_length():
    with pytest.raises(ValueError, match="inside the eyepiece focal length"):
        derive_virtual_image_geometry(
            real_image_z_m=0.02,
            eyepiece_z_m=0.08,
            focal_length_m=0.05,
            eye_relief_m=0.02,
        )


def test_real_asm_forward_preserves_shape_and_is_differentiable():
    phase = torch.zeros((32, 32), dtype=torch.float32, requires_grad=True)
    field = torch.exp(1j * phase)

    output, metadata = propagate_real_asm(
        field,
        wavelength_m=532e-9,
        dx_m=8e-6,
        distance_m=0.04,
        propagation_model="paraxial",
    )
    torch.mean(torch.abs(output - (0.3 + 0.1j)) ** 2).backward()

    assert output.shape == field.shape
    assert torch.isfinite(output.real).all()
    assert torch.isfinite(output.imag).all()
    assert phase.grad is not None
    assert torch.isfinite(phase.grad).all()
    assert metadata == {
        "mode": "real_asm",
        "distance_m": 0.04,
        "input_pixel_pitch_m": 8e-6,
        "output_pixel_pitch_m": 8e-6,
        "propagation_model": "paraxial",
    }


def test_virtual_forward_applies_fixed_offset_pupil_and_negative_total_distance():
    phase = torch.zeros((32, 32), dtype=torch.float32, requires_grad=True)
    field = torch.exp(1j * phase)

    output, metadata, mask = propagate_virtual_custom(
        field,
        wavelength_m=532e-9,
        dx_slm_m=8e-6,
        dx_eyepiece_m=8e-6,
        dx_pupil_m=8e-6,
        dx_virtual_m=8e-6,
        real_image_z_m=0.04,
        eyepiece_z_m=0.08,
        eyepiece_focal_length_m=0.05,
        eye_relief_m=0.02,
        pupil_diameter_m=64e-6,
        pupil_center_x_m=16e-6,
        pupil_center_y_m=-8e-6,
    )
    torch.mean(torch.abs(output - (0.2 + 0.4j)) ** 2).backward()

    assert output.shape == field.shape
    assert metadata["mode"] == "virtual_custom"
    assert metadata["pupil_to_virtual_propagation_m"] == pytest.approx(-0.22)
    assert metadata["virtual_distance_source"] == "thin_lens_equation"
    assert metadata["pupil_center_x_m"] == pytest.approx(16e-6)
    assert metadata["pupil_center_y_m"] == pytest.approx(-8e-6)
    assert float(mask[15, 18]) == 1.0
    assert float(mask[0, 0]) == 0.0
    assert phase.grad is not None
    assert torch.isfinite(phase.grad).all()


def test_virtual_forward_rejects_pupil_outside_computational_grid():
    field = torch.ones((32, 32), dtype=torch.complex64)

    with pytest.raises(ValueError, match="does not intersect"):
        propagate_virtual_custom(
            field,
            wavelength_m=532e-9,
            dx_slm_m=8e-6,
            dx_eyepiece_m=8e-6,
            dx_pupil_m=8e-6,
            dx_virtual_m=8e-6,
            real_image_z_m=0.04,
            eyepiece_z_m=0.08,
            eyepiece_focal_length_m=0.05,
            eye_relief_m=0.02,
            pupil_diameter_m=32e-6,
            pupil_center_x_m=2e-3,
            pupil_center_y_m=0.0,
        )
