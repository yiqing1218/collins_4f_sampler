import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image

from src.paper_optics import Eyepiece, OpticalSystem, propagate, wavefront_opd
from src.paper_metrics import image_metrics
from src.paper_scene import depth_layers, load_rgbd_scene


def test_zero_opd_and_wavelength_scaled_phase():
    lens = Eyepiece(
        focal_length_m=0.05, clear_diameter_m=160e-6, aberrations_m={"spherical": 60e-9}
    )
    opd = wavefront_opd(32, 8e-6, lens, device="cpu")
    assert float(opd[16, 16]) == pytest.approx(math.sqrt(5) * 60e-9)
    assert (
        torch.count_nonzero(
            wavefront_opd(32, 8e-6, Eyepiece(0.05, 160e-6), device="cpu")
        )
        == 0
    )
    with pytest.raises(ValueError, match="aberration"):
        wavefront_opd(32, 8e-6, Eyepiece(0.05, 160e-6, {"made_up": 1e-9}), device="cpu")


@pytest.mark.parametrize("method", ["fresnel_fft", "asm_exact", "collins"])
def test_three_methods_have_finite_phase_gradients(method):
    phase = torch.zeros((32, 32), requires_grad=True)
    field = propagate(
        torch.exp(1j * phase), method, wavelength_m=532e-9, dx_m=8e-6, distance_m=0.04
    )
    (field.real - 0.2).square().mean().backward()
    assert phase.grad is not None and torch.isfinite(phase.grad).all()


def test_system_geometry_and_reject_unsafe_sampling():
    system = OpticalSystem(
        n=32,
        padding_factor=2,
        pixel_pitch_m=8e-6,
        eyepiece_z_m=0.08,
        real_image_z_m=0.04,
        eye_relief_m=0.02,
        pupil_diameter_m=0.0003,
        eyepiece=Eyepiece(0.05, 0.0004),
    )
    assert system.virtual_distance_m == pytest.approx(0.2)
    assert system.magnification == pytest.approx(5)
    phase = torch.zeros((32, 32), requires_grad=True)
    result = system.reconstruct(phase, wavelength_m=532e-9, method="fresnel_fft")
    assert result.shape == (1, 32, 32)
    with pytest.raises(ValueError, match="sampling"):
        propagate(
            torch.ones((32, 32), dtype=torch.complex64),
            "collins",
            wavelength_m=532e-9,
            dx_m=80e-6,
            distance_m=0.001,
        )


def test_metrics_do_not_hide_brightness_error():
    a = np.linspace(0, 1, 32 * 32).reshape(32, 32)
    assert image_metrics(a, a, data_range=1)["ssim"] == pytest.approx(1)
    assert math.isinf(image_metrics(a, a, data_range=1)["psnr_db"])
    assert image_metrics(a * 0.5, a, data_range=1)["psnr_db"] < 20
    with pytest.raises(ValueError):
        image_metrics(a * np.nan, a, data_range=1)
    constant_ssim = image_metrics(
        np.ones((16, 16)) * 0.5, np.ones((16, 16)), data_range=1
    )["ssim"]
    assert constant_ssim == pytest.approx((1 + 0.01**2) / (1.25 + 0.01**2))


def test_observation_pitch_is_separate_from_slm_and_samples_physical_coordinates():
    system = OpticalSystem(
        n=32,
        padding_factor=4,
        pixel_pitch_m=8e-6,
        output_pixel_pitch_m=16e-6,
        eyepiece_z_m=0.08,
        real_image_z_m=0.04,
        eye_relief_m=0.02,
        pupil_diameter_m=0.0003,
        eyepiece=Eyepiece(0.05, 0.0004),
    )
    phase = torch.zeros((32, 32))
    full = system.reconstruct(
        phase, wavelength_m=532e-9, method="asm_exact", full_grid=True
    )
    observation = system.reconstruct(phase, wavelength_m=532e-9, method="asm_exact")
    indices = 64 + (torch.arange(32) - 16) * 2
    assert torch.allclose(
        observation, full[:, indices[:, None], indices[None, :]], atol=1e-6
    )
    with pytest.raises(ValueError, match="observation"):
        replace(system, output_pixel_pitch_m=80e-6)


def test_collins_and_fresnel_match_analytic_gaussian_on_resolved_grid():
    dx, wavelength, z, waist = 4e-6, 532e-9, 0.02, 40e-6
    x = (torch.arange(256, dtype=torch.float64) - 128) * dx
    y, x = torch.meshgrid(x, x, indexing="ij")
    u = torch.exp(-(x * x + y * y) / waist**2).to(torch.complex128)
    expected = waist * math.sqrt(1 + (wavelength * z / (math.pi * waist**2)) ** 2)
    for method in ("fresnel_fft", "collins"):
        field = propagate(u, method, wavelength_m=wavelength, dx_m=dx, distance_m=z)
        intensity = abs(field) ** 2
        measured = float(
            torch.sqrt(2 * (intensity * (x * x + y * y)).sum() / intensity.sum())
        )
        assert measured == pytest.approx(expected, rel=2e-5)


def test_collins_guard_band_does_not_count_as_illuminated_aperture():
    system = OpticalSystem(
        n=32,
        padding_factor=32,
        pixel_pitch_m=8e-6,
        output_pixel_pitch_m=32e-6,
        eyepiece_z_m=0.08,
        real_image_z_m=0.04,
        eye_relief_m=0.1,
        pupil_diameter_m=0.001,
        eyepiece=Eyepiece(0.05, 0.001),
    )
    system.validate_sampling([450e-9], [0.2], ["collins"])
    phase = torch.zeros((32, 32))
    result = system.reconstruct(phase, wavelength_m=450e-9, method="collins")
    assert torch.isfinite(result).all()
    reference = system.reconstruct(phase, wavelength_m=450e-9, method="fresnel_fft")
    error = torch.linalg.vector_norm(
        abs(result) ** 2 - abs(reference) ** 2
    ) / torch.linalg.vector_norm(abs(reference) ** 2)
    assert float(error) < 0.002


def test_reject_undersampled_eyepiece_phase():
    system = OpticalSystem(
        n=32,
        padding_factor=16,
        pixel_pitch_m=8e-6,
        eyepiece_z_m=0.08,
        real_image_z_m=0.04,
        eye_relief_m=0.1,
        pupil_diameter_m=0.001,
        eyepiece=Eyepiece(0.05, 0.0035),
    )
    with pytest.raises(ValueError, match="lens phase"):
        system.validate_sampling([450e-9], [0.2], ["asm_exact"])


def test_rgbd_layers_preserve_color_and_depth_assignment():
    scene = load_rgbd_scene({}, n=32)
    layers, masks = depth_layers(scene.rgb, scene.depth_m, [0.12, 0.2, 0.3])
    assert layers.shape == (3, 3, 32, 32)
    assert torch.allclose(layers.sum(0), scene.rgb)
    assert torch.all(masks.sum(0) == 1)
    assert scene.synthetic is True
    with pytest.raises(ValueError, match="depth"):
        depth_layers(scene.rgb, scene.depth_m * float("nan"), [0.12, 0.2, 0.3])


def test_real_rgbd_loader_converts_srgb_and_metric_depth_together(tmp_path):
    rgb_path, depth_path = tmp_path / "rgb.png", tmp_path / "depth.npy"
    rgb = np.zeros((8, 10, 3), dtype=np.uint8)
    rgb[..., 0] = 128
    Image.fromarray(rgb).save(rgb_path)
    depth = np.full((8, 10), 120.0, dtype=np.float32)
    depth[4:] = 200.0
    np.save(depth_path, depth)
    cfg = {
        "rgb_path": str(rgb_path),
        "depth_path": str(depth_path),
        "depth_scale_to_m": 0.001,
    }
    scene = load_rgbd_scene(cfg, n=32)
    assert scene.synthetic is False
    assert scene.rgb.shape == (3, 32, 32)
    assert float(scene.rgb[0].mean()) == pytest.approx(
        ((128 / 255 + 0.055) / 1.055) ** 2.4
    )
    assert float(scene.depth_m.min()) == pytest.approx(0.12)
    assert float(scene.depth_m.max()) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="scale"):
        load_rgbd_scene({**cfg, "depth_scale_to_m": -0.001}, n=32)
    np.save(depth_path, np.ones((7, 10)))
    with pytest.raises(ValueError, match="dimensions"):
        load_rgbd_scene(cfg, n=32)
