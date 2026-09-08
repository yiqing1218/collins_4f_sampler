import math

import torch


def test_asm_free_space_preserves_a_uniform_plane_wave_intensity():
    from src.asm import angular_spectrum_propagate

    u = torch.ones((32, 32), dtype=torch.complex64)
    got = angular_spectrum_propagate(u, wavelength_m=532e-9, dx_m=6.4e-6, distance_m=0.05)
    assert torch.allclose(torch.abs(got), torch.ones_like(torch.abs(got)), atol=2e-5, rtol=2e-5)


def test_thin_lens_phase_has_unit_modulus_and_expected_center_value():
    from src.asm import thin_lens_phase

    phase = thin_lens_phase(32, wavelength_m=532e-9, dx_m=6.4e-6, focal_length_m=0.05, device="cpu")
    assert torch.allclose(torch.abs(phase), torch.ones_like(torch.abs(phase)), atol=1e-6, rtol=0.0)
    assert torch.isclose(phase[16, 16], torch.tensor(1.0 + 0.0j), atol=1e-6, rtol=0.0)
