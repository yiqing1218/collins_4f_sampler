import torch

from src.input_field import make_test_intensity, make_initial_field


def test_test_intensity_is_deterministic_and_bounded():
    a = make_test_intensity(128)
    b = make_test_intensity(128)
    assert torch.equal(a, b)
    assert a.shape == (128, 128)
    assert float(a.min()) >= 0.0
    assert float(a.max()) <= 1.0
    assert float(a.std()) > 0.05


def test_initial_field_uses_sqrt_intensity_and_plane_phase():
    intensity, phase, field = make_initial_field(96)
    assert torch.allclose(phase, torch.zeros_like(phase))
    assert torch.allclose(torch.abs(field) ** 2, intensity, atol=1e-6, rtol=1e-5)
    assert torch.allclose(field.imag, torch.zeros_like(field.imag), atol=1e-7)
    assert torch.allclose(field.real, torch.sqrt(intensity), atol=1e-6, rtol=1e-5)
