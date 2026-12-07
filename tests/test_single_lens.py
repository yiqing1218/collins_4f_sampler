"""Numerical checks for the PyCharm single-lens entry point."""
import numpy as np
import pytest
from PIL import Image

from run_single_lens_collins import build_input_field, load_intensity, propagate_single_lens


@pytest.mark.parametrize("z2", [0.06, 0.30])
def test_collins_matches_direct_rectangular_quadrature(z2):
    rng = np.random.default_rng(4)
    field = rng.normal(size=(7, 10)) + 1j * rng.normal(size=(7, 10))
    wl, dx, z1, f = 532e-9, 7e-6, 0.12, 0.08
    out, x2, y2, info = propagate_single_lens(
        field, wavelength_m=wl, pixel_pitch_m=dx, z1_m=z1, z2_m=z2, focal_length_m=f
    )
    a, b, _, d = np.asarray(info["abcd"]).ravel()
    x1 = (np.arange(10) - 5) * dx
    y1 = (np.arange(7) - 3) * dx
    r1 = y1[:, None] ** 2 + x1[None, :] ** 2
    kx = np.exp(-2j * np.pi * x2[:, None] * x1[None, :] / (wl * b))
    ky = np.exp(-2j * np.pi * y2[:, None] * y1[None, :] / (wl * b))
    ref = ky @ (field * np.exp(1j * np.pi * a * r1 / (wl * b))) @ kx.T
    ref *= dx**2 / (1j * wl * b)
    ref *= np.exp(1j * np.pi * d * (y2[:, None] ** 2 + x2[None, :] ** 2) / (wl * b))
    ref *= np.exp(2j * np.pi * (z1 + z2) / wl)
    np.testing.assert_allclose(out, ref, rtol=2e-12, atol=2e-12)
    assert np.all(np.diff(x2) > 0) and np.all(np.diff(y2) > 0)
    np.testing.assert_allclose(info["output_power"], info["input_power"], rtol=1e-12)


def test_imaging_limit_has_correct_inversion_magnification_and_curvature():
    field = np.arange(80).reshape(8, 10).astype(complex)
    wl, dx, f = 532e-9, 6e-6, 0.05
    out, x, y, info = propagate_single_lens(
        field, wavelength_m=wl, pixel_pitch_m=dx, z1_m=3*f, z2_m=1.5*f, focal_length_m=f
    )
    np.testing.assert_allclose(np.abs(out), 2 * field[::-1, ::-1].real)
    assert info["method"] == "imaging_limit"
    np.testing.assert_allclose(np.diff(x), dx / 2)
    c, a = -1 / f, -0.5
    ref = field[::-1, ::-1] / a * np.exp(1j*np.pi*c/(wl*a)*(y[:, None]**2+x[None, :]**2))
    ref *= np.exp(2j*np.pi*(4.5*f)/wl)
    np.testing.assert_allclose(out, ref, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(info["output_power"], info["input_power"], rtol=1e-12)


def test_zero_distances_apply_only_lens_phase():
    field = np.ones((9, 12), dtype=complex)
    wl, dx, f = 532e-9, 8e-6, 0.1
    out, x, y, _ = propagate_single_lens(
        field, wavelength_m=wl, pixel_pitch_m=dx, z1_m=0, z2_m=0, focal_length_m=f
    )
    np.testing.assert_allclose(out, np.exp(-1j*np.pi/(wl*f)*(y[:, None]**2+x[None, :]**2)))


def test_input_is_sqrt_intensity_and_random_phase_is_repeatable():
    intensity = np.array([[0, 0.25], [0.5, 1.0]])
    flat = build_input_field(intensity, "uniform", 0.7, 42)
    np.testing.assert_allclose(np.abs(flat)**2, intensity, atol=1e-15)
    np.testing.assert_allclose(np.angle(flat)[intensity > 0], 0.7)
    first = build_input_field(intensity, "random", 0, 42)
    np.testing.assert_array_equal(first, build_input_field(intensity, "random", 0, 42))
    assert not np.allclose(first, build_input_field(intensity, "random", 0, 43))


def test_uint16_input_preserves_intensity_levels_and_geometry(tmp_path):
    values = np.array([[0, 1, 256], [1024, 32768, 65535]], dtype=np.uint16)
    path = tmp_path / "intensity.png"
    Image.fromarray(values).save(path)
    np.testing.assert_allclose(load_intensity(path), values / 65535)


@pytest.mark.parametrize("key,value", [("focal_length_m", 0), ("z1_m", -0.1), ("wavelength_m", np.nan)])
def test_invalid_physical_parameters_fail_early(key, value):
    args = dict(wavelength_m=532e-9, pixel_pitch_m=8e-6, z1_m=0.1, z2_m=0.1, focal_length_m=0.1)
    args[key] = value
    with pytest.raises(ValueError):
        propagate_single_lens(np.ones((8, 8)), **args)


@pytest.mark.parametrize("mode", ["uniform", "random"])
def test_pycharm_main_reads_image_and_saves_quantitative_results(tmp_path, monkeypatch, mode):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import run_single_lens_collins as script

    path = tmp_path / "input.png"
    Image.fromarray(np.arange(240, dtype=np.uint8).reshape(12, 20)).save(path)
    monkeypatch.setattr(script, "INPUT_IMAGE", str(path))
    monkeypatch.setattr(script, "OUTPUT_DIR", str(tmp_path / "result"))
    monkeypatch.setattr(script, "PHASE_MODE", mode)
    monkeypatch.setattr(script, "SHOW_FIGURE", False)
    script.main()
    directory = tmp_path / "result"
    for name in ["output_intensity.png", "output_phase.png", "overview.png", "parameters.json", "result.npz"]:
        assert (directory / name).is_file()
    with np.load(directory / "result.npz") as data:
        assert data["output_intensity"].shape == (12, 20)
        np.testing.assert_allclose(np.abs(data["output_complex_field"])**2, data["output_intensity"])
        np.testing.assert_allclose(data["output_phase"], np.angle(data["output_complex_field"]))
