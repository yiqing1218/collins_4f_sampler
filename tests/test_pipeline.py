import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image

from src.pipeline import run_simulation


def test_small_pipeline_writes_physical_sampling_and_raw_amplitude(tmp_path: Path):
    cfg = {
        "n": 32,
        "wavelength_m": 532e-9,
        "pixel_pitch_m": 6.4e-6,
        "focal_length_m": 0.05,
        "sample_count": 21,
        "device": "cpu",
        "save_raw_complex": True,
        "save_overview": True,
    }
    result = run_simulation(cfg, tmp_path)
    assert result["sample_count"] == 21
    assert result["input_phase"] == "plane_zero_phase"
    assert result["sampling_mode"] == "natural_fft_collins"

    amp_png = sorted((tmp_path / "amplitude_png").glob("*.png"))
    amp_npy = sorted((tmp_path / "amplitude_raw").glob("*.npy"))
    amp_tif = sorted((tmp_path / "amplitude_float32_tiff").glob("*.tiff"))
    phase_png = sorted((tmp_path / "phase_png").glob("*.png"))
    phase_npy = sorted((tmp_path / "phase_raw").glob("*.npy"))
    raw = sorted((tmp_path / "complex_field").glob("*.npy"))
    coords = sorted((tmp_path / "coordinates").glob("*_x_m.npy"))
    assert len(amp_png) == len(amp_npy) == len(amp_tif) == len(phase_png) == len(phase_npy) == len(raw) == len(coords) == 21

    assert Image.open(amp_png[0]).size == (32, 32)
    assert Image.open(phase_png[0]).size == (32, 32)
    assert np.load(amp_npy[0]).dtype == np.float32
    assert np.load(raw[0]).dtype == np.complex64
    x0 = np.load(coords[0])
    assert x0.shape == (32,)
    assert math.isclose(float(x0[1] - x0[0]), 6.4e-6, rel_tol=0, abs_tol=1e-12)

    with open(tmp_path / "sampling_positions.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 21
    assert rows[5]["plane"] == "lens1_after"
    assert rows[10]["plane"] == "fourier_plane"
    assert rows[15]["plane"] == "lens2_after"
    assert rows[20]["plane"] == "image_plane"

    dx0 = 6.4e-6
    wl = 532e-9
    f = 0.05
    expected_fourier_dx = wl * f / (32 * dx0)
    assert math.isclose(float(rows[0]["dx_m"]), dx0, rel_tol=0, abs_tol=1e-15)
    assert math.isclose(float(rows[10]["dx_m"]), expected_fourier_dx, rel_tol=1e-12)
    assert math.isclose(float(rows[20]["dx_m"]), dx0, rel_tol=0, abs_tol=1e-15)
    assert float(rows[10]["field_width_mm"]) != float(rows[0]["field_width_mm"])

    assert (tmp_path / "overview_amplitude_physical.png").exists()
    assert (tmp_path / "overview_phase.png").exists()
