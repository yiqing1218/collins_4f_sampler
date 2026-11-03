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
    assert math.isclose(float(rows[0]["dx_m"]), dx0, rel_tol=0, abs_tol=1e-15)
    expected_fourier_dx = wl * f / (32 * dx0)
    assert math.isclose(float(rows[10]["dx_m"]), expected_fourier_dx, rel_tol=1e-12)
    assert math.isclose(float(rows[20]["dx_m"]), dx0, rel_tol=0, abs_tol=1e-15)
    assert float(rows[10]["field_width_mm"]) != float(rows[0]["field_width_mm"])

    assert (tmp_path / "overview_amplitude_physical.png").exists() is False
    assert (tmp_path / "overview_intensity_physical.png").exists() is False
    assert (tmp_path / "overview_intensity.png").exists()
    assert (tmp_path / "overview_phase.png").exists()


def test_pipeline_virtual_image_and_fourier_aperture_features(tmp_path: Path):
    cfg = {
        "n": 32,
        "wavelength_m": 532e-9,
        "pixel_pitch_m": 6.4e-6,
        "focal_length_m": 0.05,
        "sample_count": 21,
        "device": "cpu",
        "save_raw_complex": True,
        "save_overview": False,
        "virtual_image": {
            "enabled": True,
            "distance_from_lens_m": 0.03,
            "output_pixel_pitch_m": 7.0e-6,
        },
        "fourier_aperture": {
            "enabled": True,
            "diameter_m": 0.0015,
            "center_x_m": 0.0002,
            "center_y_m": -0.0001,
        },
    }
    result = run_simulation(cfg, tmp_path)
    assert result["virtual_image"]["enabled"] is True
    assert result["fourier_aperture"]["enabled"] is True

    virtual_dir = tmp_path / "virtual_image"
    assert (virtual_dir / "complex_field.npy").exists()
    assert (virtual_dir / "amplitude_raw.npy").exists()
    assert (virtual_dir / "amplitude_float32.tiff").exists()
    assert (virtual_dir / "phase_raw.npy").exists()
    assert (virtual_dir / "x_m.npy").exists()
    with open(virtual_dir / "metadata.json", encoding="utf-8") as f:
        vm = __import__("json").load(f)
    assert math.isclose(vm["propagation_distance_m"], -0.03, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(vm["output_pixel_pitch_m"], 7.0e-6, rel_tol=0.0, abs_tol=1e-15)

    filt_dir = tmp_path / "fourier_filter"
    assert (filt_dir / "mask.npy").exists()
    assert (filt_dir / "mask.png").exists()
    assert (filt_dir / "before_filter_complex.npy").exists()
    assert (filt_dir / "after_filter_complex.npy").exists()
    with open(filt_dir / "metadata.json", encoding="utf-8") as f:
        fm = __import__("json").load(f)
    assert 0.0 < fm["power_transmission"] < 1.0

    with open(tmp_path / "sampling_positions.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[10]["filter_applied"] == "True"
    assert rows[11]["propagation_branch"] == "aperture_filtered_piecewise_natural"
    assert rows[20]["propagation_branch"] == "aperture_filtered_piecewise_natural"
    p10 = float(rows[10]["power_relative_to_input"])
    assert math.isclose(float(rows[11]["power_relative_to_input"]), p10, rel_tol=2e-5)
    assert math.isclose(float(rows[20]["power_relative_to_input"]), p10, rel_tol=2e-5)


def test_aperture_can_be_placed_at_an_arbitrary_axial_position_and_blocks_complex_field(tmp_path: Path):
    cfg = {
        "n": 32,
        "wavelength_m": 532e-9,
        "pixel_pitch_m": 6.4e-6,
        "focal_length_m": 0.05,
        "sample_count": 21,
        "device": "cpu",
        "save_raw_complex": True,
        "save_overview": False,
        "input_total_power_w": 2.0e-3,
        "fourier_aperture": {
            "enabled": True,
            "position_z_m": 0.075,
            "diameter_m": 0.0015,
            "center_x_m": 0.0002,
            "center_y_m": -0.0001,
        },
        "asm_comparison": {"enabled": True, "padding_factor": 21},
    }
    result = run_simulation(cfg, tmp_path)

    assert result["input_total_power_w"] == 2.0e-3
    assert result["intensity_units"] == "W/m^2"
    assert result["fourier_aperture"]["position_z_m"] == 0.075
    assert result["asm_comparison"]["enabled"] is True

    with open(tmp_path / "sampling_positions.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[7]["filter_applied"] == "False"  # z = 70 mm, before the aperture
    assert rows[8]["filter_applied"] == "True"   # z = 80 mm, after the aperture
    assert math.isclose(float(rows[0]["total_power"]), 2.0e-3, rel_tol=2e-5)

    filt_dir = tmp_path / "fourier_filter"
    mask = np.load(filt_dir / "mask.npy")
    after = np.load(filt_dir / "after_filter_complex.npy")
    assert np.array_equal(after[mask == 0], np.zeros(np.count_nonzero(mask == 0), dtype=after.dtype))

    assert (tmp_path / "intensity_raw" / "20_z0200.0mm.npy").exists()
    assert (tmp_path / "asm_comparison" / "comparison.json").exists()
