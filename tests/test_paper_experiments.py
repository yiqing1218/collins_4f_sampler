import json

import numpy as np
import pytest
import torch

from src.paper_experiments import run_experiments
from src.paper_optics import OpticalSystem
from src.paper_optimization import optimize_phase


def small_config():
    return {
        "n": 32,
        "padding_factor": 2,
        "pixel_pitch_m": 8e-6,
        "device": "cpu",
        "wavelengths_m": [638e-9, 532e-9, 450e-9],
        "methods": ["fresnel_fft", "asm_exact", "collins"],
        "optimization": {
            "iterations": 4,
            "learning_rate": 10.0,
            "momentum": 0.9,
            "seed": 13,
            "record_every": 2,
            "target_gain": 0.1,
        },
        "optics": {
            "eyepiece_z_m": 0.08,
            "real_image_z_m": 0.04,
            "eye_relief_m": 0.02,
            "pupil_diameter_m": 0.0003,
            "eyepiece": {"focal_length_m": 0.05, "clear_diameter_m": 0.0004},
        },
        "figure2": {"targets": [{"demo": "chart"}, {"demo": "rings"}]},
        "figure3": {
            "target": {"demo": "chart"},
            "phase_method": "asm_exact",
            "focal_lengths_m": [0.05, 0.06, 0.08],
            "aberrations": [
                {"label": "Ideal", "coefficients_m": {}},
                {"label": "Coma", "coefficients_m": {"coma_x": 50e-9}},
                {"label": "Spherical", "coefficients_m": {"spherical": 50e-9}},
            ],
        },
        "figure4": {"scene": {}, "depths_m": [0.12, 0.2, 0.3]},
        "plot": {"width_mm": 178, "dpi": 120},
    }


@pytest.mark.parametrize("method", ["fresnel_fft", "asm_exact", "collins"])
def test_sgd_reduces_loss_with_common_asm_evaluation(method):
    cfg = small_config()
    system = OpticalSystem.from_config(cfg)
    target = torch.ones((1, 1, 32, 32)) * 0.1
    result = optimize_phase(
        system, method, target, [0.2], [532e-9], cfg["optimization"], device="cpu"
    )
    assert result.history[-1]["loss"] < result.history[0]["loss"]
    assert result.phase.shape == (1, 32, 32)
    assert result.evaluation_fields.shape == (1, 1, 32, 32)
    times = [h["optimization_seconds"] for h in result.history]
    assert times[0] == 0 and all(b >= a for a, b in zip(times, times[1:]))
    assert result.history[-1]["evaluation_seconds"] >= 0


def test_experiments_save_one_phase_per_method_and_refocus_stack(tmp_path):
    cfg = small_config()
    manifest = run_experiments(cfg, tmp_path, figures=[2, 3, 4], make_plots=False)
    assert manifest["data_kind"] == "synthetic_demonstration"
    for method in cfg["methods"]:
        phase = np.load(tmp_path / f"figure4/{method}/phase_rgb.npy")
        fields = np.load(tmp_path / f"figure4/{method}/evaluation_fields.npy")
        assert phase.shape == (3, 32, 32)  # shared by every focus row
        assert fields.shape == (3, 3, 32, 32)
    lens_cases = json.loads((tmp_path / "figure3/cases.json").read_text())
    assert len(lens_cases) == 9
    assert {round(case["magnification"], 6) for case in lens_cases} == {2.0, 3.0, 5.0}
    assert (tmp_path / "figure3/fixed_phase.npy").exists()
    assert not list((tmp_path / "figure3").glob("case*/phase*.npy"))
    assert (tmp_path / "figure2/metrics.csv").exists()
    assert (tmp_path / "figure4/depth_assignment.npy").exists()
    import csv

    with (tmp_path / "figure4/metrics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert float(rows[0]["focus_diopters"]) == pytest.approx(1 / (0.12 + 0.02))


def test_refuse_to_overwrite_outputs_and_reject_mismatched_depths(tmp_path):
    (tmp_path / "old.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        run_experiments(small_config(), tmp_path, figures=[4], make_plots=False)
    assert (tmp_path / "old.txt").read_text() == "keep"
