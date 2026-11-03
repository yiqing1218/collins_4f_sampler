import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from src.optimization_io import (
    load_illumination_amplitude,
    load_target_intensity,
    optimization_preview_uint16,
    save_checkpoint_atomic,
    save_optimization_outputs,
)
from src.optimization import (
    amplitude_mse_loss,
    run_hologram_optimization,
    validate_optimization_config,
)


def make_smoke_config(mode: str, *, iterations: int = 20) -> dict:
    return {
        "n": 32,
        "wavelength_m": 532e-9,
        "pixel_pitch_m": 8e-6,
        "padding_factor": 1,
        "device": "cpu",
        "target": {},
        "illumination": {},
        "optimization": {
            "mode": mode,
            "iterations": iterations,
            "learning_rate": 0.5,
            "momentum": 0.0,
            "weight_decay": 0.0,
            "seed": 13,
            "phase_initialization": "random",
            "power_weight": 0.05,
            "target_gain": 1.0,
            "checkpoint_interval": 10,
            "display_percentile": 99.0,
            "log_interval": 0,
        },
        "real_image": {
            "distance_m": 0.04,
            "propagation_model": "paraxial",
        },
        "eyepiece": {
            "distance_from_slm_m": 0.08,
            "focal_length_m": 0.05,
            "pixel_pitch_m": 8e-6,
        },
        "pupil": {
            "eye_relief_m": 0.02,
            "diameter_m": 64e-6,
            "center_x_m": 0.0,
            "center_y_m": 0.0,
            "pixel_pitch_m": 8e-6,
        },
        "virtual_image": {"pixel_pitch_m": 8e-6},
    }


def test_target_defaults_to_repository_chart():
    target = load_target_intensity({}, n=32, device=torch.device("cpu"))

    assert target.shape == (32, 32)
    assert target.dtype == torch.float32
    assert 0.0 <= float(target.min()) <= float(target.max()) <= 1.0
    assert float(target.max()) == pytest.approx(1.0)


def test_optimization_preview_uint16_uses_local_percentile_scaling():
    values = np.array([[0.0, 1.0], [2.0, 100.0]], dtype=np.float32)

    preview = optimization_preview_uint16(values, percentile=75.0)

    assert preview.dtype == np.uint16
    assert preview[0, 0] == 0
    assert preview[-1, -1] == 65535
    assert 0 < preview[0, 1] < preview[1, 0] < 65535


def test_image_target_is_resized_and_normalized_once(tmp_path: Path):
    source = np.array([[0, 64], [128, 128]], dtype=np.uint8)
    image_path = tmp_path / "target.png"
    Image.fromarray(source, mode="L").save(image_path)

    target = load_target_intensity(
        {"image_path": str(image_path)},
        n=4,
        device=torch.device("cpu"),
    )

    assert target.shape == (4, 4)
    assert torch.isfinite(target).all()
    assert float(target.min()) >= 0.0
    assert float(target.max()) == pytest.approx(1.0)


def test_illumination_defaults_to_uniform_amplitude():
    amplitude = load_illumination_amplitude({}, n=8, device=torch.device("cpu"))

    assert amplitude.shape == (8, 8)
    assert amplitude.dtype == torch.float32
    assert torch.equal(amplitude, torch.ones_like(amplitude))


def test_illumination_rejects_mismatched_or_negative_array(tmp_path: Path):
    wrong_shape = tmp_path / "wrong.npy"
    np.save(wrong_shape, np.ones((7, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        load_illumination_amplitude(
            {"amplitude_path": str(wrong_shape)},
            n=8,
            device=torch.device("cpu"),
        )

    negative = tmp_path / "negative.npy"
    np.save(negative, -np.ones((8, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="nonnegative"):
        load_illumination_amplitude(
            {"amplitude_path": str(negative)},
            n=8,
            device=torch.device("cpu"),
        )


def test_atomic_checkpoint_contains_phase_and_iteration(tmp_path: Path):
    phase = np.zeros((8, 8), dtype=np.float32)

    path = save_checkpoint_atomic(tmp_path, iteration=7, phase=phase)
    with np.load(path) as data:
        assert int(data["iteration"]) == 7
        assert np.array_equal(data["phase"], phase)

    assert path.name == "iteration_0007.npz"
    assert not list(tmp_path.glob("*.tmp.npz"))


def test_final_output_writer_preserves_quantitative_arrays(tmp_path: Path):
    phase = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False, dtype=np.float32).reshape(8, 8)
    target = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(8, 8)
    reconstruction = np.flipud(target).copy()
    field = np.sqrt(reconstruction).astype(np.complex64) * np.exp(0.25j)
    history = [
        {"iteration": 0, "total_loss": 1.0, "image_loss": 0.8, "power_loss": 0.2},
        {"iteration": 1, "total_loss": 0.5, "image_loss": 0.4, "power_loss": 0.1},
    ]

    save_optimization_outputs(
        tmp_path,
        phase=phase,
        target_intensity=target,
        reconstruction_field=field,
        reconstruction_intensity=reconstruction,
        loss_history=history,
        config={"optimization": {"mode": "real_asm"}},
        summary={"initial_loss": 1.0, "final_loss": 0.5},
        display_percentile=99.0,
    )

    assert np.array_equal(np.load(tmp_path / "hologram" / "phase_raw.npy"), phase)
    assert np.array_equal(np.load(tmp_path / "target" / "intensity_raw.npy"), target)
    assert np.array_equal(
        np.load(tmp_path / "reconstruction" / "intensity_raw.npy"), reconstruction
    )
    assert np.array_equal(
        np.load(tmp_path / "reconstruction" / "complex_field.npy"), field
    )
    assert (tmp_path / "reconstruction" / "intensity_float32.tiff").exists()
    assert (tmp_path / "hologram" / "phase.png").exists()
    assert (tmp_path / "target" / "intensity.png").exists()
    assert (tmp_path / "reconstruction" / "intensity.png").exists()
    assert (tmp_path / "loss_history.csv").read_text(encoding="utf-8").splitlines()[0] == (
        "iteration,total_loss,image_loss,power_loss"
    )
    assert (tmp_path / "config_used.json").exists()
    assert (tmp_path / "summary.json").exists()


def test_amplitude_loss_uses_absolute_intensity_without_peak_normalization():
    target = torch.tensor([[1.0, 0.25]], dtype=torch.float32)
    exact = torch.tensor([[1.0, 0.25]], dtype=torch.float32)
    dim = torch.tensor([[0.25, 0.0625]], dtype=torch.float32)

    exact_loss = amplitude_mse_loss(exact, target)
    dim_loss = amplitude_mse_loss(dim, target)

    assert float(exact_loss) == pytest.approx(0.0, abs=1e-10)
    assert float(dim_loss) > 0.0


def test_virtual_mode_rejects_real_image_outside_eyepiece_focal_length():
    config = make_smoke_config("virtual_custom")
    config["real_image"]["distance_m"] = 0.02
    config["eyepiece"]["distance_from_slm_m"] = 0.08
    config["eyepiece"]["focal_length_m"] = 0.05

    with pytest.raises(ValueError, match="inside the eyepiece focal length"):
        validate_optimization_config(config)


@pytest.mark.parametrize("mode", ["real_asm", "virtual_custom"])
def test_short_sgd_run_reduces_loss_and_writes_outputs(tmp_path: Path, mode: str):
    config = make_smoke_config(mode, iterations=20)
    output = tmp_path / mode

    result = run_hologram_optimization(config, output)

    assert result["mode"] == mode
    assert result["optimizer"] == "torch.optim.SGD"
    assert result["final_loss"] < result["initial_loss"]
    assert result["iterations"] == 20
    assert (output / "hologram" / "phase_raw.npy").exists()
    assert (output / "reconstruction" / "complex_field.npy").exists()
    assert (output / "reconstruction" / "intensity_raw.npy").exists()
    assert (output / "target" / "intensity_raw.npy").exists()
    assert (output / "loss_history.csv").exists()
    assert (output / "config_used.json").exists()
    assert (output / "summary.json").exists()
    assert (output / "checkpoints" / "iteration_0010.npz").exists()
    assert (output / "checkpoints" / "iteration_0020.npz").exists()

    intensity = np.load(output / "reconstruction" / "intensity_raw.npy")
    assert intensity.shape == (32, 32)
    assert np.isfinite(intensity).all()


def test_cli_smoke_creates_summary(tmp_path: Path):
    project_root = Path(__file__).resolve().parents[1]
    config = make_smoke_config("real_asm", iterations=1)
    config["optimization"]["checkpoint_interval"] = 0
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "cli_run"

    completed = subprocess.run(
        [
            sys.executable,
            "optimize_hologram_sgd.py",
            "--config",
            str(config_path),
            "--out",
            str(output),
        ],
        cwd=project_root,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "real_asm"
    assert summary["optimizer"] == "torch.optim.SGD"
