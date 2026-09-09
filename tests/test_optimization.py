from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from src.optimization_io import (
    load_illumination_amplitude,
    load_target_intensity,
    save_checkpoint_atomic,
    save_optimization_outputs,
)


def test_target_defaults_to_repository_chart():
    target = load_target_intensity({}, n=32, device=torch.device("cpu"))

    assert target.shape == (32, 32)
    assert target.dtype == torch.float32
    assert 0.0 <= float(target.min()) <= float(target.max()) <= 1.0
    assert float(target.max()) == pytest.approx(1.0)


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
