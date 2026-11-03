"""Input and checkpoint helpers for hologram optimization."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
import torch

from .input_field import make_test_intensity
from .io_utils import (
    phase_to_uint16,
    save_float32_tiff,
    save_gray_png16,
)


def optimization_preview_uint16(
    values: np.ndarray,
    *,
    percentile: float = 99.5,
) -> np.ndarray:
    """Create a per-image preview without changing the saved raw result."""
    p = float(percentile)
    if not 0.0 < p <= 100.0:
        raise ValueError("percentile must lie in (0, 100]")
    data = np.asarray(values, dtype=np.float32)
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return np.zeros(data.shape, dtype=np.uint16)
    black = float(np.min(finite))
    white = float(np.percentile(finite, p))
    if white <= black:
        return np.zeros(data.shape, dtype=np.uint16)
    normalized = np.clip((data - black) / (white - black), 0.0, 1.0)
    normalized[~np.isfinite(normalized)] = 0.0
    return np.rint(normalized * 65535.0).astype(np.uint16)


def load_target_intensity(
    config: Mapping[str, Any],
    *,
    n: int,
    device: torch.device,
) -> torch.Tensor:
    """Load one square target intensity and normalize it once to unit peak."""
    size = int(n)
    if size <= 0:
        raise ValueError("target size n must be positive")
    image_path = config.get("image_path")
    if image_path:
        path = Path(str(image_path))
        if not path.is_file():
            raise FileNotFoundError(f"target image not found: {path}")
        with Image.open(path) as image:
            grayscale = image.convert("L").resize((size, size), Image.Resampling.BILINEAR)
            array = np.asarray(grayscale, dtype=np.float32) / 255.0
        target = torch.from_numpy(array.copy())
    else:
        target = make_test_intensity(size)

    target = target.to(device=device, dtype=torch.float32)
    if not bool(torch.isfinite(target).all().item()) or bool(torch.any(target < 0).item()):
        raise ValueError("target intensity must be finite and nonnegative")
    peak = float(torch.max(target).item())
    if peak <= 0.0:
        raise ValueError("target intensity must contain at least one positive sample")
    return target / peak


def load_illumination_amplitude(
    config: Mapping[str, Any],
    *,
    n: int,
    device: torch.device,
) -> torch.Tensor:
    """Load a finite nonnegative SLM illumination amplitude."""
    size = int(n)
    if size <= 0:
        raise ValueError("illumination size n must be positive")
    amplitude_path = config.get("amplitude_path")
    if amplitude_path:
        path = Path(str(amplitude_path))
        if not path.is_file():
            raise FileNotFoundError(f"illumination amplitude not found: {path}")
        array = np.asarray(np.load(path), dtype=np.float32)
        if array.shape != (size, size):
            raise ValueError(
                f"illumination amplitude shape must be {(size, size)}, got {array.shape}"
            )
        amplitude = torch.from_numpy(array.copy()).to(device=device)
    else:
        amplitude = torch.ones((size, size), dtype=torch.float32, device=device)

    if not bool(torch.isfinite(amplitude).all().item()):
        raise ValueError("illumination amplitude must be finite")
    if bool(torch.any(amplitude < 0).item()):
        raise ValueError("illumination amplitude must be nonnegative")
    if float(torch.max(amplitude).item()) <= 0.0:
        raise ValueError("illumination amplitude must contain at least one positive sample")
    return amplitude.to(dtype=torch.float32)


def save_checkpoint_atomic(
    checkpoint_dir: str | Path,
    *,
    iteration: int,
    phase: np.ndarray,
) -> Path:
    """Atomically save one completed phase checkpoint."""
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    step = int(iteration)
    if step < 0:
        raise ValueError("checkpoint iteration must be nonnegative")
    phase_array = np.asarray(phase, dtype=np.float32)
    final_path = directory / f"iteration_{step:04d}.npz"
    temporary_path = directory / f"iteration_{step:04d}.tmp.npz"
    np.savez_compressed(temporary_path, iteration=np.int64(step), phase=phase_array)
    os.replace(temporary_path, final_path)
    return final_path


def save_optimization_outputs(
    out_dir: str | Path,
    *,
    phase: np.ndarray,
    target_intensity: np.ndarray,
    reconstruction_field: np.ndarray,
    reconstruction_intensity: np.ndarray,
    loss_history: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    summary: Mapping[str, Any],
    display_percentile: float = 99.5,
) -> None:
    """Save auditable raw results and independently exposed PNG previews."""
    output = Path(out_dir)
    hologram_dir = output / "hologram"
    target_dir = output / "target"
    reconstruction_dir = output / "reconstruction"
    for directory in (output, hologram_dir, target_dir, reconstruction_dir):
        directory.mkdir(parents=True, exist_ok=True)

    phase_array = np.asarray(phase, dtype=np.float32)
    target_array = np.asarray(target_intensity, dtype=np.float32)
    field_array = np.asarray(reconstruction_field)
    intensity_array = np.asarray(reconstruction_intensity, dtype=np.float32)
    if not (
        phase_array.shape
        == target_array.shape
        == field_array.shape
        == intensity_array.shape
    ):
        raise ValueError("phase, target and reconstruction arrays must have identical shapes")
    if not np.iscomplexobj(field_array):
        raise ValueError("reconstruction_field must be complex-valued")
    if not loss_history:
        raise ValueError("loss_history must contain at least one record")

    np.save(hologram_dir / "phase_raw.npy", phase_array)
    np.save(target_dir / "intensity_raw.npy", target_array)
    np.save(reconstruction_dir / "complex_field.npy", field_array)
    np.save(reconstruction_dir / "intensity_raw.npy", intensity_array)
    save_float32_tiff(intensity_array, reconstruction_dir / "intensity_float32.tiff")

    wrapped_phase = np.angle(np.exp(1j * phase_array)).astype(np.float32)
    save_gray_png16(phase_to_uint16(wrapped_phase), hologram_dir / "phase.png")
    save_gray_png16(
        optimization_preview_uint16(target_array, percentile=display_percentile),
        target_dir / "intensity.png",
    )
    save_gray_png16(
        optimization_preview_uint16(intensity_array, percentile=display_percentile),
        reconstruction_dir / "intensity.png",
    )

    fieldnames = ["iteration", "total_loss", "image_loss", "power_loss"]
    with (output / "loss_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in loss_history:
            writer.writerow({name: row[name] for name in fieldnames})

    (output / "config_used.json").write_text(
        json.dumps(dict(config), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / "summary.json").write_text(
        json.dumps(dict(summary), indent=2, ensure_ascii=False), encoding="utf-8"
    )
