from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image


def amplitude_to_uint16_linear(amplitude: np.ndarray, display_max: float) -> np.ndarray:
    """Linear shared-scale rendering for PNG; never changes the saved raw data."""
    a = np.asarray(amplitude, dtype=np.float32)
    scale = float(display_max)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("display_max must be finite and positive")
    x = np.clip(a / scale, 0.0, 1.0)
    return np.rint(x * 65535.0).astype(np.uint16)


def array_to_uint16_percentile(values: np.ndarray, *, percentile: float = 99.5) -> np.ndarray:
    """Per-image linear exposure for visualization without changing raw data."""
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


def phase_to_uint16(phase: np.ndarray) -> np.ndarray:
    p = np.asarray(phase, dtype=np.float32)
    x = np.mod((p + math.pi) / (2.0 * math.pi), 1.0)
    return np.rint(np.clip(x, 0.0, 1.0) * 65535.0).astype(np.uint16)


def save_gray_png16(array_u16: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array_u16, dtype=np.uint16)).save(path)


def save_float32_tiff(array: np.ndarray, path: Path) -> None:
    """Save quantitative floating-point data without display normalization."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.float32), mode="F").save(path)


def save_overview_uint16(images: Sequence[np.ndarray], labels: Sequence[str], path: Path, columns: int = 7) -> None:
    import matplotlib.pyplot as plt

    rows = int(math.ceil(len(images) / float(columns)))
    fig, axes = plt.subplots(rows, columns, figsize=(2.2 * columns, 2.25 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, img, label in zip(axes.ravel(), images, labels):
        ax.imshow(np.asarray(img, dtype=np.float32) / 65535.0, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(label, fontsize=8)
        ax.axis("off")
    fig.tight_layout(pad=0.35)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
