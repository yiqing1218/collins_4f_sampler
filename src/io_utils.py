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


def save_physical_amplitude_overview(
    amplitude_paths: Sequence[Path],
    widths_mm: Sequence[float],
    labels: Sequence[str],
    display_max: float,
    path: Path,
    columns: int = 7,
) -> None:
    """Overview with every subplot using the same millimetre x/y axis range."""
    import matplotlib.pyplot as plt

    max_width = float(max(widths_mm))
    half = 0.5 * max_width
    rows = int(math.ceil(len(amplitude_paths) / float(columns)))
    fig, axes = plt.subplots(rows, columns, figsize=(2.35 * columns, 2.45 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        ax.axis("off")
    for ax, amp_path, width, label in zip(axes.ravel(), amplitude_paths, widths_mm, labels):
        a = np.load(amp_path)
        hw = 0.5 * float(width)
        ax.imshow(a, cmap="gray", origin="lower", extent=(-hw, hw, -hw, hw), vmin=0.0, vmax=float(display_max))
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_title(f"{label}\nFOV={width:.3f} mm", fontsize=7)
        ax.axis("off")
    fig.tight_layout(pad=0.35)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def save_physical_intensity_overview(
    intensity_paths: Sequence[Path],
    widths_mm: Sequence[float],
    labels: Sequence[str],
    display_max_w_per_m2: float,
    path: Path,
    columns: int = 7,
) -> None:
    """Render every plane on one physical millimetre scale using W/m^2 data."""
    import matplotlib.pyplot as plt

    max_width = float(max(widths_mm))
    half = 0.5 * max_width
    rows = int(math.ceil(len(intensity_paths) / float(columns)))
    fig, axes = plt.subplots(rows, columns, figsize=(2.35 * columns, 2.45 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        ax.axis("off")
    for ax, intensity_path, width, label in zip(axes.ravel(), intensity_paths, widths_mm, labels):
        intensity = np.load(intensity_path)
        hw = 0.5 * float(width)
        ax.imshow(
            intensity, cmap="gray", origin="lower", extent=(-hw, hw, -hw, hw),
            vmin=0.0, vmax=float(display_max_w_per_m2),
        )
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_title(f"{label}\nFOV={width:.3f} mm", fontsize=7)
        ax.axis("off")
    fig.tight_layout(pad=0.35)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
