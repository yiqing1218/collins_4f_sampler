"""Render saved quantitative experiments; never rerun or modify optimization."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .paper_optics import METHOD_LABELS


COLORS = {"fresnel_fft": "#0072B2", "asm_exact": "#D55E00", "collins": "#009E73"}


def display_rgb(intensity, scale):
    """Fixed linear intensity scale -> sRGB preview; no image-dependent gain."""
    linear = np.clip(np.asarray(intensity) / scale, 0, 1)
    srgb = np.where(
        linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
    )
    return np.moveaxis(srgb, 0, -1)


def _read_history(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def _save(fig, root, stem, cfg):
    width = float(cfg.get("plot", {}).get("width_mm", 178))
    old = fig.get_size_inches()
    fig.set_size_inches(width / 25.4, old[1] / old[0] * width / 25.4)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            root / f"{stem}.{suffix}",
            dpi=int(cfg.get("plot", {}).get("dpi", 300)),
            facecolor="white",
        )
    plt.close(fig)


def _image(ax, intensity, cfg, *, rgb=False):
    gain = float(cfg["optimization"]["target_gain"])
    half = cfg["n"] * cfg.get("output_pixel_pitch_m", cfg["pixel_pitch_m"]) * 1e3 / 2
    if rgb:
        ax.imshow(display_rgb(intensity, gain), extent=[-half, half, half, -half])
    else:
        ax.imshow(
            intensity, cmap="gray", vmin=0, vmax=gain, extent=[-half, half, half, -half]
        )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#AAAAAA")
        spine.set_linewidth(0.4)


def _figure2(root, cfg, data_kind):
    targets, methods = cfg["figure2"]["targets"], cfg["methods"]
    fig = plt.figure(figsize=(7, 2.1 * len(targets) + 2.5), layout="constrained")
    grid = fig.add_gridspec(
        len(targets) + 1, len(methods), height_ratios=[1] * len(targets) + [1.25]
    )
    for row, _ in enumerate(targets):
        for column, method in enumerate(methods):
            path = root / "figure2" / f"target_{row:02d}" / method
            intensity = np.load(path / "evaluation_intensity.npy")[0, 0]
            history = _read_history(path / "history.csv")
            ax = fig.add_subplot(grid[row, column])
            _image(ax, intensity, cfg)
            if row == 0:
                ax.set_title(METHOD_LABELS[method], fontweight="bold")
            if column == 0:
                ax.set_ylabel(f"Target {row + 1}")
            ax.text(
                0.03,
                0.04,
                f"{history[-1]['psnr_db']:.2f} dB",
                color="white",
                transform=ax.transAxes,
                fontsize=7,
                bbox={
                    "facecolor": "black",
                    "alpha": 0.65,
                    "pad": 1,
                    "edgecolor": "none",
                },
            )
            Image.fromarray(
                np.rint(
                    np.clip(intensity / cfg["optimization"]["target_gain"], 0, 1) * 255
                ).astype("uint8")
            ).save(path / "evaluation_preview.png")
    curve = fig.add_subplot(grid[-1, :])
    for method in methods:
        histories = [
            _read_history(root / "figure2" / f"target_{i:02d}" / method / "history.csv")
            for i in range(len(targets))
        ]
        seconds = np.array([[r["optimization_seconds"] for r in h] for h in histories])
        quality = np.array([[r["psnr_db"] for r in h] for h in histories])
        curve.plot(
            seconds.mean(0)[1:],
            quality.mean(0)[1:],
            "o-",
            ms=3,
            lw=1.2,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
    curve.set(
        xlabel="Measured optimization time (s)", ylabel="PSNR under full ASM (dB)"
    )
    curve.grid(alpha=0.2)
    curve.legend(frameon=False, fontsize=7, ncol=len(methods))
    curve.text(
        0.99,
        0.02,
        f"Mean over {len(targets)} targets; evaluation and I/O excluded",
        transform=curve.transAxes,
        ha="right",
        fontsize=6.5,
    )
    fig.suptitle(
        f"Figure 2: Reconstruction and speed-quality | {data_kind.replace('_', ' ')}",
        fontsize=9,
    )
    _save(fig, root, "figure2", cfg)


def _figure3(root, cfg, data_kind):
    cases = json.loads((root / "figure3/cases.json").read_text(encoding="utf-8"))
    rows, columns = (
        len(cfg["figure3"]["focal_lengths_m"]),
        len(cfg["figure3"]["aberrations"]),
    )
    fig, axes = plt.subplots(
        rows, columns, squeeze=False, figsize=(7, 2.1 * rows), layout="constrained"
    )
    for case in cases:
        ax = axes[case["row"], case["column"]]
        _image(ax, np.load(root / "figure3" / case["path"] / "intensity.npy"), cfg)
        if case["row"] == 0:
            ax.set_title(case["label"], fontweight="bold")
        if case["column"] == 0:
            ax.set_ylabel(
                f"f = {case['focal_length_m'] * 1e3:g} mm\nm = {case['magnification']:.2f}"
            )
        ax.text(
            0.02,
            0.03,
            f"b = {case['virtual_distance_m'] * 1e3:.0f} mm",
            color="white",
            transform=ax.transAxes,
            fontsize=7,
            bbox={"facecolor": "black", "alpha": 0.65, "pad": 1, "edgecolor": "none"},
        )
    fig.suptitle(
        f"Figure 3: Eyepiece and aberrations | same hologram | {data_kind.replace('_', ' ')}",
        fontsize=9,
    )
    pitch = cfg.get("output_pixel_pitch_m", cfg["pixel_pitch_m"])
    fig.supxlabel(
        f"Shared physical FOV = {cfg['n'] * pitch * 1e3:.3f} mm; fixed exposure",
        fontsize=7,
    )
    _save(fig, root, "figure3", cfg)


def _figure4(root, cfg, data_kind):
    methods, distances = cfg["methods"], cfg["figure4"]["depths_m"]
    fig, axes = plt.subplots(
        len(distances),
        len(methods),
        squeeze=False,
        figsize=(7, 2.1 * len(distances)),
        layout="constrained",
    )
    for column, method in enumerate(methods):
        intensity = np.load(root / "figure4" / method / "evaluation_intensity.npy")
        for row, distance in enumerate(distances):
            ax = axes[row, column]
            _image(ax, intensity[row], cfg, rgb=True)
            if row == 0:
                ax.set_title(METHOD_LABELS[method], fontweight="bold")
            if column == 0:
                eye_relief = float(cfg["optics"]["eye_relief_m"])
                ax.set_ylabel(
                    f"b = {distance * 1e3:g} mm\n{1 / (distance + eye_relief):.2f} D at pupil"
                )
            preview = display_rgb(intensity[row], cfg["optimization"]["target_gain"])
            Image.fromarray(np.rint(preview * 255).astype("uint8")).save(
                root / "figure4" / method / f"focus_{row:02d}_preview.png"
            )
    fig.suptitle(
        f"Figure 4: RGBD refocusing | full ASM evaluation | {data_kind.replace('_', ' ')}",
        fontsize=9,
    )
    fig.supxlabel(
        "One RGB phase set per column, shared by every focus row; fixed exposure",
        fontsize=7,
    )
    _save(fig, root, "figure4", cfg)
    rgb = np.load(root / "figure4/input_rgb_linear.npy")
    depth = np.load(root / "figure4/input_depth_m.npy")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
    axes[0].imshow(display_rgb(rgb, 1))
    axes[0].set_title("Input RGB (linear -> sRGB preview)")
    im = axes[1].imshow(depth * 1000, cmap="viridis")
    axes[1].set_title("Registered metric depth")
    fig.colorbar(im, ax=axes[1], label="Virtual distance from eyepiece (mm)")
    for ax in axes:
        ax.axis("off")
    _save(fig, root, "rgbd_input", cfg)


def render_figures(root: str | Path, cfg: dict, figures=(2, 3, 4), *, data_kind=None):
    root = Path(root)
    if data_kind is None:
        data_kind = json.loads((root / "manifest.json").read_text(encoding="utf-8"))[
            "data_kind"
        ]
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    ):
        for figure in figures:
            {2: _figure2, 3: _figure3, 4: _figure4}[figure](root, cfg, data_kind)
