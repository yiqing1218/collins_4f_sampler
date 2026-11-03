"""Aligned intensity/depth input and explicitly synthetic, no-input examples."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .input_field import make_test_intensity


@dataclass
class RGBDScene:
    rgb: torch.Tensor  # [3,H,W], linear intensity
    depth_m: torch.Tensor  # [H,W], distance from eyepiece towards virtual side
    synthetic: bool
    source: dict


def grayscale_target(config: dict, n: int) -> torch.Tensor:
    if config.get("image_path"):
        with Image.open(Path(config["image_path"])) as image:
            array = (
                np.asarray(
                    image.convert("L").resize((n, n), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
                / 255
            )
        return torch.from_numpy(array.copy())
    name = config.get("demo", "chart")
    if name == "chart":
        return make_test_intensity(n)
    x = torch.linspace(-1, 1, n)
    y, x = torch.meshgrid(x, x, indexing="ij")
    if name == "rings":
        return (0.1 + 0.9 * (torch.cos(30 * torch.sqrt(x * x + y * y)) > 0).float()) * (
            x * x + y * y < 0.8
        )
    if name == "bars":
        return ((torch.sin(30 * x) > 0) & (abs(y) < 0.7) & (abs(x) < 0.8)).float()
    raise ValueError("unknown demonstration target")


def load_rgbd_scene(config: dict, *, n: int) -> RGBDScene:
    rgb_path, depth_path = config.get("rgb_path"), config.get("depth_path")
    if bool(rgb_path) != bool(depth_path):
        raise ValueError("RGBD requires both rgb_path and depth_path")
    if not rgb_path:
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing="ij"
        )
        left = (x + 0.55) ** 2 + (y + 0.05) ** 2 < 0.22**2
        middle = (abs(x) < 0.2) & (abs(y - 0.1) < 0.32)
        right = (x - 0.55) ** 2 + (y + 0.1) ** 2 < 0.22**2
        rgb = torch.stack(
            [
                left.float() + middle * 0.1,
                middle.float() + right * 0.1,
                right.float() + left * 0.1,
            ]
        )
        depth = torch.where(x < -0.3, 0.12, torch.where(x > 0.3, 0.3, 0.2))
        return RGBDScene(
            rgb, depth, True, {"kind": "synthetic_rgbd", "depth_units": "m"}
        )
    with Image.open(Path(rgb_path)) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    depth = np.asarray(np.load(Path(depth_path), allow_pickle=False), dtype=np.float32)
    if depth.shape != rgb.shape[:2]:
        raise ValueError("RGB and depth must have matching, registered dimensions")
    scale = float(config.get("depth_scale_to_m", 1))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("depth scale must be finite and positive")
    depth = depth * scale
    if not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError("depth must contain finite positive metric distances")
    rgb_tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
    color_space = config.get("color_space", "srgb")
    if color_space == "srgb":
        rgb_tensor = torch.where(
            rgb_tensor <= 0.04045,
            rgb_tensor / 12.92,
            ((rgb_tensor + 0.055) / 1.055) ** 2.4,
        )
    elif color_space != "linear":
        raise ValueError("color_space must be srgb or linear")
    # Resize the registered pair together; depth labels are not interpolated.
    rgb_tensor = torch.nn.functional.interpolate(
        rgb_tensor[None], (n, n), mode="bilinear", align_corners=False
    )[0]
    depth_tensor = torch.nn.functional.interpolate(
        torch.from_numpy(depth.copy())[None, None], (n, n), mode="nearest"
    )[0, 0]
    return RGBDScene(
        rgb_tensor,
        depth_tensor,
        False,
        {
            "rgb_path": str(rgb_path),
            "depth_path": str(depth_path),
            "depth_scale_to_m": scale,
            "color_space": color_space,
        },
    )


def depth_layers(rgb: torch.Tensor, depth_m: torch.Tensor, distances_m: list[float]):
    """Hard nearest-distance layers [depth,color,H,W] with no dropped samples."""
    distances = torch.tensor(distances_m, dtype=depth_m.dtype, device=depth_m.device)
    if (
        distances.ndim != 1
        or distances.numel() == 0
        or not torch.isfinite(distances).all()
        or (distances <= 0).any()
        or torch.unique(distances).numel() != distances.numel()
    ):
        raise ValueError(
            "depth layer distances must be distinct finite positive values"
        )
    if rgb.ndim != 3 or rgb.shape[0] != 3 or rgb.shape[1:] != depth_m.shape:
        raise ValueError("RGB/depth dimensions must match")
    if not torch.isfinite(rgb).all() or (rgb < 0).any():
        raise ValueError("RGB intensity must be finite and nonnegative")
    if not torch.isfinite(depth_m).all() or (depth_m <= 0).any():
        raise ValueError("depth must be finite and positive")
    assignment = torch.argmin(abs(depth_m[None] - distances[:, None, None]), dim=0)
    masks = torch.stack([assignment == i for i in range(len(distances))])
    return rgb[None] * masks[:, None], masks
