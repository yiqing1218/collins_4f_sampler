from __future__ import annotations

import torch


def circular_aperture_mask(
    n: int,
    *,
    dx_m: float,
    diameter_m: float,
    center_x_m: float = 0.0,
    center_y_m: float = 0.0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Binary circular aperture sampled on a centered physical grid."""
    n = int(n)
    dx = float(dx_m)
    diameter = float(diameter_m)
    if n <= 0:
        raise ValueError("n must be positive")
    if dx <= 0.0 or diameter <= 0.0:
        raise ValueError("dx_m and diameter_m must be positive")
    coords = (torch.arange(n, device=device, dtype=dtype) - (n // 2)) * dx
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    r2 = (x - float(center_x_m)) ** 2 + (y - float(center_y_m)) ** 2
    return (r2 <= (0.5 * diameter) ** 2).to(dtype)
