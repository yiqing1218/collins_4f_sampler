"""Fixed-scale intensity PSNR and Gaussian-window SSIM (no peak fitting)."""

import math

import numpy as np


def image_metrics(reconstruction: np.ndarray, target: np.ndarray, *, data_range: float):
    """Arrays are [H,W] or [C,H,W]. SSIM is the mean over channels/valid windows.

    Uses an 11x11 Gaussian (sigma=1.5), population moments, K1=.01, K2=.03.
    Infinite PSNR for identical inputs is intentional; JSON writers encode it
    as null accompanied by an explicit perfect-match flag.
    """
    a, b = (
        np.asarray(reconstruction, dtype=np.float64),
        np.asarray(target, dtype=np.float64),
    )
    if a.shape != b.shape or a.ndim not in (2, 3) or min(a.shape[-2:]) < 11:
        raise ValueError(
            "metrics require matching 2D/channel-first arrays with sides >= 11"
        )
    if (
        not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or not math.isfinite(data_range)
        or data_range <= 0
    ):
        raise ValueError("metrics require finite arrays and a positive data range")
    if a.ndim == 2:
        a, b = a[None], b[None]
    coords = np.arange(11) - 5
    g = np.exp(-(coords**2) / (2 * 1.5**2))
    g = g / g.sum()

    def smooth(x):
        # Separable windows avoid materialising an H*W*11*11 temporary.
        horizontal = np.lib.stride_tricks.sliding_window_view(x, 11, axis=-1)
        horizontal = np.einsum("cijk,k->cij", horizontal, g, optimize=True)
        vertical = np.lib.stride_tricks.sliding_window_view(horizontal, 11, axis=-2)
        return np.einsum("cijk,k->cij", vertical, g, optimize=True)

    ma, mb = smooth(a), smooth(b)
    va, vb = smooth(a * a) - ma * ma, smooth(b * b) - mb * mb
    cov = smooth(a * b) - ma * mb
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    ssim = ((2 * ma * mb + c1) * (2 * cov + c2)) / (
        (ma * ma + mb * mb + c1) * (va + vb + c2)
    )
    mse = float(np.mean((a - b) ** 2))
    return {
        "mse": mse,
        "psnr_db": math.inf if mse == 0 else 10 * math.log10(data_range**2 / mse),
        "ssim": float(ssim.mean()),
    }
