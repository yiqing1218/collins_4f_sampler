from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def make_test_intensity(n: int) -> torch.Tensor:
    """Deterministic grayscale resolution/test-chart-like intensity image."""
    n = int(n)
    if n < 32:
        raise ValueError("n must be >= 32")
    img = Image.new("L", (n, n), 14)
    d = ImageDraw.Draw(img)

    # Large asymmetric geometry makes image inversion immediately visible.
    m = max(2, n // 40)
    d.rectangle([m, m, n - m - 1, n - m - 1], outline=95, width=max(1, n // 180))
    d.ellipse([int(.08*n), int(.10*n), int(.38*n), int(.40*n)], outline=230, width=max(2, n // 90))
    d.rectangle([int(.58*n), int(.10*n), int(.91*n), int(.34*n)], fill=155, outline=245, width=max(1, n // 120))
    d.polygon([(int(.12*n), int(.78*n)), (int(.34*n), int(.50*n)), (int(.45*n), int(.82*n))], fill=205)

    # Low/high spatial-frequency bars.
    y0, y1 = int(.52*n), int(.68*n)
    for k, period in enumerate([40, 24, 14, 8, 5, 3]):
        x0 = int((0.50 + 0.075*k) * n)
        x1 = min(n - 1, int((0.56 + 0.075*k) * n))
        p = max(2, int(period * n / 1000))
        for x in range(x0, x1, p):
            d.rectangle([x, y0, min(x + p//2, x1), y1], fill=225)

    # Crosshair and off-axis point markers.
    cx, cy = n // 2, n // 2
    w = max(1, n // 250)
    d.line([(cx, int(.40*n)), (cx, int(.60*n))], fill=120, width=w)
    d.line([(int(.40*n), cy), (int(.60*n), cy)], fill=120, width=w)
    r = max(2, n // 100)
    for px, py, val in [(0.75, .80, 255), (.84, .74, 190), (.90, .88, 130)]:
        x, y = int(px*n), int(py*n)
        d.ellipse([x-r, y-r, x+r, y+r], fill=val)

    # Text is useful visually; default font keeps the project self-contained.
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(12, n // 18))
    except Exception:
        font = ImageFont.load_default()
    d.text((int(.06*n), int(.43*n)), "4F", fill=255, font=font)
    d.text((int(.56*n), int(.38*n)), "COLLINS", fill=235, font=font)

    a = np.asarray(img, dtype=np.float32) / 255.0
    # Soft pedestal prevents zero-amplitude pixels from making phase meaningless.
    a = 0.03 + 0.97 * a
    return torch.from_numpy(a)


def make_initial_field(n: int, seed: int | None = None, device: str | torch.device = "cpu"):
    """Create the deterministic input field with a plane (zero) phase.

    ``seed`` is accepted for backward compatibility but intentionally ignored.
    The configured test image is interpreted as *intensity*, so the field
    amplitude is its square root.
    """
    intensity = make_test_intensity(n).to(device=device, dtype=torch.float32)
    phase = torch.zeros((n, n), dtype=torch.float32, device=device)
    amplitude = torch.sqrt(intensity)
    field = amplitude.to(torch.complex64)
    return intensity, phase, field
