import torch


def test_circular_aperture_mask_uses_physical_diameter_and_offset():
    from src.optics import circular_aperture_mask

    n = 21
    dx = 1e-3
    mask = circular_aperture_mask(
        n,
        dx_m=dx,
        diameter_m=4e-3,
        center_x_m=3e-3,
        center_y_m=-2e-3,
        device="cpu",
    )
    c = n // 2
    # mask center corresponds to +3 mm in x and -2 mm in y
    assert float(mask[c - 2, c + 3]) == 1.0
    assert float(mask[c - 2, c + 6]) == 0.0
    assert float(mask[c + 4, c + 3]) == 0.0
