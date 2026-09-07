import math
import torch

from src.collins import (
    collins_natural_grid,
    centered_fft2_physical,
    natural_output_pitch,
    parity_transform,
)


def _complex_random(n, seed=7):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    re = torch.randn((n, n), generator=g)
    im = torch.randn((n, n), generator=g)
    return torch.complex(re, im)


def test_natural_output_pitch_matches_fft_collins_sampling():
    n = 1000
    wavelength = 532e-9
    f = 50e-3
    dx_in = 2e-6
    dx_out = natural_output_pitch(n, dx_in, wavelength, f)
    assert math.isclose(dx_out, 13.3e-6, rel_tol=1e-12, abs_tol=0.0)


def test_collins_fourier_plane_matches_centered_fft_on_natural_grid():
    n = 24
    wavelength = 532e-9
    f = 50e-3
    dx_in = 3.1e-6
    u = _complex_random(n)
    dx_out = natural_output_pitch(n, dx_in, wavelength, f)

    out, meta = collins_natural_grid(
        u,
        wavelength=wavelength,
        dx_in=dx_in,
        A=0.0,
        B=f,
        C=-1.0 / f,
        D=0.0,
    )
    ref = centered_fft2_physical(u, dx=dx_in) / (1j * wavelength * f)
    rel = torch.linalg.vector_norm(out - ref) / torch.linalg.vector_norm(ref)
    assert float(rel) < 3e-5
    assert math.isclose(meta["dx_out_m"], dx_out, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(meta["field_width_m"], n * dx_out, rel_tol=0.0, abs_tol=1e-15)


def test_parity_transform_is_discrete_coordinate_inversion():
    n = 8
    u = torch.arange(n*n, dtype=torch.float32).reshape(n, n).to(torch.complex64)
    v = parity_transform(u)
    for iy in range(n):
        for ix in range(n):
            assert v[iy, ix] == u[(-iy) % n, (-ix) % n]


def test_scaled_collins_matches_direct_fixed_grid_for_arbitrary_output_pitch():
    from src.collins import collins_fixed_grid, collins_scaled_grid

    n = 12
    wavelength = 532e-9
    dx_in = 4.0e-6
    dx_out = 7.5e-6
    z = 0.037
    u = _complex_random(n, seed=31)
    ref, _ = collins_fixed_grid(
        u,
        wavelength=wavelength,
        dx_in=dx_in,
        dx_out=dx_out,
        A=1.0,
        B=z,
        C=0.0,
        D=1.0,
    )
    got, meta = collins_scaled_grid(
        u,
        wavelength=wavelength,
        dx_in=dx_in,
        dx_out=dx_out,
        A=1.0,
        B=z,
        C=0.0,
        D=1.0,
    )
    rel = torch.linalg.vector_norm(got - ref) / torch.linalg.vector_norm(ref)
    assert float(rel) < 2e-5
    assert math.isclose(meta["dx_out_m"], dx_out, rel_tol=0.0, abs_tol=1e-15)


def test_scaled_collins_supports_negative_free_space_propagation():
    from src.collins import collins_fixed_grid, collins_scaled_grid

    n = 10
    wavelength = 532e-9
    dx_in = 5.0e-6
    dx_out = 8.0e-6
    z = -0.025
    u = _complex_random(n, seed=47)
    ref, _ = collins_fixed_grid(
        u,
        wavelength=wavelength,
        dx_in=dx_in,
        dx_out=dx_out,
        A=1.0,
        B=z,
        C=0.0,
        D=1.0,
    )
    got, _ = collins_scaled_grid(
        u,
        wavelength=wavelength,
        dx_in=dx_in,
        dx_out=dx_out,
        A=1.0,
        B=z,
        C=0.0,
        D=1.0,
    )
    rel = torch.linalg.vector_norm(got - ref) / torch.linalg.vector_norm(ref)
    assert float(rel) < 2e-5
