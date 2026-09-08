from __future__ import annotations

import numpy as np


def propagation_matrix(z_m: float) -> np.ndarray:
    z = float(z_m)
    return np.array([[1.0, z], [0.0, 1.0]], dtype=np.float64)


def thin_lens_matrix(f_m: float) -> np.ndarray:
    f = float(f_m)
    if f == 0.0:
        raise ValueError("focal length must be nonzero")
    return np.array([[1.0, 0.0], [-1.0 / f, 1.0]], dtype=np.float64)


def four_f_matrix_at_z(z_m: float, f_m: float, tol: float = 1e-12) -> np.ndarray:
    """ABCD matrix from the 4F input plane (z=0) to z.

    Layout:
        input z=0
        lens 1 z=f
        Fourier plane z=2f
        lens 2 z=3f
        image plane z=4f

    At z=f and z=3f the returned state is *immediately after* the lens.
    """
    z = float(z_m)
    f = float(f_m)
    if f <= 0.0:
        raise ValueError("focal length must be positive")
    if z < -tol or z > 4.0 * f + tol:
        raise ValueError("z must lie inside [0, 4f]")
    z = min(max(z, 0.0), 4.0 * f)

    P = propagation_matrix
    L = thin_lens_matrix(f)

    if z < f - tol:
        return P(z)
    if z < 3.0 * f - tol:
        return P(z - f) @ L @ P(f)
    return P(z - 3.0 * f) @ L @ P(2.0 * f) @ L @ P(f)


def sample_positions(f_m: float, count: int = 21) -> np.ndarray:
    if int(count) < 2:
        raise ValueError("count must be >= 2")
    return np.linspace(0.0, 4.0 * float(f_m), int(count), dtype=np.float64)


def four_f_matrix_from_fourier_to_z(z_m: float, f_m: float, tol: float = 1e-12) -> np.ndarray:
    """ABCD matrix from the Fourier plane (z=2f) to a later 4F position.

    The supported interval is 2f <= z <= 4f. At z=3f the returned state is
    immediately after lens 2, matching :func:`four_f_matrix_at_z`.
    """
    z = float(z_m)
    f = float(f_m)
    if f <= 0.0:
        raise ValueError("focal length must be positive")
    if z < 2.0 * f - tol or z > 4.0 * f + tol:
        raise ValueError("z must lie inside [2f, 4f]")
    z = min(max(z, 2.0 * f), 4.0 * f)

    P = propagation_matrix
    L = thin_lens_matrix(f)
    if z < 3.0 * f - tol:
        return P(z - 2.0 * f)
    return P(z - 3.0 * f) @ L @ P(f)


def four_f_matrix_between_z(start_z_m: float, end_z_m: float, f_m: float) -> np.ndarray:
    """Return the forward 4F ABCD matrix between two axial planes.

    Both planes follow :func:`four_f_matrix_at_z`'s convention: when a plane
    coincides with a thin lens, it is immediately *after* that lens.  This
    makes an aperture at a lens plane unambiguous: the lens acts first and the
    aperture acts on the resulting field.
    """
    start = float(start_z_m)
    end = float(end_z_m)
    if end < start:
        raise ValueError("end_z_m must be greater than or equal to start_z_m")
    m_start = four_f_matrix_at_z(start, f_m)
    m_end = four_f_matrix_at_z(end, f_m)
    return m_end @ np.linalg.inv(m_start)
