import math
import numpy as np

from src.abcd import propagation_matrix, thin_lens_matrix, four_f_matrix_at_z, sample_positions


def assert_close(a, b, tol=1e-12):
    assert np.allclose(np.asarray(a), np.asarray(b), atol=tol, rtol=0.0)


def test_basic_abcd_elements():
    z = 0.012
    f = 0.050
    assert_close(propagation_matrix(z), [[1.0, z], [0.0, 1.0]])
    assert_close(thin_lens_matrix(f), [[1.0, 0.0], [-1.0 / f, 1.0]])


def test_four_f_key_planes_include_lenses_after_their_positions():
    f = 0.050
    assert_close(four_f_matrix_at_z(0.0, f), np.eye(2))
    assert_close(four_f_matrix_at_z(f, f), [[1.0, f], [-1.0 / f, 0.0]])
    assert_close(four_f_matrix_at_z(2.0 * f, f), [[0.0, f], [-1.0 / f, 0.0]])
    assert_close(four_f_matrix_at_z(3.0 * f, f), [[-1.0, f], [0.0, -1.0]])
    assert_close(four_f_matrix_at_z(4.0 * f, f), [[-1.0, 0.0], [0.0, -1.0]])


def test_21_equal_positions_cover_4f_and_include_key_planes():
    f = 0.050
    z = sample_positions(f, count=21)
    assert len(z) == 21
    dz = np.diff(z)
    assert np.allclose(dz, dz[0])
    assert math.isclose(dz[0], 0.010, abs_tol=1e-15)
    for key in [0.0, f, 2*f, 3*f, 4*f]:
        assert np.any(np.isclose(z, key, atol=1e-15))
