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


def test_matrix_from_fourier_plane_to_later_4f_positions():
    import numpy as np
    from src.abcd import four_f_matrix_from_fourier_to_z, propagation_matrix, thin_lens_matrix

    f = 0.05
    I = np.eye(2)
    assert np.allclose(four_f_matrix_from_fourier_to_z(2*f, f), I)
    assert np.allclose(
        four_f_matrix_from_fourier_to_z(3*f, f),
        thin_lens_matrix(f) @ propagation_matrix(f),
    )
    assert np.allclose(
        four_f_matrix_from_fourier_to_z(4*f, f),
        propagation_matrix(f) @ thin_lens_matrix(f) @ propagation_matrix(f),
    )


def test_matrix_between_arbitrary_4f_planes_accounts_for_lenses_crossed():
    from src.abcd import four_f_matrix_between_z

    f = 0.05
    # 75 mm -> 125 mm crosses no lens, so it is just 50 mm free space.
    assert np.allclose(
        four_f_matrix_between_z(0.075, 0.125, f),
        propagation_matrix(0.05),
    )
    # 75 mm -> 175 mm crosses lens 2 at 150 mm.
    assert np.allclose(
        four_f_matrix_between_z(0.075, 0.175, f),
        propagation_matrix(0.025) @ thin_lens_matrix(f) @ propagation_matrix(0.075),
    )
