import numpy as np


def test_percentile_display_mapping_avoids_whole_frame_saturation():
    from src.io_utils import array_to_uint16_percentile

    values = np.array([[0.0, 1.0], [2.0, 1_000.0]], dtype=np.float32)
    image = array_to_uint16_percentile(values, percentile=75.0)

    assert image.dtype == np.uint16
    assert image[0, 0] == 0
    assert image[1, 1] == 65535
    assert 0 < image[0, 1] < image[1, 1]
    assert 0 < image[1, 0] < image[1, 1]
