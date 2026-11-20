import numpy as np

from src.engines.preprocessing import crop_ocr_field, is_tiny_ocr_field


def test_numeric_field_crops_keep_more_edge_context():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    box = (30, 40, 70, 50)

    numeric = crop_ocr_field(image, box, "KTP", "nik")
    ordinary = crop_ocr_field(image, box, "KTP", "alamat")

    assert numeric.shape[0] > ordinary.shape[0]
    assert numeric.shape[1] > ordinary.shape[1]


def test_small_numeric_regions_use_tiny_roi_preprocessing():
    assert is_tiny_ocr_field("KTP", "nik")
    assert is_tiny_ocr_field("KTP", "rt_rw")
    assert is_tiny_ocr_field("SIM", "golongan_darah,jenis_kelamin")
    assert not is_tiny_ocr_field("SIM", "alamat")
