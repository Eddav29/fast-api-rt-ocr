import cv2
import numpy as np
import pytest

from src.ocr.config import OcrConfig
from src.ocr.quality import assess_quality


def textured(width, height, seed=1):
    rng = np.random.default_rng(seed)
    small = rng.integers(20, 235, (height // 4, width // 4), dtype=np.uint8)
    gray = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def card_like():
    image = np.full((640, 960, 3), 170, dtype=np.uint8)
    cv2.rectangle(image, (90, 130), (870, 510), (235, 235, 235), -1)
    cv2.rectangle(image, (90, 130), (870, 510), (20, 20, 20), 4)
    for text, y in (
        ("NAMA LENGKAP", 205),
        ("TEMPAT TANGGAL LAHIR", 280),
        ("GOLONGAN SIM", 355),
        ("ALAMAT DAN NOMOR", 430),
    ):
        cv2.putText(image, text, (125, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 15, 15), 2)
    return image


@pytest.mark.parametrize("size", [(1000, 666), (4000, 2664)])
def test_blur_decision_does_not_depend_on_resolution(size):
    config = OcrConfig(_env_file=None)
    sharp = textured(*size)
    assert assess_quality(sharp, config).acceptable
    blurred = cv2.GaussianBlur(sharp, (0, 0), 12 * size[0] / 1000)
    assert assess_quality(blurred, config).reasons == ["blur"]


def test_quality_tolerates_moderate_softness_but_rejects_strong_blur():
    config = OcrConfig(_env_file=None)
    image = card_like()
    moderate = cv2.GaussianBlur(image, (0, 0), 1)
    strong = cv2.GaussianBlur(image, (0, 0), 3)

    assert assess_quality(moderate, config).acceptable
    assert "blur" in assess_quality(strong, config).reasons


def test_dark_and_bright_reasons():
    config = OcrConfig(_env_file=None)
    base = textured(1000, 666)
    assert "too_dark" in assess_quality((base * 0.1).astype(np.uint8), config).reasons
    assert (
        "too_bright" in assess_quality((255 - (255 - base) * 0.1).astype(np.uint8), config).reasons
    )
