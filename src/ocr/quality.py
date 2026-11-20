import cv2
import numpy as np

from src.ocr.config import OcrConfig
from src.ocr.schemas import Quality

# Laplacian variance depends on pixel count: the same sharp photo scores far lower
# at 16 MP than at 1 MP. Measure at a fixed size so one threshold fits any camera.
QUALITY_LONG_SIDE = 1000


def assess_quality(image_bgr: np.ndarray, config: OcrConfig) -> Quality:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    height, width = gray.shape
    scale = QUALITY_LONG_SIDE / max(height, width)
    if scale != 1:
        gray = cv2.resize(
            gray,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
    reasons = []
    if cv2.Laplacian(gray, cv2.CV_64F).var() < config.BLUR_MIN_LAPLACIAN_VAR:
        reasons.append("blur")
    if mean < config.DARK_MAX_MEAN:
        reasons.append("too_dark")
    elif mean > config.BRIGHT_MIN_MEAN:
        reasons.append("too_bright")
    return Quality(acceptable=not reasons, reasons=reasons)
