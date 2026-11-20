import cv2
import numpy as np

from src.ocr.config import OcrConfig
from src.ocr.schemas import Quality


def assess_quality(image_bgr: np.ndarray, config: OcrConfig) -> Quality:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    reasons = []
    if cv2.Laplacian(gray, cv2.CV_64F).var() < config.BLUR_MIN_LAPLACIAN_VAR:
        reasons.append("blur")
    mean = float(gray.mean())
    if mean < config.DARK_MAX_MEAN:
        reasons.append("too_dark")
    elif mean > config.BRIGHT_MIN_MEAN:
        reasons.append("too_bright")
    return Quality(acceptable=not reasons, reasons=reasons)
