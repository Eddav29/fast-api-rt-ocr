"""In-memory ports of the standalone KTM CLAHE and SIM adaptive pipelines.

Input/output images are uint8 BGR. No file I/O, visualization or debug images.
"""

from __future__ import annotations

import math


def validate_image(image):
    import cv2
    import numpy as np

    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Expected a non-empty numpy image")
    if image.ndim not in (2, 3) or min(image.shape[:2]) < 2:
        raise ValueError("Expected image dimensions H x W or H x W x channels")
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise ValueError("Expected grayscale, BGR or BGRA image")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2 or image.shape[2] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(image)


def crop(image, xyxy, pad_x=0.0, pad_y=0.0, pixels=0):
    """Clip padded boxes; reject degenerate or non-finite detector output."""
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        return None
    h, w = image.shape[:2]
    dx, dy = (x2 - x1) * pad_x + pixels, (y2 - y1) * pad_y + pixels
    left, top = max(0, math.floor(x1 - dx)), max(0, math.floor(y1 - dy))
    right, bottom = min(w, math.ceil(x2 + dx)), min(h, math.ceil(y2 + dy))
    if right - left < 2 or bottom - top < 2:
        return None
    return image[top:bottom, left:right].copy()


def crop_ocr_field(image, xyxy, document, field):
    padding = {
        ("KTP", "nik"): (0.08, 0.12),
        ("KTP", "rt_rw"): (0.10, 0.18),
        ("SIM", "no_sim"): (0.08, 0.12),
        ("SIM", "golongan_darah,jenis_kelamin"): (0.08, 0.15),
    }.get((document, field))
    if padding:
        return crop(image, xyxy, pad_x=padding[0], pad_y=padding[1], pixels=3)
    return crop(image, xyxy, pixels=3)


def is_tiny_ocr_field(document, field):
    return (document, field) in {
        ("KTP", "nik"),
        ("KTP", "rt_rw"),
        ("SIM", "no_sim"),
        ("SIM", "golongan_darah,jenis_kelamin"),
    }


def _clahe(image, clip, grid):
    import cv2

    light, a, b = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
    light = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid).apply(light)
    return cv2.cvtColor(cv2.merge([light, a, b]), cv2.COLOR_LAB2BGR)


def prepare_ktm_roi(image, field):
    import cv2

    h, w = image.shape[:2]
    target = 64 if field in {"nim", "masa_berlaku"} else 56
    if h < target:
        image = cv2.resize(
            image, (max(16, round(w * target / h)), target), interpolation=cv2.INTER_CUBIC
        )
    enhanced = _clahe(image, 3.0 if field in {"nim", "jurusan", "nama"} else 2.2, (4, 4))
    return cv2.copyMakeBorder(enhanced, 14, 14, 20, 20, cv2.BORDER_REPLICATE)


def prepare_sim_card(image):
    import cv2
    import numpy as np

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    roi = gray[int(h * 0.15) : int(h * 0.85), int(w * 0.25) : int(w * 0.95)]
    angles = []
    if min(roi.shape) >= 2:
        lines = cv2.HoughLinesP(
            cv2.Canny(roi, 50, 150, apertureSize=3),
            1,
            np.pi / 180,
            threshold=60,
            minLineLength=max(40, int(roi.shape[1] * 0.25)),
            maxLineGap=10,
        )
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if x1 != x2:
                    angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
                    if abs(angle) <= 10:
                        angles.append(angle)
    angle = float(np.median(angles)) if angles else 0.0
    if abs(angle) >= 0.4:
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        image = cv2.warpAffine(
            image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
    return cv2.resize(image, (1536, 904), interpolation=cv2.INTER_CUBIC)


def prepare_adaptive_roi(image, *, is_tiny=False):
    """SIM default adaptive_ocr_enhanced; also a conservative KTP ROI path."""
    import cv2

    h, w = image.shape[:2]
    target = 84 if is_tiny else 64
    upscaled = h < target
    if upscaled:
        image = cv2.resize(
            image, (max(1, round(w * target / h)), target), interpolation=cv2.INTER_CUBIC
        )
    light = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    enhanced = cv2.bilateralFilter(image, 5, 35, 35)
    if float(light.mean()) < 95 or float(light.mean()) > 210 or float(light.std()) < 38:
        enhanced = _clahe(enhanced, 2.0, (8, 8))
    if upscaled or variance < 120:
        blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.2)
        enhanced = cv2.addWeighted(enhanced, 1.65, blurred, -0.65, 0)
    pad = 28 if is_tiny else 16
    return cv2.copyMakeBorder(
        enhanced, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
