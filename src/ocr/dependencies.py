from io import BytesIO
from typing import Annotated

import cv2
import numpy as np
from fastapi import File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError

from src.engines.base import OcrEngine
from src.ocr.config import OcrConfig
from src.ocr.constants import DocumentType
from src.ocr.exceptions import FileTooLarge, InvalidRequest, ServiceBusy, UnsupportedMedia


def decode_image(raw: bytes, config: OcrConfig) -> np.ndarray:
    try:
        with Image.open(BytesIO(raw)) as header:
            width, height = header.size
            if width * height > config.MAX_IMAGE_PIXELS:
                raise InvalidRequest("Resolusi gambar terlalu besar.")
            if (
                max(width, height) < config.MIN_LONG_SIDE
                or min(width, height) < config.MIN_SHORT_SIDE
            ):
                raise InvalidRequest("Dimensi gambar terlalu kecil.")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    except Image.DecompressionBombError:
        raise InvalidRequest("Resolusi gambar terlalu besar.") from None
    except (UnidentifiedImageError, OSError, ValueError, cv2.error):
        raise UnsupportedMedia() from None
    if image is None:
        raise UnsupportedMedia()
    return image


async def valid_image(
    request: Request,
    file: Annotated[UploadFile, File()],
    document_type: Annotated[DocumentType, Form()],
) -> np.ndarray:
    config = request.app.state.ocr_config
    raw = await file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(raw) > config.MAX_UPLOAD_BYTES:
        raise FileTooLarge()
    return await run_in_threadpool(decode_image, raw, config)


async def valid_engine(
    request: Request,
    document_type: Annotated[DocumentType, Form()],
) -> OcrEngine:
    engine = request.app.state.engines.get_engine(document_type)
    if not engine.is_ready():
        raise ServiceBusy(request.app.state.ocr_config.BUSY_RETRY_AFTER_S)
    return engine


async def request_id(request: Request) -> str:
    return request.state.request_id
