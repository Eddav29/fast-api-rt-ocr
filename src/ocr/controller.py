from typing import Annotated

import numpy as np
from fastapi import Depends, Form, Request

from src.engines.base import OcrEngine
from src.ocr.constants import DocumentType
from src.ocr.dependencies import request_id, valid_engine, valid_image
from src.ocr.schemas import OcrResponse


async def extract(
    request: Request,
    document_type: Annotated[DocumentType, Form()],
    image: Annotated[np.ndarray, Depends(valid_image)],
    engine: Annotated[OcrEngine, Depends(valid_engine)],
    req_id: Annotated[str, Depends(request_id)],
) -> OcrResponse:
    return await request.app.state.ocr_service.process(document_type, engine, image, req_id)
