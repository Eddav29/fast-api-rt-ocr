"""JSON views: presentation only, with no model inference or HTTP orchestration."""

import time
from typing import Literal

from src.ocr.constants import DocumentType
from src.ocr.schemas import FieldValue, OcrResponse, Quality


def extraction_response(
    status: Literal["ok", "quality_failed"],
    document_type: DocumentType,
    request_id: str,
    quality: Quality,
    fields: dict[str, FieldValue],
    missing_fields: list[str],
    started: float,
) -> OcrResponse:
    return OcrResponse(
        status=status,
        document_type=document_type,
        request_id=request_id,
        quality=quality,
        fields=fields,
        missing_fields=missing_fields,
        processing_ms=max(0, int((time.perf_counter() - started) * 1000)),
    )
