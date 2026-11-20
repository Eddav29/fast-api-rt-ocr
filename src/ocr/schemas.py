from typing import Literal

from pydantic import Field

from src.models import CustomModel
from src.ocr.constants import DocumentType, ErrorCode


class FieldValue(CustomModel):
    value: str | None
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)


class Quality(CustomModel):
    acceptable: bool
    reasons: list[Literal["blur", "too_dark", "too_bright"]] = Field(default_factory=list)


class OcrResponse(CustomModel):
    status: Literal["ok", "quality_failed"]
    request_id: str
    document_type: DocumentType
    quality: Quality
    fields: dict[str, FieldValue]
    missing_fields: list[str]
    processing_ms: int = Field(ge=0)


class ErrorResponse(CustomModel):
    status: Literal["error"] = "error"
    code: ErrorCode
    message: str
