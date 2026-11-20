"""Dependency-light engine contract; importing this module never imports ML."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, NamedTuple, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np

    from src.ocr.constants import DocumentType
    from src.ocr.schemas import FieldValue


class RawField(NamedTuple):
    value: str | None
    confidence: float


class EngineLoadError(RuntimeError):
    """Safe startup error; never includes backend exception text or OCR data."""


class EngineInferenceError(RuntimeError):
    """Safe inference error; never includes backend exception text or OCR data."""


@runtime_checkable
class OcrEngine(Protocol):
    @property
    def document_type(self) -> DocumentType: ...

    def load(self) -> None: ...

    def is_ready(self) -> bool: ...

    def extract(self, image: np.ndarray) -> dict[str, RawField]: ...

    def adapt(self, raw: Mapping[str, RawField]) -> dict[str, FieldValue]: ...
