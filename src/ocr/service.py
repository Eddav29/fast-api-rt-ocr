import logging
import time

import numpy as np
from fastapi.concurrency import run_in_threadpool

from src.engines.base import OcrEngine
from src.ocr.config import OcrConfig
from src.ocr.constants import CONTRACT_FIELDS, DocumentType
from src.ocr.limiter import OcrLimiter
from src.ocr.quality import assess_quality
from src.ocr.schemas import FieldValue, OcrResponse
from src.ocr.views import extraction_response

logger = logging.getLogger(__name__)


class OcrService:
    def __init__(self, config: OcrConfig, limiter: OcrLimiter):
        self.config, self.limiter = config, limiter

    async def process(
        self,
        document_type: DocumentType,
        engine: OcrEngine,
        image: np.ndarray,
        request_id: str,
    ) -> OcrResponse:
        started = time.perf_counter()
        quality = await run_in_threadpool(assess_quality, image, self.config)
        if not quality.acceptable:
            return extraction_response(
                "quality_failed",
                document_type,
                request_id,
                quality,
                {},
                [],
                started,
            )

        def extract_and_adapt():
            raw = engine.extract(image)
            logger.info(
                "ocr id=%s doc=%s detected_fields=%s",
                request_id,
                document_type,
                ",".join(sorted(raw)),
            )
            return engine.adapt(raw)

        adapted = await self.limiter.run_exclusive(extract_and_adapt)
        allowed = CONTRACT_FIELDS[document_type]
        fields = {
            key: value
            for key, value in adapted.items()
            if key in allowed and isinstance(value, FieldValue) and value.value
        }
        if document_type == DocumentType.KTP:
            if "nik" in fields:
                fields["nomor_dokumen"] = fields["nik"].model_copy()
            else:
                fields.pop("nomor_dokumen", None)
        missing = [key for key in allowed if key not in fields]
        logger.info("ocr id=%s doc=%s missing=%d", request_id, document_type, len(missing))
        return extraction_response(
            "ok",
            document_type,
            request_id,
            quality,
            fields,
            missing,
            started,
        )
