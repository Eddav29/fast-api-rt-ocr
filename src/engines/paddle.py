"""Shared Indonesian PP-OCRv6, matching the KTP notebook's recognition model."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from threading import RLock

from .base import EngineInferenceError, EngineLoadError, RawField


class SharedPaddleOCR:
    def __init__(self, cpu_threads: int = 4):
        self.cpu_threads = cpu_threads
        self._pipeline = None
        self._lock = RLock()

    @property
    def is_ready(self) -> bool:
        return self._pipeline is not None

    def load(self) -> None:
        with self._lock:
            if self.is_ready:
                return
            try:
                # Port the standalone CPU/PIR workarounds, before Paddle import.
                for flag in (
                    "FLAGS_use_mkldnn",
                    "FLAGS_enable_mkldnn",
                    "FLAGS_enable_pir_api",
                    "FLAGS_enable_pir_in_executor",
                ):
                    os.environ.setdefault(flag, "0")
                os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
                import cv2
                import numpy as np

                # On Windows, loading Paddle before Torch can bind incompatible
                # shared DLLs and make Torch's shm.dll fail with WinError 127.
                import torch

                torch.set_num_threads(self.cpu_threads)
                import paddle

                try:
                    paddle.set_flags({"FLAGS_use_mkldnn": False, "FLAGS_enable_pir_api": False})
                except (ValueError, RuntimeError):
                    # Some v3 builds do not expose all flags; constructor still
                    # explicitly disables oneDNN below, as in the standalone.
                    pass
                from paddleocr import PaddleOCR

                pipeline = PaddleOCR(
                    lang="id",
                    ocr_version="PP-OCRv6",
                    device="cpu",
                    enable_mkldnn=False,
                    cpu_threads=self.cpu_threads,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False,
                )
                # A blank image can skip recognition entirely. Synthetic text warms
                # both detection and recognition without touching private samples.
                warmup = np.full((96, 480, 3), 255, dtype=np.uint8)
                cv2.putText(
                    warmup,
                    "CONTOH 0123456789",
                    (12, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 0),
                    2,
                )
                self._parse(pipeline.predict(warmup))
                self._pipeline = pipeline
            except Exception:
                raise EngineLoadError(
                    "PaddleOCR CPU initialization failed; check dependencies and model cache"
                ) from None

    @staticmethod
    def _parse(results) -> RawField:
        texts, scores = [], []
        for result in results:
            if isinstance(result, Mapping):
                data = result.get("res", result)
            else:
                data = getattr(result, "json", None)
                if callable(data):
                    data = data()
                if isinstance(data, Mapping):
                    data = data.get("res", data)
                else:
                    data = {
                        "rec_texts": getattr(result, "rec_texts", ()),
                        "rec_scores": getattr(result, "rec_scores", ()),
                    }
            for text, score in zip(
                data.get("rec_texts", ()), data.get("rec_scores", ()), strict=True
            ):
                text, score = str(text).strip(), float(score)
                if text and math.isfinite(score):
                    texts.append(text)
                    scores.append(max(0.0, min(1.0, score)))
        return RawField(" ".join(texts) or None, sum(scores) / len(scores) if scores else 0.0)

    def read(self, image) -> RawField:
        with self._lock:
            if not self.is_ready:
                raise EngineInferenceError("PaddleOCR is not loaded")
            try:
                return self._parse(self._pipeline.predict(image))
            except Exception:
                raise EngineInferenceError("PaddleOCR ROI inference failed") from None

    def close(self) -> None:
        with self._lock:
            self._pipeline = None
