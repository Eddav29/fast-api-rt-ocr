"""Application-owned registry: construct after worker creation, load in lifespan."""

from __future__ import annotations

from threading import RLock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.ocr.constants import DocumentType

from .base import EngineLoadError, OcrEngine
from .config import EngineSettings
from .ktm.pipeline import KTMEngine
from .ktp.pipeline import KTPEngine
from .paddle import SharedPaddleOCR
from .sim.pipeline import SIMEngine


class EngineRegistry:
    def __init__(self, settings: EngineSettings | None = None):
        self.settings = settings if settings is not None else EngineSettings.from_env()
        self._lock = RLock()
        self._paddle = SharedPaddleOCR(self.settings.paddle_cpu_threads)
        self._engines = {
            "KTP": KTPEngine(self.settings, self._paddle),
            "SIM": SIMEngine(self.settings, self._paddle),
            "KTM": KTMEngine(self.settings, self._paddle),
        }

    def load_all(self) -> None:
        """Idempotent, fail-fast startup; discard partial state on failure."""
        with self._lock:
            try:
                for document in self._engines:
                    path = getattr(self.settings, f"{document.lower()}_weights_path")
                    if not path.is_file():
                        raise EngineLoadError(f"{document} weights missing; check weights path")
                self._paddle.load()
                for engine in self._engines.values():
                    engine.load()
            except Exception:
                self.close()
                raise

    def get_engine(self, document_type: DocumentType | str) -> OcrEngine:
        """Accept DocumentType or a case-insensitive KTP/SIM/KTM string.

        Does not trigger loading; extract() fails safely until load_all().
        """
        key = str(getattr(document_type, "value", document_type)).upper()
        try:
            return self._engines[key]
        except KeyError:
            raise ValueError("Unsupported document type; expected KTP, SIM or KTM") from None

    def status(self) -> dict[str, bool]:
        with self._lock:
            return {key: engine.is_ready() for key, engine in self._engines.items()}

    def close(self) -> None:
        """Idempotent release of references; does not shut down global runtimes."""
        with self._lock:
            for engine in self._engines.values():
                engine.close()
            self._paddle.close()
