"""Two-stage detection followed by OCR of contract field ROIs only."""

import math
from collections.abc import Mapping
from threading import RLock

from src.engines.adapters import label_lookup, normalize_label
from src.engines.base import EngineInferenceError, EngineLoadError, RawField
from src.engines.config import EngineSettings
from src.engines.paddle import SharedPaddleOCR
from src.engines.preprocessing import (
    crop,
    crop_ocr_field,
    is_tiny_ocr_field,
    prepare_adaptive_roi,
    prepare_ktm_roi,
    prepare_sim_card,
    validate_image,
)
from src.ocr.constants import DocumentType


class YoloOcrEngine:
    DOCUMENT = ""

    def __init__(
        self, settings: EngineSettings | None = None, paddle: SharedPaddleOCR | None = None
    ):
        self.settings = settings or EngineSettings()
        self._paddle = paddle or SharedPaddleOCR(self.settings.paddle_cpu_threads)
        self._owns_paddle = paddle is None
        self._detector = None
        self._classes: dict[int, str] = {}
        self._model_names: dict[int, str] = {}
        self._lock = RLock()

    @property
    def document_type(self) -> DocumentType:
        return DocumentType(self.DOCUMENT)

    def is_ready(self) -> bool:
        return self._detector is not None and self._paddle.is_ready

    @property
    def model_names(self) -> dict[int, str]:
        return self._model_names.copy()

    def _map_classes(self, names) -> dict[int, str]:
        if not isinstance(names, (Mapping, list, tuple)) or not names:
            raise EngineLoadError(f"{self.DOCUMENT} checkpoint has no class labels")
        lookup = label_lookup(self.DOCUMENT)
        mapped = {}
        for index, label in names.items() if isinstance(names, Mapping) else enumerate(names):
            name = normalize_label(str(label))
            native = lookup.get(name) or lookup.get(name.removeprefix(self.DOCUMENT.lower() + "_"))
            if native:
                mapped[int(index)] = native
        if not any(not value.startswith("__") for value in mapped.values()):
            raise EngineLoadError(f"{self.DOCUMENT} labels do not match any contract field")
        return mapped

    def load(self) -> None:
        with self._lock:
            if self.is_ready():
                return
            path = getattr(self.settings, f"{self.DOCUMENT.lower()}_weights_path")
            if not path.is_file():
                raise EngineLoadError(f"{self.DOCUMENT} weights missing; check weights path")
            try:
                import numpy as np
                from ultralytics import YOLO

                detector = YOLO(str(path))
                classes = self._map_classes(detector.names)
                self._predict(detector, np.full((640, 640, 3), 255, dtype=np.uint8), 0.2)
                self._paddle.load()
                self._classes = classes
                self._model_names = dict(detector.names)
                self._detector = detector
            except EngineLoadError:
                raise
            except Exception:
                raise EngineLoadError(f"{self.DOCUMENT} initialization or warmup failed") from None

    def _predict(self, detector, image, confidence, classes=None):
        return detector.predict(
            image,
            conf=confidence,
            device=self.settings.yolo_device,
            save=False,
            save_txt=False,
            save_crop=False,
            visualize=False,
            show=False,
            verbose=False,
            iou=0.45,
            imgsz=960 if self.DOCUMENT in {"KTP", "SIM"} else 640,
            classes=classes,
        )

    @staticmethod
    def _boxes(results):
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                index, score = int(box.cls.item()), float(box.conf.item())
                xyxy = tuple(float(value) for value in box.xyxy[0].tolist())
                if math.isfinite(score) and all(math.isfinite(value) for value in xyxy):
                    yield index, score, xyxy

    def _card(self, image):
        card_ids = [index for index, native in self._classes.items() if native == "__card__"]
        selected = image
        if card_ids:
            best_key = -1.0
            predictions = self._predict(
                self._detector, image, self.settings.yolo_card_conf, card_ids
            )
            for index, score, box in self._boxes(predictions):
                if index not in card_ids:
                    continue
                width = box[2] - box[0]
                height = box[3] - box[1]
                if self.DOCUMENT == "SIM":
                    if min(width, height) <= 0:
                        continue
                    aspect_ratio = max(width, height) / min(width, height)
                    if not 1.35 <= aspect_ratio <= 1.9:
                        continue
                key = width * height if self.DOCUMENT == "KTM" else score
                padding = 0.02 if self.DOCUMENT == "KTM" else 0.03
                candidate = crop(image, box, padding, padding)
                if candidate is not None and key > best_key:
                    selected, best_key = candidate, key
        # Standalone pipelines also fall back to input when no card is found.
        # Only detected contract field regions are ever sent to OCR.
        return prepare_sim_card(selected) if self.DOCUMENT == "SIM" else selected

    def extract(self, image) -> dict[str, RawField]:
        with self._lock:
            if not self.is_ready():
                raise EngineInferenceError("Engine is not loaded")
            try:
                card = self._card(validate_image(image))
                ids = [index for index, native in self._classes.items() if native != "__card__"]
                best = {}
                predictions = self._predict(
                    self._detector, card, self.settings.yolo_field_conf, ids
                )
                for index, score, box in self._boxes(predictions):
                    native = self._classes.get(index)
                    if not native or native == "__card__":
                        continue
                    if native not in best or score > best[native][0]:
                        best[native] = (score, box)
                raw = {}
                for field, (_, box) in best.items():
                    roi = (
                        crop(card, box, 0.03, 0.05)
                        if self.DOCUMENT == "KTM"
                        else crop_ocr_field(card, box, self.DOCUMENT, field)
                    )
                    if roi is not None:
                        prepared = (
                            prepare_ktm_roi(roi, field)
                            if self.DOCUMENT == "KTM"
                            else prepare_adaptive_roi(
                                roi, is_tiny=is_tiny_ocr_field(self.DOCUMENT, field)
                            )
                        )
                        raw[field] = self._paddle.read(prepared)
                return raw
            except EngineInferenceError:
                raise
            except Exception:
                raise EngineInferenceError("OCR inference failed") from None

    def close(self) -> None:
        with self._lock:
            self._detector = None
            self._classes.clear()
            self._model_names.clear()
            if self._owns_paddle:
                self._paddle.close()
