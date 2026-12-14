import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.engines.base import EngineInferenceError, EngineLoadError, RawField
from src.engines.config import EngineSettings
from src.engines.paddle import SharedPaddleOCR
from src.engines.registry import EngineRegistry


@pytest.fixture(autouse=True)
def stub_torch(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=calls.append))
    return calls


def test_shared_recognition_only_ppocrv6_initializes_and_warms_up_once(monkeypatch, stub_torch):
    instances = []

    class Recognizer:
        def __init__(self, **kwargs):
            self.options, self.calls = kwargs, 0
            instances.append(self)

        def predict(self, image):
            self.calls += 1
            assert isinstance(image, np.ndarray)
            assert image.min() == 0  # Synthetic text, never a private sample.
            yield {"rec_text": "CONTOH", "rec_score": 0.9}

    monkeypatch.setitem(sys.modules, "paddle", SimpleNamespace(set_flags=lambda flags: None))
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(TextRecognition=Recognizer))
    reader = SharedPaddleOCR(2)
    reader.load()
    reader.load()
    assert len(instances) == 1
    assert instances[0].options["model_name"] == "PP-OCRv6_medium_rec"
    assert instances[0].options["device"] == "cpu"
    assert instances[0].options["enable_mkldnn"] is False
    assert instances[0].calls == 1
    assert stub_torch == [2]
    reader.close()
    assert not reader.is_ready


def test_recognizer_model_can_be_selected_without_changing_default(monkeypatch, stub_torch):
    instances = []

    class Recognizer:
        def __init__(self, **kwargs):
            instances.append(kwargs)

        def predict(self, image):
            yield {"rec_text": "CONTOH", "rec_score": 0.9}

    monkeypatch.setitem(sys.modules, "paddle", SimpleNamespace(set_flags=lambda flags: None))
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(TextRecognition=Recognizer))
    monkeypatch.setenv("PADDLE_REC_MODEL", "PP-OCRv5_mobile_rec")

    reader = SharedPaddleOCR(2)
    reader.load()

    assert instances[0]["model_name"] == "PP-OCRv5_mobile_rec"
    reader.close()


def test_all_document_engines_share_one_reader():
    registry = EngineRegistry(EngineSettings(_env_file=None))
    assert all(engine._paddle is registry._paddle for engine in registry._engines.values())


def test_parser_handles_results_and_invalid_scores():
    result = SharedPaddleOCR._parse(
        [
            {"rec_text": "CONTOH", "rec_score": 0.8},
            {"res": {"rec_text": "UJIAN", "rec_score": 1.2}},
            {"rec_text": "", "rec_score": 0.5},
            {"rec_text": "NAN", "rec_score": float("nan")},
            {"rec_text": "TANPA SKOR"},
        ]
    )
    assert result == RawField("CONTOH UJIAN", 0.9)
    assert SharedPaddleOCR._parse([]) == RawField(None, 0.0)


def test_startup_failure_is_sanitized(monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("SECRET-SYNTHETIC-EXCEPTION")

    monkeypatch.setitem(sys.modules, "paddle", SimpleNamespace(set_flags=lambda flags: None))
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(TextRecognition=fail))
    reader = SharedPaddleOCR()
    with pytest.raises(EngineLoadError) as error:
        reader.load()
    assert "SECRET" not in str(error.value)
    assert not reader.is_ready
    with pytest.raises(EngineInferenceError):
        reader.read(np.zeros((10, 10, 3), dtype=np.uint8))


def test_missing_yolo_weights_fail_before_paddle_download(tmp_path, monkeypatch):
    registry = EngineRegistry(
        EngineSettings(_env_file=None, ktp_weights_path=tmp_path / "absent.pt")
    )

    def forbidden_load():
        raise AssertionError("Paddle must not download before checking local weights")

    monkeypatch.setattr(registry._paddle, "load", forbidden_load)
    with pytest.raises(EngineLoadError, match="KTP weights missing"):
        registry.load_all()
