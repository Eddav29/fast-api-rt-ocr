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


def test_shared_indonesian_v6_initializes_and_warms_up_once(monkeypatch, stub_torch):
    instances = []

    class Pipeline:
        def __init__(self, **kwargs):
            self.options, self.calls = kwargs, 0
            instances.append(self)

        def predict(self, image):
            self.calls += 1
            assert isinstance(image, np.ndarray)
            assert image.min() == 0  # Synthetic text, not a blank no-recognition warmup.
            yield {"rec_texts": ["CONTOH"], "rec_scores": [0.9]}

    monkeypatch.setitem(sys.modules, "paddle", SimpleNamespace(set_flags=lambda flags: None))
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=Pipeline))
    reader = SharedPaddleOCR(2)
    reader.load()
    reader.load()
    assert len(instances) == 1
    assert instances[0].options["lang"] == "id"
    assert instances[0].options["ocr_version"] == "PP-OCRv6"
    assert instances[0].options["device"] == "cpu"
    assert instances[0].calls == 1
    assert stub_torch == [2]
    reader.close()
    assert not reader.is_ready


def test_all_document_engines_share_one_reader():
    registry = EngineRegistry(EngineSettings(_env_file=None))
    assert all(engine._paddle is registry._paddle for engine in registry._engines.values())


def test_parser_handles_nested_results_and_invalid_scores():
    result = SharedPaddleOCR._parse(
        [
            {
                "res": {
                    "rec_texts": ["CONTOH", "", "INVALID", "UJIAN"],
                    "rec_scores": [0.8, 0.5, float("nan"), 1.2],
                }
            }
        ]
    )
    assert result == RawField("CONTOH UJIAN", 0.9)


def test_startup_failure_is_sanitized(monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("SECRET-SYNTHETIC-EXCEPTION")

    monkeypatch.setitem(sys.modules, "paddle", SimpleNamespace(set_flags=lambda flags: None))
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=fail))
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
