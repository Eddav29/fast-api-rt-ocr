import numpy as np

from src.engines.yolo import YoloOcrEngine


class _Value:
    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


class _Box:
    def __init__(self, box):
        self.cls = _Value(0)
        self.conf = _Value(0.95)
        self.xyxy = np.array([box], dtype=float)


class _Result:
    def __init__(self, box):
        self.boxes = [_Box(box)]


class _SimProbe(YoloOcrEngine):
    DOCUMENT = "SIM"


def _engine(monkeypatch, box):
    engine = _SimProbe()
    engine._classes = {0: "__card__"}
    engine._detector = object()
    engine._predict = lambda *_args, **_kwargs: [_Result(box)]
    monkeypatch.setattr("src.engines.yolo.prepare_sim_card", lambda image: image)
    return engine


def test_sim_ignores_card_box_with_implausible_aspect_ratio(monkeypatch):
    image = np.zeros((600, 1000, 3), dtype=np.uint8)
    image[:, :100] = 7

    selected = _engine(monkeypatch, (0, 0, 900, 400))._card(image)

    assert selected is image


def test_sim_keeps_card_box_with_plausible_aspect_ratio(monkeypatch):
    image = np.zeros((600, 1000, 3), dtype=np.uint8)

    selected = _engine(monkeypatch, (100, 100, 900, 600))._card(image)

    assert selected is not image
    assert selected.shape[0] < image.shape[0]
    assert selected.shape[1] < image.shape[1]
