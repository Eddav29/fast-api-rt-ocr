from src.engines.ktp.adapter import adapt
from src.engines.yolo import YoloOcrEngine


class KTPEngine(YoloOcrEngine):
    DOCUMENT = "KTP"
    adapt = staticmethod(adapt)
