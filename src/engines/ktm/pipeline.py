from src.engines.ktm.adapter import adapt
from src.engines.yolo import YoloOcrEngine


class KTMEngine(YoloOcrEngine):
    DOCUMENT = "KTM"
    adapt = staticmethod(adapt)
