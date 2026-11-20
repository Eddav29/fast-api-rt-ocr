from src.engines.sim.adapter import adapt
from src.engines.yolo import YoloOcrEngine


class SIMEngine(YoloOcrEngine):
    DOCUMENT = "SIM"
    adapt = staticmethod(adapt)
