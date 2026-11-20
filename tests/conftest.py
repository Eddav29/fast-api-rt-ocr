import cv2
import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from src.config import Config
from src.engines.base import RawField
from src.engines.ktm.adapter import adapt as ktm_adapter
from src.engines.ktp.adapter import adapt as ktp_adapter
from src.engines.sim.adapter import adapt as sim_adapter
from src.main import create_app
from src.ocr.config import OcrConfig
from src.ocr.constants import DocumentType

HEADERS = {"X-Service-Key": "test-key"}


class FakeEngine:
    def __init__(self, document_type):
        self.document_type = document_type
        self.calls = 0
        self.ready = False

    def is_ready(self):
        return self.ready

    def extract(self, image):
        self.calls += 1
        return {
            "nik": RawField("3573012345678901", 0.93),
            "nama": RawField("CONTOH SINTETIS", 0.9),
            "nama_lengkap": RawField("CONTOH SINTETIS", 0.9),
            "tempat_tanggal_lahir": RawField("MALANG, 17-05-1999", 0.8),
            "tempat_lahir, tanggal-lahir": RawField("MALANG, 17-05-1999", 0.8),
            "jenis_kelamin": RawField("PRIA", 0.9),
            "status_perkawinan": RawField("BELUM KAWIN", 0.8),
            "no_sim": RawField("00123456789012", 0.9),
            "nim": RawField("AB00123", 0.9),
            "kampus": RawField("KAMPUS SINTETIS", 0.8),
            "golongan_darah": RawField("O", 0.9),
            "golongan_darah,jenis_kelamin": RawField("O - PRIA", 0.9),
            "alamat": RawField("JL CONTOH NO 1", 0.9),
            "rt_rw": RawField("001/002", 0.9),
            "kelurahan_desa": RawField("DESA CONTOH", 0.9),
            "kecamatan": RawField("KEC CONTOH", 0.9),
            "agama": RawField("ISLAM", 0.9),
            "pekerjaan": RawField("PELAJAR/MAHASISWA", 0.9),
            "kewarganegaraan": RawField("WNI", 0.9),
            "berlaku_hingga": RawField("SEUMUR HIDUP", 0.9),
            "kota_kabupaten": RawField("KOTA CONTOH", 0.9),
            "provinsi": RawField("PROVINSI JAWA CONTOH", 0.9),
            "masa_berlaku": RawField("31-01-2030", 0.9),
            "diterbitkan_oleh": RawField("POLRES CONTOH", 0.9),
            "golongan_sim": RawField("B I", 0.9),
            "jurusan": RawField("TEKNIK CONTOH", 0.9),
        }

    def adapt(self, native):
        return {
            DocumentType.KTP: ktp_adapter,
            DocumentType.SIM: sim_adapter,
            DocumentType.KTM: ktm_adapter,
        }[self.document_type](native)


class FakeRegistry:
    def __init__(self):
        self.engines = {kind: FakeEngine(kind) for kind in DocumentType}
        self.closed = False

    def load_all(self):
        for engine in self.engines.values():
            engine.ready = True

    def get_engine(self, document_type):
        return self.engines[document_type]

    def status(self):
        return {kind.value: engine.is_ready() for kind, engine in self.engines.items()}

    def close(self):
        self.closed = True


@pytest.fixture
def registry():
    return FakeRegistry()


@pytest.fixture
def ocr_config():
    return OcrConfig(_env_file=None)


@pytest.fixture
async def app(registry, ocr_config):
    app = create_app(
        settings=Config(_env_file=None, OCR_SERVICE_KEY="test-key", ENVIRONMENT="local"),
        ocr_config=ocr_config,
        engines=registry,
    )
    async with app.router.lifespan_context(app):
        yield app
    assert registry.closed


@pytest.fixture
async def client(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


@pytest.fixture(scope="session")
def image_bytes():
    image = np.random.default_rng(42).integers(30, 220, (500, 800, 3), dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success
    return encoded.tobytes()
