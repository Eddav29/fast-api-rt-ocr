import asyncio
import logging
import threading

import cv2
import numpy as np
import pytest

from src.config import Config
from src.engines.base import RawField
from src.main import create_app
from src.ocr.constants import CONTRACT_FIELDS, DocumentType
from src.ocr.schemas import FieldValue

HEADERS = {"X-Service-Key": "test-key"}

URL = "/v1/ocr/extract"


async def post(client, image, kind="KTP", headers=None):
    return await client.post(
        URL,
        data={"document_type": kind},
        files={"file": ("synthetic.png", image, "image/png")},
        headers=HEADERS if headers is None else headers,
    )


@pytest.mark.parametrize("kind", list(DocumentType))
async def test_success_contract(client, image_bytes, kind):
    response = await post(client, image_bytes, kind)
    assert response.status_code == 200, response.text
    data = response.json()
    assert set(data) == {
        "status",
        "request_id",
        "document_type",
        "quality",
        "fields",
        "missing_fields",
        "processing_ms",
    }
    assert data["status"] == "ok"
    assert set(data["fields"]) == set(CONTRACT_FIELDS[kind])
    assert data["missing_fields"] == []
    assert data["fields"]["nomor_dokumen"]["value"]
    assert ("nik" in data["fields"]) == (kind == DocumentType.KTP)
    assert data["processing_ms"] >= 0
    assert response.headers["X-Request-Id"] == data["request_id"]


@pytest.mark.parametrize("headers", [{}, {"X-Service-Key": "wrong"}])
async def test_unauthorized(client, headers):
    response = await post(client, b"not an image", "INVALID", headers)
    assert response.status_code == 401
    assert response.json()["code"] == "unauthorized"


async def test_unauthorized_body_is_never_read(client):
    async def forbidden_body():
        raise AssertionError("Unauthorized body must not be consumed")
        yield b""

    response = await client.post(
        URL,
        content=forbidden_body(),
        headers={"Content-Type": "multipart/form-data; boundary=test"},
    )
    assert response.status_code == 401


@pytest.mark.parametrize("kind", ["PASPOR", "ktp", ""])
async def test_invalid_document_type_precedes_decode(client, kind):
    response = await post(client, b"not an image", kind)
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"


async def test_not_an_image(client):
    response = await post(client, b"hello")
    assert response.status_code == 415
    assert response.json()["code"] == "unsupported_media"


async def test_content_type_not_trusted(client, image_bytes):
    response = await client.post(
        URL,
        data={"document_type": "KTP"},
        files={"file": ("image.txt", image_bytes, "text/plain")},
        headers=HEADERS,
    )
    assert response.status_code == 200


async def test_small_dimensions(client):
    _, image = cv2.imencode(".png", np.zeros((499, 800, 3), dtype=np.uint8))
    response = await post(client, image.tobytes())
    assert response.status_code == 422


async def test_pixel_limit_checked_before_decode(client, image_bytes, ocr_config, monkeypatch):
    ocr_config.MAX_IMAGE_PIXELS = 100

    def forbidden_decode(*args):
        raise AssertionError("Must reject before allocation")

    monkeypatch.setattr(cv2, "imdecode", forbidden_decode)
    response = await post(client, image_bytes)
    assert response.status_code == 422


async def test_file_limit(client, ocr_config):
    response = await post(client, b"x" * (ocr_config.MAX_UPLOAD_BYTES + 1))
    assert response.status_code == 413
    assert response.json()["code"] == "file_too_large"


async def test_chunked_request_limit(client, ocr_config):
    async def body():
        yield b"x" * (ocr_config.MAX_UPLOAD_BYTES + ocr_config.MULTIPART_OVERHEAD_BYTES + 1)

    response = await client.post(
        URL,
        content=body(),
        headers={**HEADERS, "Content-Type": "multipart/form-data; boundary=test"},
    )
    assert response.status_code == 413


async def test_upload_never_rolls_to_disk(client, image_bytes, monkeypatch):
    import tempfile

    assert len(image_bytes) > 1024 * 1024

    def forbidden_rollover(*args):
        raise AssertionError("Image must never reach disk")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", forbidden_rollover)
    assert (await post(client, image_bytes)).status_code == 200


@pytest.mark.parametrize(
    "body,content_type", [(b"bad", "application/json"), (b"bad", "multipart/form-data")]
)
async def test_bad_multipart(client, body, content_type):
    response = await client.post(
        URL, content=body, headers={**HEADERS, "Content-Type": content_type}
    )
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"


async def test_missing_file(client):
    response = await client.post(URL, data={"document_type": "KTP"}, headers=HEADERS)
    assert response.status_code == 422


async def test_extra_form_fields_rejected(client, image_bytes):
    response = await client.post(
        URL,
        data={"document_type": "KTP", "unexpected": "x"},
        files={"file": ("a.png", image_bytes)},
        headers=HEADERS,
    )
    assert response.status_code == 422


async def test_quality_failed_does_not_run_ocr(client, registry):
    _, encoded = cv2.imencode(".png", np.zeros((500, 800, 3), dtype=np.uint8))
    response = await post(client, encoded.tobytes())
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "quality_failed"
    assert data["fields"] == {}
    assert set(data["quality"]["reasons"]) == {"blur", "too_dark"}
    assert registry.get_engine(DocumentType.KTP).calls == 0


async def test_missing_and_whitelist_final_defense(client, registry, image_bytes):
    engine = registry.get_engine(DocumentType.KTP)
    engine.adapt = lambda raw: {
        "nomor_kk": FieldValue(value="SECRET", confidence=1),
        "nik": FieldValue(value=None, confidence=0),
    }
    response = await post(client, image_bytes)
    assert response.json()["fields"] == {}
    assert response.json()["missing_fields"] == list(CONTRACT_FIELDS[DocumentType.KTP])


async def test_sim_name_containing_birth_date_is_omitted(client, registry, image_bytes):
    engine = registry.get_engine(DocumentType.SIM)
    original_extract = engine.extract

    def extract_with_ttl_as_name(image):
        fields = original_extract(image)
        fields["nama_lengkap"] = RawField("LAMONGAN 23-06-1089", 0.801)
        return fields

    engine.extract = extract_with_ttl_as_name
    response = await post(client, image_bytes, "SIM")

    assert response.status_code == 200
    data = response.json()
    assert "nama_lengkap" not in data["fields"]
    assert "nama_lengkap" in data["missing_fields"]


async def test_ocr_log_contains_only_detected_field_names(client, image_bytes, caplog):
    with caplog.at_level(logging.INFO):
        response = await post(client, image_bytes, "SIM")

    assert response.status_code == 200
    assert "detected_fields=" in caplog.text
    assert "CONTOH SINTETIS" not in caplog.text


async def test_request_id_forwarded_and_sanitized(client, image_bytes):
    response = await post(client, image_bytes, headers={**HEADERS, "X-Request-Id": "test-123"})
    assert response.json()["request_id"] == "test-123"
    response = await post(client, image_bytes, headers={**HEADERS, "X-Request-Id": "bad id"})
    assert response.json()["request_id"] != "bad id"


async def test_internal_errors_hide_pii(client, registry, image_bytes, caplog):
    def fail(image):
        raise RuntimeError("PRIVATE-SYNTHETIC-DOCUMENT-TEXT")

    registry.get_engine(DocumentType.KTP).extract = fail
    with caplog.at_level(logging.INFO):
        response = await post(client, image_bytes)
    assert response.status_code == 500
    assert response.json()["code"] == "internal_error"
    assert "PRIVATE-SYNTHETIC" not in response.text + caplog.text


async def test_busy_and_timeout_http(client, registry, image_bytes, ocr_config):
    ocr_config.OCR_MAX_SECONDS = 0.15
    entered, release = threading.Event(), threading.Event()

    def slow(image):
        entered.set()
        release.wait(3)
        return {}

    registry.get_engine(DocumentType.KTP).extract = slow
    first = asyncio.create_task(post(client, image_bytes))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        busy = await post(client, image_bytes, "SIM")
        assert busy.status_code == 503
        assert busy.json()["code"] == "service_busy"
        assert busy.headers["Retry-After"] == "2"
        timeout = await first
        assert timeout.status_code == 504
        assert timeout.json()["code"] == "ocr_timeout"
        assert (await post(client, image_bytes)).status_code == 503
    finally:
        release.set()
        await first


async def test_health_and_docs(client, app, registry):
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["engines"] == {"KTP": True, "SIM": True, "KTM": True}
    registry.get_engine(DocumentType.KTP).ready = False
    assert (await client.get("/health")).status_code == 503
    spec = (await client.get("/openapi.json")).json()
    assert "multipart/form-data" in spec["paths"][URL]["post"]["requestBody"]["content"]
    assert (
        create_app(
            Config(_env_file=None, OCR_SERVICE_KEY="test", ENVIRONMENT="production")
        ).openapi_url
        is None
    )
