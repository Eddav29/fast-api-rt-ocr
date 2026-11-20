"""Opt-in private local smoke test. Run: python -m scripts.smoke_test.

Only metadata is printed. Input photos, native OCR text and response bodies are
never displayed or saved. No expected identity values are embedded in this file.
"""

import argparse
import asyncio
import contextlib
import json
import os
import secrets
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = {"KTP": "ktp.jpg", "SIM": "sim_example.jpg", "KTM": "ktm.jpg"}


@contextlib.contextmanager
def quiet_backends():
    """Suppress Python and native library output, including accidental OCR logs."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(fd) for fd in (1, 2)]
    try:
        with open(os.devnull, "w", encoding="utf-8") as sink:
            for fd in (1, 2):
                os.dup2(sink.fileno(), fd)
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                yield
    finally:
        for fd, original in zip((1, 2), saved, strict=True):
            os.dup2(original, fd)
            os.close(original)


async def smoke(*, engine_only: bool = False):
    import psutil
    from fastapi.concurrency import run_in_threadpool
    from httpx import ASGITransport, AsyncClient

    from src.config import Config
    from src.engines.registry import EngineRegistry
    from src.main import create_app
    from src.ocr.config import OcrConfig
    from src.ocr.constants import CONTRACT_FIELDS, DocumentType

    key = secrets.token_urlsafe(32)
    registry = EngineRegistry()
    config = OcrConfig()
    app = create_app(
        Config(_env_file=None, OCR_SERVICE_KEY=key, ENVIRONMENT="production"),
        ocr_config=config,
        engines=registry,
    )
    rows = []
    started = time.perf_counter()
    async with app.router.lifespan_context(app):
        startup_ms = round((time.perf_counter() - started) * 1000)
        memory_mb = round(psutil.Process().memory_info().rss / 1024**2)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://local") as client:
            health = await client.get("/health")
            for kind, filename in SAMPLES.items():
                path = ROOT / "tests/test-images" / filename
                if not path.is_file():
                    rows.append({"document_type": kind, "result": "sample_missing"})
                    continue
                raw = path.read_bytes()
                if engine_only:
                    # Diagnostic only: tests inference, NOT production acceptance.
                    # The API's dimension and quality policies remain unchanged.
                    import cv2
                    import numpy as np

                    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        rows.append({"document_type": kind, "result": "decode_failed"})
                        continue
                    engine = registry.get_engine(DocumentType(kind))
                    inference_started = time.perf_counter()
                    # Deliberately measure full engine runtime, including runs
                    # slower than the API budget. Calls are awaited serially.
                    native = await run_in_threadpool(engine.extract, image)
                    fields = engine.adapt(native)
                    allowed = CONTRACT_FIELDS[DocumentType(kind)]
                    rows.append(
                        {
                            "document_type": kind,
                            "result": "ok",
                            "field_count": len(fields),
                            "contract_ok": set(fields).issubset(allowed),
                            "document_number_present": bool(
                                fields.get("nomor_dokumen") and fields["nomor_dokumen"].value
                            ),
                            "missing_fields": [name for name in allowed if name not in fields],
                            "within_api_time_budget": (
                                time.perf_counter() - inference_started <= config.OCR_MAX_SECONDS
                            ),
                            "processing_ms": round(
                                (time.perf_counter() - inference_started) * 1000
                            ),
                        }
                    )
                    continue
                response = await client.post(
                    "/v1/ocr/extract",
                    headers={"X-Service-Key": key},
                    data={"document_type": kind},
                    files={"file": ("private.jpg", raw, "image/jpeg")},
                )
                body = response.json()
                allowed = CONTRACT_FIELDS[DocumentType(kind)]
                fields = body.get("fields", {})
                contract_ok = (
                    set(fields).issubset(allowed)
                    and ("nik" not in fields or kind == "KTP")
                    and "nomor_kk" not in fields
                    and set(body.get("missing_fields", [])).issubset(allowed)
                )
                row = {
                    "document_type": kind,
                    "http_status": response.status_code,
                    "result": body.get("status"),
                    "error_code": body.get("code"),
                    "field_count": len(fields),
                    "contract_ok": contract_ok,
                    "document_number_present": bool(fields.get("nomor_dokumen", {}).get("value")),
                    "missing_fields": body.get("missing_fields", []),
                    "quality_reasons": body.get("quality", {}).get("reasons", []),
                    "processing_ms": body.get("processing_ms"),
                }
                if response.status_code == 422:
                    # Report dimensions only, never bypass production validation.
                    from PIL import Image

                    with Image.open(path) as header:
                        row["image_dimensions"] = list(header.size)
                rows.append(row)

    return {
        "mode": "engine_only" if engine_only else "api",
        "health_http_status": health.status_code,
        "startup_ms": startup_ms,
        "worker_rss_mb_after_load": memory_mb,
        "samples": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine-only",
        action="store_true",
        help="Diagnostic inference only; HTTP validation rules remain unchanged",
    )
    args = parser.parse_args()
    try:
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        with quiet_backends():
            result = asyncio.run(smoke(engine_only=args.engine_only))
    except Exception as exc:
        print(json.dumps({"result": "smoke_failed", "error_type": type(exc).__name__}))
        return 1
    print(json.dumps(result, indent=2))
    return (
        0
        if all(
            (args.engine_only or row.get("http_status") == 200)
            and row.get("result") == "ok"
            and row.get("contract_ok")
            and row.get("document_number_present")
            for row in result["samples"]
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
