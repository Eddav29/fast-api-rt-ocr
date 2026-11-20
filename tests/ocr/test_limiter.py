import asyncio
import threading

import pytest

from src.ocr.config import OcrConfig
from src.ocr.exceptions import OcrTimeout, ServiceBusy
from src.ocr.limiter import OcrLimiter


@pytest.mark.parametrize("cancel", [False, True])
async def test_keeps_slot_until_background_thread_finishes(cancel):
    limiter = OcrLimiter(OcrConfig(_env_file=None, OCR_MAX_SECONDS=0.05))
    entered, release = threading.Event(), threading.Event()

    def slow():
        entered.set()
        release.wait(3)
        return "done"

    request = asyncio.create_task(limiter.run_exclusive(slow))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        if cancel:
            request.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else OcrTimeout):
            await request
        assert limiter.busy
        with pytest.raises(ServiceBusy) as caught:
            await limiter.run_exclusive(lambda: None)
        assert caught.value.headers == {"Retry-After": "2"}
    finally:
        release.set()
        await limiter.drain()
    assert not limiter.busy
    assert await limiter.run_exclusive(lambda: "ok") == "ok"


async def test_releases_slot_after_exception():
    limiter = OcrLimiter(OcrConfig(_env_file=None))

    def failing():
        raise ValueError("synthetic failure")

    with pytest.raises(ValueError):
        await limiter.run_exclusive(failing)
    assert not limiter.busy
    assert await limiter.run_exclusive(lambda: 42) == 42
