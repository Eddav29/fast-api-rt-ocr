import asyncio
from collections.abc import Callable
from typing import TypeVar

from fastapi.concurrency import run_in_threadpool

from src.ocr.config import OcrConfig
from src.ocr.exceptions import OcrTimeout, ServiceBusy

T = TypeVar("T")


class OcrLimiter:
    """No queue; timeout/cancellation never releases a still-running model."""

    def __init__(self, config: OcrConfig):
        self.config = config
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    async def run_exclusive(self, fn: Callable[..., T], *args) -> T:
        if self._lock.locked():
            raise ServiceBusy(self.config.BUSY_RETRY_AFTER_S)
        # Acquiring an unlocked asyncio.Lock completes without yielding.
        await self._lock.acquire()
        task = asyncio.create_task(run_in_threadpool(fn, *args))
        self._tasks.add(task)

        def finished(done: asyncio.Task) -> None:
            self._tasks.discard(done)
            self._lock.release()
            if not done.cancelled():
                done.exception()

        task.add_done_callback(finished)
        try:
            return await asyncio.wait_for(asyncio.shield(task), self.config.OCR_MAX_SECONDS)
        except TimeoutError:
            raise OcrTimeout() from None

    async def drain(self) -> None:
        # Shutdown must not unload shared models while timed-out threads use them.
        if self._tasks:
            await asyncio.shield(asyncio.gather(*self._tasks, return_exceptions=True))
