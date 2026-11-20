"""Bounded multipart parsing without Starlette's default 1 MiB disk rollover."""

from collections.abc import AsyncIterator

from fastapi import Request
from fastapi.routing import APIRoute
from starlette.formparsers import MultiPartException, MultiPartParser

from src.auth import check_service_key
from src.ocr.exceptions import FileTooLarge, InvalidRequest


class MemoryMultiPartParser(MultiPartParser):
    def __init__(self, *args, upload_limit: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.upload_limit = upload_limit
        # on_part_data rejects oversized files before UploadFile.write can roll over.
        self.spool_max_size = upload_limit + 1
        self._file_bytes = 0

    def on_part_begin(self) -> None:
        self._file_bytes = 0
        super().on_part_begin()

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if self._current_part.file is not None:
            self._file_bytes += end - start
            if self._file_bytes > self.upload_limit:
                raise FileTooLarge()
        super().on_part_data(data, start, end)


class MemoryUploadRoute(APIRoute):
    def get_route_handler(self):
        original = super().get_route_handler()

        async def route(request: Request):
            # FastAPI ordinarily parses multipart before resolving dependencies.
            # Authenticate first so unauthorized bodies never allocate image buffers.
            check_service_key(request.headers.get("X-Service-Key"), request.app.state.settings)
            config = request.app.state.ocr_config
            total_limit = config.MAX_UPLOAD_BYTES + config.MULTIPART_OVERHEAD_BYTES
            length = request.headers.get("content-length")
            if length:
                try:
                    size = int(length)
                except ValueError:
                    raise InvalidRequest() from None
                if size < 0:
                    raise InvalidRequest()
                if size > total_limit:
                    raise FileTooLarge()
            if (
                request.headers.get("content-type", "").split(";", 1)[0].lower()
                != "multipart/form-data"
            ):
                raise InvalidRequest()

            async def bounded_stream() -> AsyncIterator[bytes]:
                received = 0
                async for chunk in request.stream():
                    received += len(chunk)
                    if received > total_limit:
                        raise FileTooLarge()
                    yield chunk

            parser = MemoryMultiPartParser(
                request.headers,
                bounded_stream(),
                upload_limit=config.MAX_UPLOAD_BYTES,
                max_files=1,
                max_fields=1,
                max_part_size=128,
            )
            try:
                form = await parser.parse()
            except MultiPartException:
                raise InvalidRequest() from None
            try:
                if set(form) != {"file", "document_type"}:
                    raise InvalidRequest()
                # Cache this bounded form for FastAPI's normal Form/UploadFile validation.
                request._form = form
                return await original(request)
            finally:
                await form.close()

        return route
