from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from src.ocr.constants import ErrorCode


class AppException(Exception):
    STATUS_CODE = 500
    CODE = ErrorCode.INTERNAL_ERROR
    MESSAGE = "Terjadi kesalahan pada layanan."

    def __init__(self, message: str | None = None, *, headers: dict[str, str] | None = None):
        self.message = message or self.MESSAGE
        self.headers = headers
        super().__init__(self.message)


class Unauthorized(AppException):
    STATUS_CODE = 401
    CODE = ErrorCode.UNAUTHORIZED
    MESSAGE = "Kunci layanan tidak valid."


def error_response(exc: AppException) -> JSONResponse:
    return JSONResponse(
        {"status": "error", "code": exc.CODE, "message": exc.message},
        status_code=exc.STATUS_CODE,
        headers=exc.headers,
    )


def register_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppException)
    async def application_error(_: Request, exc: AppException):
        return error_response(exc)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, __: RequestValidationError):
        return JSONResponse(
            {
                "status": "error",
                "code": ErrorCode.INVALID_REQUEST,
                "message": "Permintaan tidak valid.",
            },
            status_code=422,
        )

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException):
        return JSONResponse(
            {
                "status": "error",
                "code": ErrorCode.INVALID_REQUEST,
                "message": "Permintaan tidak valid.",
            },
            status_code=exc.status_code,
        )

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, __: Exception):
        return error_response(AppException())
