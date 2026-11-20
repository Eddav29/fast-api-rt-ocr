from src.exceptions import AppException
from src.ocr.constants import ErrorCode


class FileTooLarge(AppException):
    STATUS_CODE = 413
    CODE = ErrorCode.FILE_TOO_LARGE
    MESSAGE = "Ukuran berkas terlalu besar."


class UnsupportedMedia(AppException):
    STATUS_CODE = 415
    CODE = ErrorCode.UNSUPPORTED_MEDIA
    MESSAGE = "Berkas tidak dapat dibaca sebagai gambar."


class InvalidRequest(AppException):
    STATUS_CODE = 422
    CODE = ErrorCode.INVALID_REQUEST
    MESSAGE = "Permintaan tidak valid."


class ServiceBusy(AppException):
    STATUS_CODE = 503
    CODE = ErrorCode.SERVICE_BUSY
    MESSAGE = "Layanan sedang sibuk."

    def __init__(self, retry_after: int = 2):
        super().__init__(headers={"Retry-After": str(retry_after)})


class OcrTimeout(AppException):
    STATUS_CODE = 504
    CODE = ErrorCode.OCR_TIMEOUT
    MESSAGE = "Batas waktu pemrosesan OCR terlampaui."
