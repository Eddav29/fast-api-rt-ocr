from enum import StrEnum


class DocumentType(StrEnum):
    KTP = "KTP"
    SIM = "SIM"
    KTM = "KTM"


class ErrorCode(StrEnum):
    UNAUTHORIZED = "unauthorized"
    FILE_TOO_LARGE = "file_too_large"
    UNSUPPORTED_MEDIA = "unsupported_media"
    INVALID_REQUEST = "invalid_request"
    SERVICE_BUSY = "service_busy"
    OCR_TIMEOUT = "ocr_timeout"
    INTERNAL_ERROR = "internal_error"


CONTRACT_FIELDS: dict[DocumentType, tuple[str, ...]] = {
    DocumentType.KTP: (
        "nik",
        "nama_lengkap",
        "tempat_lahir",
        "tanggal_lahir",
        "jenis_kelamin",
        "status_perkawinan",
        "nomor_dokumen",
    ),
    DocumentType.SIM: (
        "nama_lengkap",
        "tempat_lahir",
        "tanggal_lahir",
        "jenis_kelamin",
        "nomor_dokumen",
    ),
    DocumentType.KTM: ("nama_lengkap", "kampus", "nomor_dokumen"),
}
