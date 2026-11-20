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


# Revised contract: every field the detectors read, because the RT data system
# stores them all. Extends TDD 6.3, which listed a smaller set. nomor_kk is
# still never returned.
CONTRACT_FIELDS: dict[DocumentType, tuple[str, ...]] = {
    DocumentType.KTP: (
        "nik",
        "nama_lengkap",
        "tempat_lahir",
        "tanggal_lahir",
        "jenis_kelamin",
        "golongan_darah",
        "alamat",
        "rt_rw",
        "kelurahan_desa",
        "kecamatan",
        "agama",
        "status_perkawinan",
        "pekerjaan",
        "kewarganegaraan",
        "berlaku_hingga",
        "kota_kabupaten",
        "provinsi",
        "nomor_dokumen",
    ),
    DocumentType.SIM: (
        "nama_lengkap",
        "tempat_lahir",
        "tanggal_lahir",
        "golongan_darah",
        "jenis_kelamin",
        "alamat",
        "pekerjaan",
        "masa_berlaku",
        "diterbitkan_oleh",
        "golongan_sim",
        "nomor_dokumen",
    ),
    DocumentType.KTM: (
        "nama_lengkap",
        "kampus",
        "jurusan",
        "masa_berlaku",
        "nomor_dokumen",
    ),
}
