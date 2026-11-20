"""Native detector labels. Adapters still filter output to CONTRACT_FIELDS."""

import re
from collections.abc import Callable, Mapping

from src.engines.base import RawField
from src.ocr.schemas import FieldValue

KTP_ALIASES = {
    "nik": ("nik", "nomor_induk_kependudukan", "no_nik", "nomor_ktp", "no_ktp"),
    "nama": ("nama", "nama_lengkap", "name"),
    "tempat_tanggal_lahir": (
        "tempat_tanggal_lahir",
        "tempat_tgl_lahir",
        "ttl",
        "tempat_lahir_tanggal_lahir",
    ),
    "tempat_lahir": ("tempat_lahir",),
    "tanggal_lahir": ("tanggal_lahir", "tgl_lahir"),
    "jenis_kelamin": ("jenis_kelamin", "kelamin", "gender"),
    "status_perkawinan": ("status_perkawinan", "status_kawin", "perkawinan"),
    "golongan_darah": ("golongan_darah", "gol_darah"),
    "alamat": ("alamat",),
    "rt_rw": ("rt_rw", "rtrw"),
    "kelurahan_desa": ("kelurahan_desa", "kel_desa", "kelurahan", "desa"),
    "kecamatan": ("kecamatan",),
    "agama": ("agama",),
    "pekerjaan": ("pekerjaan",),
    "kewarganegaraan": ("kewarganegaraan",),
    "berlaku_hingga": ("berlaku_hingga", "masa_berlaku"),
    "kota_kabupaten": ("kota_kabupaten", "kabupaten_kota"),
    "provinsi": ("provinsi",),
    "__card__": ("ktp", "kartu_ktp", "ktp_card", "kartu_tanda_penduduk"),
}
SIM_ALIASES = {
    "no_sim": ("no_sim", "nomor_sim"),
    "nama_lengkap": ("nama_lengkap", "nama"),
    "tempat_lahir, tanggal-lahir": (
        "tempat_lahir, tanggal-lahir",
        "tempat_tanggal_lahir",
        "tempat_lahir_tanggal_lahir",
    ),
    "golongan_darah": ("golongan_darah", "gol_darah"),
    "golongan_darah,jenis_kelamin": ("golongan_darah,jenis_kelamin",),
    "tempat_lahir": ("tempat_lahir",),
    "tanggal_lahir": ("tanggal_lahir",),
    "jenis_kelamin": ("jenis_kelamin",),
    "alamat": ("alamat",),
    "pekerjaan": ("pekerjaan",),
    "masa_berlaku": ("masa_berlaku",),
    "diterbitkan_oleh": ("diterbitkan_oleh",),
    "golongan_sim": ("golongan_sim",),
    "__card__": ("kartu_sim", "sim_card", "sim"),
}
KTM_ALIASES = {
    "nama": ("nama", "nama_lengkap"),
    "nim": ("nim",),
    "kampus": ("kampus",),
    "jurusan": ("jurusan",),
    "masa_berlaku": ("masa_berlaku",),
    "__card__": ("kartu_ktm", "ktm_card", "ktm"),
}


def normalize_label(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.casefold()).strip("_")


def label_lookup(document: str) -> dict[str, str]:
    aliases = {"KTP": KTP_ALIASES, "SIM": SIM_ALIASES, "KTM": KTM_ALIASES}[document]
    return {normalize_label(alias): key for key, variants in aliases.items() for alias in variants}


def put(
    output: dict[str, FieldValue],
    native: Mapping[str, RawField],
    target: str,
    source: str,
    normalize: Callable[[str, float], FieldValue | None],
) -> None:
    raw = native.get(source)
    if raw and raw.value:
        value = normalize(raw.value, raw.confidence)
        if value and value.value:
            output[target] = value
