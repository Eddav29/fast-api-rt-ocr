"""Native detector labels; aliases never enlarge the public field contract."""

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
    "golongan_darah,jenis_kelamin": ("golongan_darah,jenis_kelamin",),
    "tempat_lahir": ("tempat_lahir",),
    "tanggal_lahir": ("tanggal_lahir",),
    "jenis_kelamin": ("jenis_kelamin",),
    "__card__": ("kartu_sim", "sim_card", "sim"),
}
KTM_ALIASES = {
    "nama": ("nama", "nama_lengkap"),
    "nim": ("nim",),
    "kampus": ("kampus",),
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
