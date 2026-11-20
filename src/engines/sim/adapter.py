import re

from src.engines.adapters import put
from src.engines.base import RawField
from src.ocr import normalizers as n
from src.ocr.schemas import FieldValue


def adapt(native: dict[str, RawField]) -> dict[str, FieldValue]:
    native = {
        key: RawField(
            re.sub(r"^[1-6]\s*[.:\-]\s*", "", raw.value.strip()).strip(" :")
            if raw.value and key != "no_sim"
            else raw.value,
            raw.confidence,
        )
        for key, raw in native.items()
    }
    if (ttl := native.get("tempat_lahir, tanggal-lahir")) and ttl.value:
        place, date = n.split_ttl(ttl.value)
        native.setdefault("tempat_lahir", RawField(place, ttl.confidence))
        native.setdefault("tanggal_lahir", RawField(date, ttl.confidence))
    if (combined := native.get("golongan_darah,jenis_kelamin")) and combined.value:
        text = combined.value.upper().replace("1", "I").replace("0", "O")
        match = re.search(r"\b(PRIA|WANITA|LAKI[\s-]*LAKI|PEREMPUAN)\b", text)
        if match:
            native.setdefault("jenis_kelamin", RawField(match.group(), combined.confidence))
            blood = re.sub(r"\s*[-\u2013]\s*$", "", combined.value[: match.start()]).strip()
        else:
            blood = re.split(r"\s*[-\u2013]\s*", combined.value, maxsplit=1)[0]
        native.setdefault("golongan_darah", RawField(blood, combined.confidence))
    out: dict[str, FieldValue] = {}
    put(out, native, "nama_lengkap", "nama_lengkap", n.to_name)
    put(out, native, "tempat_lahir", "tempat_lahir", n.to_plain)
    put(out, native, "tanggal_lahir", "tanggal_lahir", n.to_iso_date)
    put(out, native, "golongan_darah", "golongan_darah", n.to_blood)
    put(out, native, "jenis_kelamin", "jenis_kelamin", n.to_gender)
    put(out, native, "alamat", "alamat", n.to_address)
    put(out, native, "pekerjaan", "pekerjaan", n.to_plain)
    put(out, native, "masa_berlaku", "masa_berlaku", n.to_date_in_text)
    put(out, native, "diterbitkan_oleh", "diterbitkan_oleh", n.to_issuer)
    put(out, native, "golongan_sim", "golongan_sim", n.to_license_class)
    if (number := native.get("no_sim")) and number.value:
        value = n.digits_only(number.value)
        if value:
            out["nomor_dokumen"] = FieldValue(value=value, confidence=number.confidence)
    return out
