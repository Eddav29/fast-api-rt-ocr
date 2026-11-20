from src.engines.adapters import put
from src.engines.base import RawField
from src.ocr import normalizers as n
from src.ocr.schemas import FieldValue


def adapt(native: dict[str, RawField]) -> dict[str, FieldValue]:
    out: dict[str, FieldValue] = {}
    put(out, native, "nama_lengkap", "nama", n.to_plain)
    put(out, native, "kampus", "kampus", n.to_plain)
    put(out, native, "jurusan", "jurusan", n.to_plain)
    put(out, native, "masa_berlaku", "masa_berlaku", n.to_month_year)
    if (nim := native.get("nim")) and nim.value:
        value = "".join(nim.value.split()).upper()
        if value:
            out["nomor_dokumen"] = FieldValue(value=value, confidence=nim.confidence)
    return out
