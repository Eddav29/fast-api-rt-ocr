from src.engines.adapters import put
from src.engines.base import RawField
from src.ocr import normalizers as n
from src.ocr.schemas import FieldValue


def adapt(native: dict[str, RawField]) -> dict[str, FieldValue]:
    native = dict(native)
    if (ttl := native.get("tempat_tanggal_lahir")) and ttl.value:
        place, date = n.split_ttl(ttl.value)
        native.setdefault("tempat_lahir", RawField(place, ttl.confidence))
        native.setdefault("tanggal_lahir", RawField(date, ttl.confidence))
    out: dict[str, FieldValue] = {}
    put(out, native, "nik", "nik", n.to_nik)
    put(out, native, "nama_lengkap", "nama", n.to_name)
    put(out, native, "tempat_lahir", "tempat_lahir", n.to_plain)
    put(out, native, "tanggal_lahir", "tanggal_lahir", n.to_iso_date)
    put(out, native, "jenis_kelamin", "jenis_kelamin", n.to_gender)
    put(out, native, "golongan_darah", "golongan_darah", n.to_blood)
    put(out, native, "alamat", "alamat", n.to_address)
    put(out, native, "rt_rw", "rt_rw", n.to_rt_rw)
    put(out, native, "kelurahan_desa", "kelurahan_desa", n.to_area)
    put(out, native, "kecamatan", "kecamatan", n.to_plain)
    put(out, native, "agama", "agama", n.to_religion)
    put(out, native, "status_perkawinan", "status_perkawinan", n.to_marital)
    put(out, native, "pekerjaan", "pekerjaan", n.to_plain)
    put(out, native, "kewarganegaraan", "kewarganegaraan", n.to_citizenship)
    put(out, native, "berlaku_hingga", "berlaku_hingga", n.to_validity)
    put(out, native, "kota_kabupaten", "kota_kabupaten", n.to_plain)
    put(out, native, "provinsi", "provinsi", n.strip_prefix("PROVINSI"))
    if "nik" in out:
        out["nomor_dokumen"] = out["nik"].model_copy()
    return out
