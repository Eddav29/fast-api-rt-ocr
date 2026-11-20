import pytest

from src.engines.adapters import label_lookup
from src.engines.base import RawField
from src.engines.config import EngineSettings
from src.engines.ktm.adapter import adapt as adapt_ktm
from src.engines.ktp.adapter import adapt as adapt_ktp
from src.engines.ktp.pipeline import KTPEngine
from src.engines.sim.adapter import adapt as adapt_sim
from src.ocr.constants import CONTRACT_FIELDS, DocumentType

KTP_LABELS = {
    0: "agama",
    1: "alamat",
    2: "berlaku_hingga",
    3: "golongan_darah",
    4: "jenis_kelamin",
    5: "kecamatan",
    6: "kelurahan_desa",
    7: "kewarganegaraan",
    8: "kota_kabupaten",
    9: "ktp",
    10: "nama",
    11: "nik",
    12: "pekerjaan",
    13: "provinsi",
    14: "rt_rw",
    15: "status_perkawinan",
    16: "tempat_tanggal_lahir",
}


def test_ktp_actual_checkpoint_labels_are_all_mapped():
    engine = KTPEngine(EngineSettings(_env_file=None))
    mapped = engine._map_classes(KTP_LABELS)
    assert set(mapped) == set(KTP_LABELS)
    assert mapped[9] == "__card__"
    assert {v for v in mapped.values() if v != "__card__"} == {
        label for label in KTP_LABELS.values() if label != "ktp"
    }


def test_ktp_all_fields_normalized():
    out = adapt_ktp(
        {
            "nik": RawField("3573O12345678901", 0.93),
            "nama": RawField("  contoh   sintetis ", 0.9),
            "tempat_tanggal_lahir": RawField("MALANG, 17-05-1999", 0.8),
            "jenis_kelamin": RawField("LAKI-LAKI", 0.95),
            "golongan_darah": RawField("O", 0.9),
            "alamat": RawField("jl contoh  no 1", 0.9),
            "rt_rw": RawField("1/2", 0.9),
            "kelurahan_desa": RawField("desa contoh", 0.9),
            "kecamatan": RawField("kec contoh", 0.9),
            "agama": RawField("ISLM", 0.9),
            "status_perkawinan": RawField("BELUM KAWIN", 0.7),
            "pekerjaan": RawField("pelajar/mahasiswa", 0.9),
            "kewarganegaraan": RawField("WN1", 0.9),
            "berlaku_hingga": RawField("SEUMUR HIDUP", 0.9),
            "kota_kabupaten": RawField("KOTA CONTOH", 0.9),
            "provinsi": RawField("PROVINSI JAWA CONTOH", 0.9),
            "nomor_kk": RawField("PRIVATE", 0.99),
        }
    )
    assert set(out) == set(CONTRACT_FIELDS[DocumentType.KTP])
    assert out["nik"] == out["nomor_dokumen"]
    assert out["nik"].value == "3573012345678901"
    assert out["tanggal_lahir"].value == "1999-05-17"
    assert out["nama_lengkap"].value == "CONTOH SINTETIS"
    assert out["alamat"].value == "JL CONTOH NO 1"
    assert out["rt_rw"].value == "001/002"
    assert out["agama"].value == "Islam"
    assert out["kewarganegaraan"].value == "WNI"
    assert out["provinsi"].value == "JAWA CONTOH"
    assert out["berlaku_hingga"].value == "SEUMUR HIDUP"
    assert out["golongan_darah"].value == "O"


def test_ktp_unreadable_enumerations_are_missing_not_guessed():
    out = adapt_ktp(
        {
            "agama": RawField("XYZXYZ", 0.9),
            "golongan_darah": RawField("-", 0.9),
            "rt_rw": RawField("001", 0.9),
            "kewarganegaraan": RawField("????", 0.9),
        }
    )
    assert out == {}


def test_sim_all_fields_from_combined_labels():
    out = adapt_sim(
        {
            "no_sim": RawField("0012-3456-789012", 0.91),
            "nama_lengkap": RawField("1. contoh sintetis", 0.9),
            "tempat_lahir, tanggal-lahir": RawField("2. MALANG 17.05.1999", 0.8),
            "golongan_darah,jenis_kelamin": RawField("3. O - PR1A", 0.85),
            "alamat": RawField("4. jl contoh", 0.8),
            "pekerjaan": RawField("5. pelajar/mahasiswa", 0.8),
            "masa_berlaku": RawField("6. 17-05-2030", 0.8),
            "diterbitkan_oleh": RawField("JAT1M", 0.8),
            "golongan_sim": RawField("B1", 0.8),
            "nik": RawField("PRIVATE", 1),
        }
    )
    assert set(out) == set(CONTRACT_FIELDS[DocumentType.SIM])
    assert out["nomor_dokumen"].value == "00123456789012"
    assert out["jenis_kelamin"].value == "Laki-laki"
    assert out["golongan_darah"].value == "O"
    assert out["tanggal_lahir"].value == "1999-05-17"
    assert out["masa_berlaku"].value == "2030-05-17"
    assert out["golongan_sim"].value == "B I"
    assert out["diterbitkan_oleh"].value == "JATIM"
    assert "nik" not in out


def test_sim_standalone_blood_group_label_is_adapted():
    out = adapt_sim({"golongan_darah": RawField("O+", 0.9)})

    assert out["golongan_darah"].value == "O+"
    assert label_lookup("SIM")["golongan_darah"] == "golongan_darah"


def test_sim_name_holding_birth_line_is_missing_not_wrong():
    out = adapt_sim(
        {
            "nama_lengkap": RawField("LAMONGAN 23-06-1089", 0.8),
            "tempat_lahir, tanggal-lahir": RawField("3. KOTA CONTOH, 23-06-1999", 0.99),
        }
    )
    assert "nama_lengkap" not in out
    assert out["tempat_lahir"].value == "KOTA CONTOH"
    assert out["tanggal_lahir"].value == "1999-06-23"


def test_ktm_all_fields_and_alphanumeric_nim():
    out = adapt_ktm(
        {
            "nim": RawField(" ab 00123 ", 0.4),
            "nama": RawField("contoh", 0.8),
            "kampus": RawField("POLTEKKA", 0.8),
            "jurusan": RawField("d-iv t. contoh", 0.8),
            "masa_berlaku": RawField("O8/27", 0.8),
        }
    )
    assert set(out) == set(CONTRACT_FIELDS[DocumentType.KTM])
    assert out["nomor_dokumen"].value == "AB00123"
    assert out["nomor_dokumen"].confidence == 0.4
    assert out["kampus"].value == "POLITEKNIK NEGERI MALANG"
    assert out["masa_berlaku"].value == "08/27"
    assert out["jurusan"].value == "D-IV T. CONTOH"


@pytest.mark.parametrize("adapter", [adapt_ktp, adapt_sim, adapt_ktm])
def test_empty_fields_are_omitted(adapter):
    assert adapter({}) == {}
