import pytest

from src.engines.base import RawField
from src.engines.config import EngineSettings
from src.engines.ktm.adapter import adapt as adapt_ktm
from src.engines.ktp.adapter import adapt as adapt_ktp
from src.engines.ktp.pipeline import KTPEngine
from src.engines.sim.adapter import adapt as adapt_sim
from src.ocr.constants import CONTRACT_FIELDS, DocumentType


def test_ktp_actual_checkpoint_labels():
    engine = KTPEngine(EngineSettings(_env_file=None))
    labels = {
        0: "agama",
        4: "jenis_kelamin",
        9: "ktp",
        10: "nama",
        11: "nik",
        15: "status_perkawinan",
        16: "tempat_tanggal_lahir",
    }
    mapped = engine._map_classes(labels)
    assert mapped == {
        4: "jenis_kelamin",
        9: "__card__",
        10: "nama",
        11: "nik",
        15: "status_perkawinan",
        16: "tempat_tanggal_lahir",
    }


def test_ktp_normalizes_and_discards_private_fields():
    out = adapt_ktp(
        {
            "nik": RawField("3573O12345678901", 0.93),
            "nama": RawField("  contoh   sintetis ", 0.9),
            "tempat_tanggal_lahir": RawField("MALANG, 17-05-1999", 0.8),
            "jenis_kelamin": RawField("LAKI-LAKI", 0.95),
            "status_perkawinan": RawField("BELUM KAWIN", 0.7),
            "alamat": RawField("PRIVATE", 0.99),
            "nomor_kk": RawField("PRIVATE", 0.99),
        }
    )
    assert set(out) == set(CONTRACT_FIELDS[DocumentType.KTP])
    assert out["nik"] == out["nomor_dokumen"]
    assert out["nik"].value == "3573012345678901"
    assert out["tanggal_lahir"].value == "1999-05-17"
    assert out["nama_lengkap"].value == "CONTOH SINTETIS"


def test_sim_actual_combined_labels():
    out = adapt_sim(
        {
            "no_sim": RawField("0012-3456-789012", 0.91),
            "nama_lengkap": RawField("1. contoh sintetis", 0.9),
            "tempat_lahir, tanggal-lahir": RawField("2. MALANG 17.05.1999", 0.8),
            "golongan_darah,jenis_kelamin": RawField("3. O - PR1A", 0.85),
            "nik": RawField("PRIVATE", 1),
            "alamat": RawField("PRIVATE", 1),
        }
    )
    assert set(out) == set(CONTRACT_FIELDS[DocumentType.SIM])
    assert out["nomor_dokumen"].value == "00123456789012"
    assert out["jenis_kelamin"].value == "Laki-laki"
    assert out["tanggal_lahir"].value == "1999-05-17"


def test_ktm_preserves_alphanumeric_nim():
    out = adapt_ktm(
        {
            "nim": RawField(" ab 00123 ", 0.4),
            "nama": RawField("contoh", 0.8),
            "kampus": RawField("kampus sintetis", 0.8),
            "jurusan": RawField("SECRET", 1),
        }
    )
    assert set(out) == set(CONTRACT_FIELDS[DocumentType.KTM])
    assert out["nomor_dokumen"].value == "AB00123"
    assert out["nomor_dokumen"].confidence == 0.4


@pytest.mark.parametrize("adapter", [adapt_ktp, adapt_sim, adapt_ktm])
def test_empty_fields_are_omitted(adapter):
    assert adapter({}) == {}
