import pytest

from src.ocr import normalizers as n


def test_nik_requires_sixteen_digits():
    assert n.to_nik("O123", 0.9) is None
    assert n.to_nik("3573O12345678901", 0.9).value == "3573012345678901"


@pytest.mark.parametrize("raw", ["17-05-1999", "17/05/1999", "17 05 1999", "1999-05-17"])
def test_date_formats(raw):
    assert n.to_iso_date(raw, 0.8).value == "1999-05-17"


def test_date_ocr_character_corrections():
    assert n.to_iso_date("23-O6-I988", 0.8).value == "1988-06-23"
    assert n.to_date_in_text("LAHIR 23/O6/I988", 0.8).value == "1988-06-23"


def test_invalid_date_is_missing():
    assert n.to_iso_date("31-02-2000", 0.9) is None


@pytest.mark.parametrize(
    "raw,expected", [("PRIA", "Laki-laki"), ("P", "Perempuan"), ("LAKI-LAKI", "Laki-laki")]
)
def test_gender(raw, expected):
    assert n.to_gender(raw, 0.8).value == expected


def test_name_rejects_other_lines_and_strips_noise():
    assert n.to_name("  budi   s.  santoso ", 0.8).value == "BUDI S. SANTOSO"
    assert n.to_name("BUD1 5ANTOSO", 0.8).value == "BUDI SANTOSO"
    assert n.to_name("KOTA CONTOH 23-06-1999", 0.8) is None
    assert n.to_name("LAMONGAN 23-06-1089", 0.8) is None
    assert n.to_name("12", 0.8) is None
    assert n.to_name("", 0.8) is None


def test_extended_normalizers():
    assert n.to_blood("AB", 0.8).value == "AB"
    assert n.to_blood("4", 0.8).value == "A"
    assert n.to_blood("O-", 0.8).value == "O-"
    assert n.to_blood("-", 0.8) is None
    assert n.to_religion("KATHOLIK", 0.8).value == "Katolik"
    assert n.to_religion("ZZZZ", 0.8) is None
    assert n.to_citizenship("WNI", 0.8).value == "WNI"
    assert n.to_rt_rw("RT 001 RW 002", 0.8).value == "001/002"
    assert n.to_rt_rw("RT: OOI / RW: OO2", 0.8).value == "001/002"
    assert n.to_rt_rw("001", 0.8) is None
    assert n.to_license_class("B II UMUM", 0.8).value == "B II UMUM"
    assert n.to_license_class("BII", 0.8).value == "B II"
    assert n.to_license_class("B1 UMUM", 0.8).value == "B I UMUM"
    assert n.to_issuer("JAT1M", 0.8).value == "JATIM"
    assert n.to_issuer("POLDA JAWA TIMUR", 0.8).value == "POLDA JAWA TIMUR"
    assert n.to_issuer("POLRES CONTOH", 0.8) is None
    assert n.to_date_in_text("BERLAKU 17-05-2030", 0.8).value == "2030-05-17"
    assert n.to_date_in_text("tanpa tanggal", 0.8) is None
    assert n.to_validity("SEUMUR HIDUP", 0.8).value == "SEUMUR HIDUP"
    assert n.to_validity("17-05-2030", 0.8).value == "2030-05-17"
    assert n.to_month_year("08-27", 0.8).value == "08/27"
    assert n.to_month_year("1327", 0.8) is None
    assert n.to_area("KEL/DESA SUKABUML", 0.8).value == "SUKABUMI"
    assert n.to_area("KEL. SUKA MAJU", 0.8).value == "SUKA MAJU"
    assert n.to_address("ALAMAT: JL. CONTOH 1", 0.8).value == "JL. CONTOH 1"
    assert n.strip_prefix("PROVINSI")("provinsi jawa timur", 0.8).value == "JAWA TIMUR"


def test_marital_and_split_ttl():
    assert n.to_marital("cerai   hidup", 0.8).value == "Cerai Hidup"
    assert n.to_marital("unknown", 0.8) is None
    assert n.split_ttl("MALANG 17.05.1999") == ("MALANG", "17-05-1999")
    assert n.split_ttl("MALANG") == ("MALANG", "")
