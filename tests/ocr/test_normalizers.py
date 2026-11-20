import pytest

from src.ocr import normalizers as n


def test_nik_invalid_length_keeps_value_and_caps_confidence():
    assert n.to_nik("O123", 0.9).value == "0123"
    assert n.to_nik("O123", 0.9).confidence == 0.3
    assert n.to_nik("123", 0.1).confidence == 0.1


@pytest.mark.parametrize("raw", ["17-05-1999", "17/05/1999", "17 05 1999", "1999-05-17"])
def test_date_formats(raw):
    assert n.to_iso_date(raw, 0.8).value == "1999-05-17"


def test_invalid_date_is_missing():
    assert n.to_iso_date("31-02-2000", 0.9) is None


@pytest.mark.parametrize(
    "raw,expected", [("PRIA", "Laki-laki"), ("P", "Perempuan"), ("LAKI-LAKI", "Laki-laki")]
)
def test_gender(raw, expected):
    assert n.to_gender(raw, 0.8).value == expected


def test_marital_and_split_ttl():
    assert n.to_marital("cerai   hidup", 0.8).value == "Cerai Hidup"
    assert n.to_marital("unknown", 0.8) is None
    assert n.split_ttl("MALANG 17.05.1999") == ("MALANG", "17-05-1999")
    assert n.split_ttl("MALANG") == ("MALANG", "")
