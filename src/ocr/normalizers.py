import re
from datetime import datetime

from src.ocr.schemas import FieldValue

LOW_CONFIDENCE_CAP = 0.30
_DIGIT_FIX = str.maketrans({"O": "0", "Q": "0", "I": "1", "L": "1", "S": "5", "B": "8"})
_DATE_FORMATS = ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d %m %Y", "%d-%m-%y")
_DATE_PATTERN = re.compile(r"\d{1,2}\s*[-/. ]\s*\d{1,2}\s*[-/. ]\s*\d{4}\b")


def digits_only(raw: str) -> str:
    return re.sub(r"[^0-9]", "", raw.upper().translate(_DIGIT_FIX))


def to_nik(raw: str, conf: float) -> FieldValue:
    value = digits_only(raw)
    return FieldValue(
        value=value or None,
        confidence=conf if len(value) == 16 else min(conf, LOW_CONFIDENCE_CAP),
    )


def to_iso_date(raw: str, conf: float) -> FieldValue | None:
    for fmt in _DATE_FORMATS:
        try:
            value = datetime.strptime(raw.strip(), fmt).date().isoformat()
            return FieldValue(value=value, confidence=conf)
        except ValueError:
            continue
    return None


def to_gender(raw: str, conf: float) -> FieldValue | None:
    text = re.sub(r"[-\s]+", " ", raw.upper().strip())
    if text in {"L", "LAKI LAKI", "LAKI", "PRIA"}:
        return FieldValue(value="Laki-laki", confidence=conf)
    if text in {"P", "PEREMPUAN", "WANITA"}:
        return FieldValue(value="Perempuan", confidence=conf)
    return None


def to_marital(raw: str, conf: float) -> FieldValue | None:
    text = " ".join(raw.upper().split())
    mapping = {
        "BELUM KAWIN": "Belum Kawin",
        "KAWIN": "Kawin",
        "CERAI HIDUP": "Cerai Hidup",
        "CERAI MATI": "Cerai Mati",
    }
    return FieldValue(value=mapping[text], confidence=conf) if text in mapping else None


def split_ttl(raw: str) -> tuple[str, str]:
    text = " ".join(raw.split())
    match = _DATE_PATTERN.search(text)
    if match:
        date = re.sub(r"\s*[-/. ]\s*", "-", match.group())
        return text[: match.start()].strip(" ,:-"), date
    place, sep, date = text.rpartition(",")
    return (place.strip(), date.strip()) if sep else (text, "")


def to_plain(raw: str, conf: float) -> FieldValue:
    return FieldValue(value=" ".join(raw.split()).upper() or None, confidence=conf)
