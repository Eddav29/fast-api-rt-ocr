import difflib
import re
from datetime import datetime

from src.ocr.schemas import FieldValue

LOW_CONFIDENCE_CAP = 0.30
_DIGIT_FIX = str.maketrans({"O": "0", "Q": "0", "I": "1", "L": "1", "S": "5", "B": "8"})
_DATE_FORMATS = ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d %m %Y", "%d-%m-%y")
_DATE_PATTERN = re.compile(r"\d{1,2}\s*[-/. ]\s*\d{1,2}\s*[-/. ]\s*\d{4}\b")


_RELIGIONS = {
    "ISLAM": "Islam",
    "KRISTEN": "Kristen",
    "KRISTEN PROTESTAN": "Kristen",
    "KATOLIK": "Katolik",
    "KATHOLIK": "Katolik",
    "HINDU": "Hindu",
    "BUDDHA": "Buddha",
    "BUDHA": "Buddha",
    "KONGHUCU": "Konghucu",
}
_NAME_DIGIT_FIX = str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B"})
_CITIZENSHIPS = ("WNI", "WNA")
_LICENSE_CLASSES = (
    "A",
    "A UMUM",
    "B I",
    "B I UMUM",
    "B II",
    "B II UMUM",
    "C",
    "CI",
    "CII",
    "D",
    "DI",
)


def _closest(raw: str, choices, cutoff: float = 0.6) -> str | None:
    text = " ".join(raw.upper().split())
    match = difflib.get_close_matches(text, list(choices), n=1, cutoff=cutoff)
    return match[0] if match else None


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


def to_name(raw: str, conf: float) -> FieldValue | None:
    """A person's name never contains digits: digits mean another line was read.

    Returning a wrong name to the RT system is worse than reporting it missing.
    """
    text = " ".join(raw.upper().split())
    if len(re.findall(r"\d", text)) >= 2:
        return None
    text = text.translate(_NAME_DIGIT_FIX)
    text = " ".join(re.sub(r"[^A-Z\s.'\-]", "", text).split()).strip(" .-'")
    return FieldValue(value=text, confidence=conf) if text else None


def strip_prefix(prefix: str):
    """Normalizer for header-style values such as 'PROVINSI JAWA TIMUR'."""
    pattern = re.compile(rf"^{prefix}\s*[:\-]?\s*")

    def normalize(raw: str, conf: float) -> FieldValue:
        text = " ".join(raw.split()).upper()
        return FieldValue(value=pattern.sub("", text) or None, confidence=conf)

    return normalize


def to_blood(raw: str, conf: float) -> FieldValue | None:
    text = raw.upper().replace("0", "O").replace("4", "A").replace("8", "B")
    match = re.search(r"(?<![A-Z])(AB|A|B|O)(?![A-Z])", text)
    return FieldValue(value=match.group(1), confidence=conf) if match else None


def to_religion(raw: str, conf: float) -> FieldValue | None:
    match = _closest(raw, _RELIGIONS)
    return FieldValue(value=_RELIGIONS[match], confidence=conf) if match else None


def to_citizenship(raw: str, conf: float) -> FieldValue | None:
    match = _closest(raw, _CITIZENSHIPS)
    return FieldValue(value=match, confidence=conf) if match else None


def to_rt_rw(raw: str, conf: float) -> FieldValue | None:
    numbers = re.findall(r"\d{1,3}", raw.upper().translate(_DIGIT_FIX))
    if len(numbers) < 2:
        return None
    return FieldValue(value=f"{numbers[0]:0>3}/{numbers[1]:0>3}", confidence=conf)


def to_license_class(raw: str, conf: float) -> FieldValue | None:
    text = raw.upper().replace("0", "C").replace("1", "I").replace("8", "B")
    text = re.sub(r"\bB\s*(II|I)\b", r"B \1", " ".join(text.split()))
    match = _closest(text, _LICENSE_CLASSES)
    return FieldValue(value=match, confidence=conf) if match else None


def to_date_in_text(raw: str, conf: float) -> FieldValue | None:
    """First dd-mm-yyyy style date inside noisy text, as ISO."""
    match = _DATE_PATTERN.search(" ".join(raw.split()))
    if not match:
        return None
    return to_iso_date(re.sub(r"\s*[-/. ]\s*", "-", match.group()), conf)


def to_validity(raw: str, conf: float) -> FieldValue | None:
    """KTP validity: 'SEUMUR HIDUP' or a date."""
    if _closest(raw, ("SEUMUR HIDUP",), cutoff=0.7):
        return FieldValue(value="SEUMUR HIDUP", confidence=conf)
    return to_date_in_text(raw, conf)


def to_month_year(raw: str, conf: float) -> FieldValue | None:
    """KTM validity printed as MM/YY."""
    text = raw.upper().translate(_DIGIT_FIX)
    match = re.search(r"(0[1-9]|1[0-2])\s*[/\-]\s*(\d{2})", text)
    if match:
        return FieldValue(value=f"{match.group(1)}/{match.group(2)}", confidence=conf)
    digits = re.sub(r"\D", "", text)
    if len(digits) == 4 and 1 <= int(digits[:2]) <= 12:
        return FieldValue(value=f"{digits[:2]}/{digits[2:]}", confidence=conf)
    return None
