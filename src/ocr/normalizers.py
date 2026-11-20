import difflib
import json
import re
from datetime import datetime
from functools import lru_cache

from src.config import PROJECT_ROOT
from src.ocr.schemas import FieldValue

LOW_CONFIDENCE_CAP = 0.30
_DIGIT_FIX = str.maketrans({"O": "0", "Q": "0", "I": "1", "L": "1", "S": "5", "B": "8"})
_DATE_DIGIT_FIX = str.maketrans(
    {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "S": "5", "B": "8"}
)
_DATE_FORMATS = ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d %m %Y", "%d-%m-%y")
_DATE_PATTERN = re.compile(
    r"(?<![A-Z0-9])[0-9OQDILSB]{1,2}\s*[-/. ]\s*[0-9OQDILSB]{1,2}"
    r"\s*[-/. ]\s*[0-9OQDILSB]{2,4}(?![A-Z0-9])"
)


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
_ISSUER_ALIASES = {
    "POLDA ACEH": ("ACEH",),
    "POLDA SUMATERA UTARA": ("SUMUT",),
    "POLDA SUMATERA BARAT": ("SUMBAR",),
    "POLDA KEPULAUAN RIAU": ("KEPRI",),
    "POLDA SUMATERA SELATAN": ("SUMSEL",),
    "POLDA KEPULAUAN BANGKA BELITUNG": ("BABEL",),
    "POLDA METRO JAYA": ("METRO JAYA", "PMJ"),
    "POLDA JAWA BARAT": ("JABAR",),
    "POLDA JAWA TENGAH": ("JATENG",),
    "POLDA DAERAH ISTIMEWA YOGYAKARTA": ("DIY",),
    "POLDA JAWA TIMUR": ("JATIM",),
    "POLDA NUSA TENGGARA BARAT": ("NTB",),
    "POLDA NUSA TENGGARA TIMUR": ("NTT",),
    "POLDA KALIMANTAN BARAT": ("KALBAR",),
    "POLDA KALIMANTAN TENGAH": ("KALTENG",),
    "POLDA KALIMANTAN SELATAN": ("KALSEL",),
    "POLDA KALIMANTAN TIMUR": ("KALTIM",),
    "POLDA KALIMANTAN UTARA": ("KALTARA",),
    "POLDA SULAWESI UTARA": ("SULUT",),
    "POLDA SULAWESI TENGAH": ("SULTENG",),
    "POLDA SULAWESI BARAT": ("SULBAR",),
    "POLDA SULAWESI SELATAN": ("SULSEL",),
    "POLDA SULAWESI TENGGARA": ("SULTRA",),
    "POLDA MALUKU UTARA": ("MALUT",),
    "POLDA PAPUA BARAT": ("PABAR",),
}


@lru_cache(maxsize=1)
def _sim_references() -> dict:
    path = PROJECT_ROOT / "dataset" / "ocr_reference_data.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    references = data["sim"]
    if not isinstance(references, dict):
        raise ValueError("Invalid SIM OCR reference data")
    return references


@lru_cache(maxsize=1)
def _ktp_area_tokens() -> tuple[str, ...]:
    path = PROJECT_ROOT / "dataset" / "ocr_reference_data.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    values = data["ktp"].get("area_tokens")
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError("Invalid KTP area reference data")
    return tuple(values)


def _reference_values(key: str) -> tuple[str, ...]:
    values = _sim_references().get(key)
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError(f"Invalid SIM OCR reference list: {key}")
    return tuple(values)


def _match_key(raw: str) -> str:
    return re.sub(r"[^A-Z0-9+\-]", "", raw.upper().replace("0", "O").replace("1", "I"))


def _license_key(raw: str) -> str:
    text = raw.upper().replace("0", "C").replace("1", "I").replace("8", "B")
    return re.sub(r"[^A-Z0-9]", "", text)


def _reference_match(
    raw: str,
    aliases: dict[str, str],
    *,
    key=_match_key,
    cutoff: float = 0.80,
    margin: float = 0.08,
) -> tuple[str, float] | None:
    value = key(raw)
    if not value:
        return None

    exact_matches: dict[str, set[str]] = {}
    for alias, canonical in aliases.items():
        alias_key = key(alias)
        if alias_key:
            exact_matches.setdefault(alias_key, set()).add(canonical)
    if value in exact_matches:
        exact = exact_matches[value]
        return (next(iter(exact)), 1.0) if len(exact) == 1 else None

    scores: dict[str, float] = {}
    for alias, canonical in aliases.items():
        alias_key = key(alias)
        if alias_key:
            scores[canonical] = max(
                scores.get(canonical, 0.0), difflib.SequenceMatcher(None, value, alias_key).ratio()
            )

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not ranked or ranked[0][1] < cutoff:
        return None
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < margin:
        return None
    return ranked[0]


def _closest(raw: str, choices, cutoff: float = 0.6) -> str | None:
    text = " ".join(raw.upper().split())
    match = difflib.get_close_matches(text, list(choices), n=1, cutoff=cutoff)
    return match[0] if match else None


def digits_only(raw: str) -> str:
    return re.sub(r"[^0-9]", "", raw.upper().translate(_DIGIT_FIX))


def to_nik(raw: str, conf: float) -> FieldValue | None:
    value = digits_only(raw)
    if len(value) != 16:
        return None
    return FieldValue(value=value, confidence=conf)


def to_iso_date(raw: str, conf: float) -> FieldValue | None:
    raw = raw.strip().upper().translate(_DATE_DIGIT_FIX)
    for fmt in _DATE_FORMATS:
        try:
            value = datetime.strptime(raw, fmt).date().isoformat()
            return FieldValue(value=value, confidence=conf)
        except ValueError:
            continue
    return None


def to_gender(raw: str, conf: float) -> FieldValue | None:
    aliases = {
        value: "Laki-laki" if value == "LAKI-LAKI" else "Perempuan"
        for value in _reference_values("jenis_kelamin")
    }
    aliases.update(
        {
            "L": "Laki-laki",
            "LAKI": "Laki-laki",
            "PRIA": "Laki-laki",
            "P": "Perempuan",
            "WANITA": "Perempuan",
        }
    )
    match = _reference_match(raw, aliases)
    if not match:
        return None
    value, score = match
    return FieldValue(value=value, confidence=min(conf, score))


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


def to_address(raw: str, conf: float) -> FieldValue:
    text = re.sub(r"^ALAMAT\s*[:.\-]?\s*", "", raw.strip(), flags=re.IGNORECASE)
    return to_plain(text, conf)


def to_campus(raw: str, conf: float) -> FieldValue:
    canonical = "POLITEKNIK NEGERI MALANG"
    aliases = {
        canonical: canonical,
        "POLINEMA": canonical,
        "POLITEKNIK MALANG": canonical,
        "POLTEK MALANG": canonical,
        "POLTEKKA": canonical,
    }
    match = _reference_match(raw, aliases, cutoff=0.55, margin=0.08)
    if match:
        value, score = match
        return FieldValue(value=value, confidence=min(conf, score))
    return to_plain(raw, conf)


def to_area(raw: str, conf: float) -> FieldValue:
    text = " ".join(raw.upper().split())
    text = re.sub(r"^(?:KEL(?:URAHAN)?(?:\s*/\s*DESA)?|DESA)\s*[:.\-]?\s*", "", text)
    candidates = tuple(token.upper() for token in _ktp_area_tokens())

    def correct_token(match: re.Match[str]) -> str:
        token = match.group()
        if token in candidates or len(token) < 6:
            return token
        ranked = sorted(
            (
                (candidate, difflib.SequenceMatcher(None, token, candidate).ratio())
                for candidate in candidates
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        if not ranked or ranked[0][1] < 0.86:
            return token
        if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < 0.10:
            return token
        return ranked[0][0]

    value = re.sub(r"[A-Z]+", correct_token, text)
    return FieldValue(value=value or None, confidence=conf)


def to_name(raw: str, conf: float) -> FieldValue | None:
    """Reject dates and numeric runs, but repair isolated OCR digit confusions."""
    text = " ".join(raw.upper().split())
    if _DATE_PATTERN.search(text) or re.search(r"\d{2,}", text):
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
    match = re.search(r"(?<![A-Z0-9])(AB|A|B|O)\s*([+-]?)(?![A-Z0-9])", text)
    if not match:
        return None
    token = f"{match.group(1)}{match.group(2)}"
    choices = {value: value for value in _reference_values("golongan_darah")}
    result = _reference_match(token, choices, cutoff=0.88, margin=0.10)
    if not result:
        return None
    value, score = result
    return FieldValue(value=value, confidence=min(conf, score))


def to_religion(raw: str, conf: float) -> FieldValue | None:
    match = _closest(raw, _RELIGIONS)
    return FieldValue(value=_RELIGIONS[match], confidence=conf) if match else None


def to_citizenship(raw: str, conf: float) -> FieldValue | None:
    match = _closest(raw, _CITIZENSHIPS)
    return FieldValue(value=match, confidence=conf) if match else None


def to_rt_rw(raw: str, conf: float) -> FieldValue | None:
    text = raw.upper().translate(_DIGIT_FIX)
    labeled = re.search(r"\bRT\s*[:.\-]?\s*(\d{1,3})\D{0,8}\bRW\s*[:.\-]?\s*(\d{1,3})\b", text)
    numbers = list(labeled.groups()) if labeled else re.findall(r"\d{1,3}", text)
    if len(numbers) < 2:
        return None
    return FieldValue(value=f"{numbers[0]:0>3}/{numbers[1]:0>3}", confidence=conf)


def to_license_class(raw: str, conf: float) -> FieldValue | None:
    choices = {}
    for value in _reference_values("golongan_sim"):
        key = _license_key(value)
        display = {"BI": "B I", "BIUMUM": "B I UMUM", "BII": "B II", "BIIUMUM": "B II UMUM"}.get(
            key, value
        )
        choices[value] = display
    match = _reference_match(raw, choices, key=_license_key)
    if not match:
        return None
    value, score = match
    return FieldValue(value=value, confidence=min(conf, score))


def to_issuer(raw: str, conf: float) -> FieldValue | None:
    official = _reference_values("diterbitkan_oleh_polda")
    aliases = {value: value for value in official}
    for value in official:
        short_name = value.removeprefix("POLDA ")
        aliases[short_name] = short_name
        for alias in _ISSUER_ALIASES.get(value, ()):
            aliases[alias] = alias
            aliases[f"POLDA {alias}"] = alias
    match = _reference_match(raw, aliases, cutoff=0.78, margin=0.08)
    if not match:
        return None
    value, score = match
    return FieldValue(value=value, confidence=min(conf, score))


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
