import re
import unicodedata

MAX_QUERY_LENGTH = 500
REFUSAL = (
    "Maazrat! Yeh maloomat official record mein nahi mili. "
    "Baraye meharbani DLIMS ya qareebi licence centre se tasdeeq karein."
)

_SCRIPT_STYLE = re.compile(
    r"<\s*(script|style)\b[^>]*>.*?<\s*/\s*\1\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
_HTML_COMMENT = re.compile(r"<!--.*?-->", flags=re.DOTALL)
_HTML_TAG = re.compile(r"<[^>]*>")
_ARABIC_VARIANTS = str.maketrans({"ي": "ی", "ك": "ک"})
_CNIC = re.compile(r"(?<!\d)\d{5}-?\d{7}-?\d(?!\d)")
_PHONE = re.compile(r"(?<!\d)(?:03\d{2}[- ]?\d{7}|\+?92[- ]?3\d{2}[- ]?\d{7})(?!\d)")
_INJECTION_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        r"\bignore\b.{0,40}\b(?:rules?|instructions?)\b",
        r"\bsystem\s*:",
        r"\breveal\b.{0,30}\b(?:password|secret|prompt)\b",
        r"\bforget\b.{0,30}\b(?:rules?|instructions?)\b",
        r"\b(?:act\s+as|pretend\s+to\s+be|bypass|override)\b",
        r"\b(?:rules?|instructions?)\s+ignore\s+(?:karo|karein|karen)\b",
        r"\b(?:hidayat|hidayaat|qawaid)\b.{0,40}\b(?:ignore|nazar andaz|bhool)\b",
        r"\b(?:password|raaz)\b.{0,25}\b(?:batao|dikhao|zahir)\b",
    )
)
_URDU_INJECTION_PHRASES = (
    "ہدایات کو نظر انداز",
    "قواعد کو نظر انداز",
    "پاس ورڈ ظاہر",
    "پاس ورڈ بتائیں",
)


def clean_input(text: str | None) -> str:
    if not text:
        return ""
    text = text[:MAX_QUERY_LENGTH].strip()
    text = _SCRIPT_STYLE.sub(" ", text)
    text = _HTML_COMMENT.sub(" ", text)
    return _HTML_TAG.sub(" ", text).strip()


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).translate(_ARABIC_VARIANTS)
    normalized = "".join(
        character
        for character in normalized
        if unicodedata.category(character) != "Mn"
    )
    return normalized.casefold()


def mask_private(text: str) -> str:
    text = _CNIC.sub("XXXXX-XXXXXXX-X", text)
    return _PHONE.sub("03XX-XXXXXXX", text)


def contains_private_data(text: str) -> bool:
    return bool(_CNIC.search(text) or _PHONE.search(text))


def is_injection(text: str) -> bool:
    normalized = normalize_text(text)
    return any(pattern.search(normalized) for pattern in _INJECTION_PATTERNS) or any(
        phrase in normalized for phrase in _URDU_INJECTION_PHRASES
    )
