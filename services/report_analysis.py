"""The rules a report analysis must obey, enforced in code.

The prompt states each of these too. Enforcing them here means they hold
when the model has a bad day, which is the same principle as the chat
safety layer.
"""

import re

from schemas.report_analysis import ReportAnalysisResponse, ReportValue

DISCLAIMER = {
    "en": (
        "This explains your report; it is not a diagnosis. "
        "Please go over the results with your doctor."
    ),
    "ar": "هذا شرح لتقريرك وليس تشخيصًا. يرجى مراجعة النتائج مع طبيبك.",
}

_UNREADABLE_FILE = {
    "en": (
        "This file could not be opened as a PDF or a photo, so it has not "
        "been analysed. Please upload the original PDF or a clear photo of "
        "the report."
    ),
    "ar": (
        "تعذّر فتح هذا الملف كملف PDF أو صورة، لذلك لم يتم تحليله. يرجى رفع "
        "ملف PDF الأصلي أو صورة واضحة للتقرير."
    ),
}

_FLAGS = {"low", "normal", "high", "unknown"}
_URGENCIES = {"green", "yellow", "red"}
_STATUSES = {"ok", "unreadable", "not_a_report"}


def sniff_mime_type(data: bytes) -> str | None:
    """The file's real type, from its first bytes, or None if it is not one
    the model can read.

    Not taken from the caller: the app labels a .jpg upload "image/jpg",
    which is not a real type, and a file's name says nothing reliable about
    its contents anyway.
    """
    if b"%PDF-" in data[:1024]:  # the PDF spec allows leading bytes
        return "application/pdf"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[4:8] == b"ftyp" and data[8:12] in (b"heic", b"heix", b"mif1", b"msf1", b"heif"):
        return "image/heic"
    return None


def unreadable_file(language: str) -> ReportAnalysisResponse:
    """Said by the code, without calling the model, when the bytes are not a
    PDF or an image at all."""
    return ReportAnalysisResponse(
        status="unreadable",
        summary=_UNREADABLE_FILE.get(language, _UNREADABLE_FILE["en"]),
        values=[],
        urgency=None,
        disclaimer=DISCLAIMER.get(language, DISCLAIMER["en"]),
    )


# Arabic-Indic digits and the Arabic decimal mark, as some labs print them.
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")

# A thousands comma ("4,000") is accepted; any other comma is ambiguous
# ("4,5" is 4.5 in some labs), so it fails to match and nothing is compared.
_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_BETWEEN = re.compile(rf"({_NUMBER})\s*(?:-|–|—|to)\s*({_NUMBER})", re.IGNORECASE)
_LIMIT = re.compile(rf"(<=|>=|<|>|≤|≥)\s*({_NUMBER})")


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def flag_from_range(value: str, printed_range: str) -> str | None:
    """Low, normal or high by comparing the numbers, or None when either
    side is not a plain number.

    The model's own flag cannot be the last word: calling a low haemoglobin
    "normal" is exactly the failure this endpoint must not have, and the
    numbers to catch it are right there. Only unambiguous forms are compared
    ("12.0 - 15.5", "< 200"). A range that is split by sex or age, or that
    carries any other text, is left to the model.
    """
    value = value.translate(_ARABIC_DIGITS).strip()
    printed_range = printed_range.translate(_ARABIC_DIGITS).strip().strip("()[]").strip()
    if not re.fullmatch(_NUMBER, value):
        return None
    result = _number(value)

    between = _BETWEEN.fullmatch(printed_range)
    if between:
        low, high = _number(between[1]), _number(between[2])
        if low > high:
            return None
        return "low" if result < low else "high" if result > high else "normal"

    limit = _LIMIT.fullmatch(printed_range)
    if limit:
        sign, bound = limit[1], _number(limit[2])
        if sign == "<":
            return "normal" if result < bound else "high"
        if sign in ("<=", "≤"):
            return "normal" if result <= bound else "high"
        if sign == ">":
            return "normal" if result > bound else "low"
        return "normal" if result >= bound else "low"

    return None


def _clean_value(raw: dict) -> ReportValue | None:
    name = str(raw.get("name") or "").strip()
    value = raw.get("value")
    if not name or value is None or str(value).strip() == "":
        return None

    printed_range = str(raw.get("range") or "").strip()
    flag = str(raw.get("flag") or "").strip().lower()
    if flag not in _FLAGS:
        flag = "unknown"
    # A judgement against a range the report does not print has nothing to
    # stand on. "normal" without a range is exactly the default this
    # endpoint must never fall into.
    if not printed_range:
        flag = "unknown"
    else:
        flag = flag_from_range(str(value), printed_range) or flag

    return ReportValue(
        name=name,
        value=str(value).strip(),
        unit=str(raw.get("unit") or "").strip(),
        range=printed_range,
        flag=flag,
    )


def enforce(raw: dict, language: str) -> ReportAnalysisResponse:
    """Builds the response from the model's answer, applying the rules."""
    disclaimer = DISCLAIMER.get(language, DISCLAIMER["en"])
    status = str(raw.get("status") or "").strip().lower()
    summary = str(raw.get("summary") or "").strip()

    # An answer that does not say what it read is not an analysis. Treat it
    # as unread rather than letting values through on an unknown footing.
    if status not in _STATUSES:
        status = "unreadable"

    if status != "ok":
        # Values and an urgency on an unread report would be invented.
        return ReportAnalysisResponse(
            status=status,
            summary=summary or _UNREADABLE_FILE.get(language, _UNREADABLE_FILE["en"]),
            values=[],
            urgency=None,
            disclaimer=disclaimer,
        )

    values = [
        v
        for v in (_clean_value(item) for item in raw.get("values") or [] if isinstance(item, dict))
        if v is not None
    ]

    urgency = str(raw.get("urgency") or "").strip().lower()
    if urgency not in _URGENCIES:
        # The model read the report but gave no urgency. Yellow, "worth
        # discussing", is the honest default; green would be a claim.
        urgency = "yellow"

    # Green has to be earned: at least one result shown to be in range, and
    # none outside it. Without that, "nothing urgent" would rest on nothing.
    # This is a floor of yellow, not an alarm, and it never lowers urgency.
    flags = [v.flag for v in values]
    if urgency == "green" and ("normal" not in flags or "low" in flags or "high" in flags):
        urgency = "yellow"

    if not summary:
        raise ValueError("The model read the report but wrote no summary")

    return ReportAnalysisResponse(
        status="ok",
        summary=summary,
        values=values,
        urgency=urgency,
        disclaimer=disclaimer,
    )
