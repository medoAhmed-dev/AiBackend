from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

# Gemini reads PDFs and these image formats natively. HEIC is what an iPhone
# camera produces, and a photo of a printed report is the common case.
MAX_FILE_BYTES = 10 * 1024 * 1024

# What MAX_FILE_BYTES becomes once base64-encoded. Checked before decoding so
# an oversized upload is refused without being decoded first.
MAX_BASE64_CHARS = -(-MAX_FILE_BYTES // 3) * 4

Flag = Literal["low", "normal", "high", "unknown"]
Urgency = Literal["green", "yellow", "red"]

# "ok" is the only status under which the response carries values or an
# urgency. The other two exist so that a blurred photo or a selfie is
# reported as what it is, rather than coming back as an empty report that
# reads as "nothing wrong".
Status = Literal["ok", "unreadable", "not_a_report"]


class ReportAnalysisRequest(BaseModel):
    patient_id: str
    # The report file, base64-encoded. The caller downloads it from the
    # private lab-reports bucket with the patient's own session: this service
    # holds no storage credentials and reads nothing itself. The file type is
    # worked out from the bytes, so no MIME type is needed.
    file_base64: Optional[str] = None
    # A typed report, or a doctor's notes on it. Either this or the file
    # must be present; both together is fine.
    text: Optional[str] = Field(None, max_length=8000)
    # What the patient called it ("CBC December"). Context only.
    report_name: Optional[str] = Field(None, max_length=200)
    # Decided by the app from its own language setting. A report's text says
    # nothing about which language its reader wants the explanation in.
    language: Literal["en", "ar"] = "en"

    @model_validator(mode="after")
    def _has_something_to_read(self) -> "ReportAnalysisRequest":
        if not self.file_base64 and not (self.text and self.text.strip()):
            raise ValueError("Send the report file, its text, or both.")
        return self


class ReportValue(BaseModel):
    name: str
    value: str
    unit: str = ""
    # As printed on the report, never filled in from general knowledge:
    # reference ranges differ between labs.
    range: str = ""
    flag: Flag = "unknown"


class ReportAnalysisResponse(BaseModel):
    status: Status
    summary: str
    values: list[ReportValue] = Field(default_factory=list)
    # None whenever status is not "ok": an unread report has no urgency,
    # and green would claim it had been read and found fine.
    urgency: Optional[Urgency] = None
    disclaimer: str
