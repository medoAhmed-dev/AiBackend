import base64
import binascii
import logging

from fastapi import APIRouter, Depends, HTTPException

from core.auth import verify_token
from schemas.report_analysis import (
    MAX_BASE64_CHARS,
    MAX_FILE_BYTES,
    ReportAnalysisRequest,
    ReportAnalysisResponse,
)
from services import llm_client
from services import report_analysis as rules

logger = logging.getLogger("medical_chat.api")

router = APIRouter()


@router.post("/analyze-report", response_model=ReportAnalysisResponse)
def analyze_report(
    request: ReportAnalysisRequest, _patient_sub: str = Depends(verify_token)
) -> ReportAnalysisResponse:
    """Explains one lab report: what it tests, which results are outside
    their printed range, and how soon that is worth a doctor's attention.

    A file that cannot be read, or is not a report, says so in `status`. It
    never comes back as an empty report, which would read as "all normal".
    """
    file_bytes: bytes | None = None
    mime_type: str | None = None

    if request.file_base64:
        if len(request.file_base64) > MAX_BASE64_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"Report file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB",
            )
        try:
            file_bytes = base64.b64decode(request.file_base64, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(status_code=422, detail="file_base64 is not valid base64")

        mime_type = rules.sniff_mime_type(file_bytes)
        if mime_type is None:
            # Nothing the model could open. Saying so costs no request.
            return rules.unreadable_file(request.language)

    try:
        raw = llm_client.get_report_analysis(
            file_bytes=file_bytes,
            mime_type=mime_type,
            text=request.text or "",
            report_name=request.report_name or "",
            language=request.language,
        )
        return rules.enforce(raw, request.language)
    except llm_client.QuotaExhausted:
        logger.warning("Daily model quota spent on report analysis")
        raise HTTPException(
            status_code=503,
            detail="The AI assistant has reached its daily limit. Please try again tomorrow.",
        )
    except Exception:
        logger.exception("Report analysis failed for patient_id=%s", request.patient_id)
        raise HTTPException(
            status_code=502, detail="AI service returned an unexpected response"
        )
