import logging

from fastapi import APIRouter, Depends, HTTPException

from core.auth import verify_token
from schemas import vitals as vitals_schema
from schemas.vitals import HealthInsightRequest, HealthInsightResponse
from services import llm_client, safety

logger = logging.getLogger("medical_chat.api")

router = APIRouter()


@router.post("/health-insight", response_model=HealthInsightResponse)
def health_insight(
    request: HealthInsightRequest, _patient_sub: str = Depends(verify_token)
) -> HealthInsightResponse:
    """One short observation about the patient's own recorded measurements.

    Deliberately refuses to say anything when there is nothing to say. A
    card that always produces a confident sentence teaches people to ignore
    it, and a sentence invented from no data is worse than an empty card.
    """
    if request.vitals.is_empty():
        return HealthInsightResponse(
            insight="",
            level="normal",
            based_on=[],
            needs_more_data=True,
        )

    language = safety.detect_language(
        f"{request.chronic_conditions or ''} {request.current_medications or ''}"
    )

    context_parts = []
    if request.chronic_conditions:
        context_parts.append(f"Known conditions: {request.chronic_conditions}")
    if request.current_medications:
        context_parts.append(f"Current medication: {request.current_medications}")

    try:
        raw = llm_client.get_health_insight(
            vitals_schema.render(request.vitals, language),
            context="\n".join(context_parts),
            language=language,
        )
        response = HealthInsightResponse(**raw)
    except llm_client.QuotaExhausted:
        logger.warning("Daily model quota spent on health insight")
        raise HTTPException(
            status_code=503,
            detail="The AI assistant has reached its daily limit. Please try again tomorrow.",
        )
    except Exception:
        logger.exception("Health insight failed for patient_id=%s", request.patient_id)
        raise HTTPException(
            status_code=502, detail="AI service returned an unexpected response"
        )

    # Too few readings to describe a direction of travel, whatever the model
    # decided. This is the rule the prompt states; enforcing it here means it
    # holds even on a bad day.
    if request.vitals.is_thin:
        response.needs_more_data = True

    # The card must never name a measurement that was not recorded. Trim
    # anything the model listed that is not actually present.
    recorded = _recorded_measurements(request.vitals)
    response.based_on = [
        item
        for item in response.based_on
        if any(word in item.lower() for word in recorded)
    ]

    return response


def _recorded_measurements(v) -> set[str]:
    """Words that may legitimately appear in `based_on`, from what was
    actually sent."""
    present: set[str] = set()
    if v.heart_rate_latest is not None or v.heart_rate_average is not None:
        present.update({"heart", "pulse", "نبض", "قلب"})
    if v.blood_oxygen_latest is not None or v.blood_oxygen_lowest is not None:
        present.update({"oxygen", "spo2", "أكسجين"})
    if v.temperature_latest is not None:
        present.update({"temperature", "حرارة"})
    if v.systolic_latest is not None and v.diastolic_latest is not None:
        present.update({"pressure", "ضغط"})
    if v.steps_daily_average is not None:
        present.update({"step", "activity", "خطوات", "نشاط"})
    return present
