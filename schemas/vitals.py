from typing import Literal, Optional

from pydantic import BaseModel, Field


class VitalSigns(BaseModel):
    """A summary of what the patient's recent readings show.

    A summary rather than the rows themselves: the useful facts are the
    latest value and whether it is drifting, and sending three hundred
    measurements would cost more and say less.

    Everything is optional. A patient with no device and no recorded
    readings gets exactly the guidance they got before — the vitals only
    ever add context.
    """

    heart_rate_latest: Optional[int] = Field(None, ge=20, le=250)
    heart_rate_average: Optional[int] = Field(None, ge=20, le=250)
    blood_oxygen_latest: Optional[float] = Field(None, ge=50, le=100)
    blood_oxygen_lowest: Optional[float] = Field(None, ge=50, le=100)
    temperature_latest: Optional[float] = Field(None, ge=30, le=45)
    systolic_latest: Optional[int] = Field(None, ge=50, le=260)
    diastolic_latest: Optional[int] = Field(None, ge=30, le=180)
    steps_daily_average: Optional[int] = Field(None, ge=0, le=200000)

    # How much there is to go on. Two readings from one afternoon do not
    # support the word "trend", and the model is told so rather than left
    # to guess at it.
    readings_count: int = Field(0, ge=0)
    days_covered: int = Field(0, ge=0)
    source: Optional[Literal["watch", "manual", "device", "mixed"]] = None

    def is_empty(self) -> bool:
        return self.readings_count == 0 or not any(
            value is not None
            for value in (
                self.heart_rate_latest,
                self.heart_rate_average,
                self.blood_oxygen_latest,
                self.blood_oxygen_lowest,
                self.temperature_latest,
                self.systolic_latest,
                self.steps_daily_average,
            )
        )

    @property
    def is_thin(self) -> bool:
        """Too little to describe a direction of travel."""
        return self.readings_count < 3 or self.days_covered < 2


class HealthInsightRequest(BaseModel):
    patient_id: str
    vitals: VitalSigns
    # Taken into account where it matters: a resting heart rate of 105 reads
    # differently for someone on medication for it.
    chronic_conditions: Optional[str] = Field(None, max_length=500)
    current_medications: Optional[str] = Field(None, max_length=500)


class HealthInsightResponse(BaseModel):
    insight: str
    # What the reading suggests, which the app uses to colour the card:
    # nothing to act on, worth watching, or worth asking a doctor about.
    level: Literal["normal", "watch", "attention"]
    # Which measurements the sentence was actually built from, so the app
    # can show its working rather than asking to be believed.
    based_on: list[str] = Field(default_factory=list)
    # True when there is too little recorded to say anything useful. The
    # app shows a prompt to record more instead of a hollow reassurance.
    needs_more_data: bool = False


_LABELS = {
    "en": {
        "header": "Recent measurements for this patient:",
        "heart_rate_latest": "Most recent heart rate",
        "heart_rate_average": "Average heart rate",
        "blood_oxygen_latest": "Most recent blood oxygen",
        "blood_oxygen_lowest": "Lowest blood oxygen",
        "temperature_latest": "Most recent temperature",
        "blood_pressure": "Most recent blood pressure",
        "steps_daily_average": "Average daily steps",
        "coverage": "Based on {readings} reading(s) over {days} day(s)",
        "thin": (
            "This is too little to describe a trend. Do not say a value is "
            "rising or falling."
        ),
        "bpm": "bpm",
        "percent": "%",
        "celsius": "°C",
    },
    "ar": {
        "header": "قياسات حديثة لهذا المريض:",
        "heart_rate_latest": "آخر قياس لنبض القلب",
        "heart_rate_average": "متوسط نبض القلب",
        "blood_oxygen_latest": "آخر قياس لأكسجين الدم",
        "blood_oxygen_lowest": "أقل قياس لأكسجين الدم",
        "temperature_latest": "آخر قياس لدرجة الحرارة",
        "blood_pressure": "آخر قياس لضغط الدم",
        "steps_daily_average": "متوسط الخطوات اليومية",
        "coverage": "بناءً على {readings} قياس خلال {days} يوم",
        "thin": (
            "هذا أقل من أن يصف اتجاهاً. لا تقل إن قيمة ترتفع أو تنخفض."
        ),
        "bpm": "نبضة/دقيقة",
        "percent": "%",
        "celsius": "°م",
    },
}


def render(vitals: Optional[VitalSigns], language: str = "en") -> str:
    """The readings as text for the model, or an empty string when there is
    nothing recorded."""
    if vitals is None or vitals.is_empty():
        return ""

    labels = _LABELS.get(language, _LABELS["en"])
    lines = [labels["header"]]

    def add(key: str, value, unit: str = ""):
        if value is not None:
            suffix = f" {unit}" if unit else ""
            lines.append(f"- {labels[key]}: {value}{suffix}")

    add("heart_rate_latest", vitals.heart_rate_latest, labels["bpm"])
    add("heart_rate_average", vitals.heart_rate_average, labels["bpm"])
    add("blood_oxygen_latest", vitals.blood_oxygen_latest, labels["percent"])
    add("blood_oxygen_lowest", vitals.blood_oxygen_lowest, labels["percent"])
    add("temperature_latest", vitals.temperature_latest, labels["celsius"])
    if vitals.systolic_latest and vitals.diastolic_latest:
        lines.append(
            f"- {labels['blood_pressure']}: "
            f"{vitals.systolic_latest}/{vitals.diastolic_latest}"
        )
    add("steps_daily_average", vitals.steps_daily_average)

    lines.append(
        "- "
        + labels["coverage"].format(
            readings=vitals.readings_count, days=vitals.days_covered
        )
    )
    if vitals.is_thin:
        lines.append(f"- {labels['thin']}")

    return "\n".join(lines)
