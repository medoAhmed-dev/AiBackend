from typing import Optional

from pydantic import BaseModel, Field


class MedicalProfile(BaseModel):
    """What the app knows about the patient's standing medical situation.

    Passed in by the caller rather than read from the database, like age and
    sex on the symptom checker: every endpoint here is stateless, and the
    backend holds no database credentials.

    All fields are optional. A patient who has filled nothing in gets the
    same guidance as before — the profile only ever adds context, it is
    never required.
    """

    allergies: Optional[str] = Field(None, max_length=1000)
    chronic_diseases: Optional[str] = Field(None, max_length=1000)
    current_medications: Optional[str] = Field(None, max_length=1000)
    conditions: Optional[str] = Field(None, max_length=1000)
    surgeries: Optional[str] = Field(None, max_length=1000)
    family_history: Optional[str] = Field(None, max_length=1000)
    vaccinations: Optional[str] = Field(None, max_length=1000)

    def is_empty(self) -> bool:
        return not any(
            (value or "").strip()
            for value in (
                self.allergies,
                self.chronic_diseases,
                self.current_medications,
                self.conditions,
                self.surgeries,
                self.family_history,
                self.vaccinations,
            )
        )


_LABELS = {
    "en": {
        "header": "Known about this patient (from their medical record):",
        "allergies": "Allergies",
        "chronic_diseases": "Chronic conditions",
        "current_medications": "Currently taking",
        "conditions": "Other conditions",
        "surgeries": "Past surgery",
        "family_history": "Family history",
        "vaccinations": "Vaccinations",
    },
    "ar": {
        "header": "معلومات معروفة عن هذا المريض (من سجله الطبي):",
        "allergies": "الحساسية",
        "chronic_diseases": "الأمراض المزمنة",
        "current_medications": "الأدوية الحالية",
        "conditions": "حالات أخرى",
        "surgeries": "عمليات جراحية سابقة",
        "family_history": "التاريخ العائلي",
        "vaccinations": "التطعيمات",
    },
}


def render(profile: Optional[MedicalProfile], language: str = "en") -> str:
    """The profile as text for the model, or an empty string when there is
    nothing to say. Written in the reply language, for the same reason the
    symptom intake is: a label in the wrong language pulls the answer with
    it."""
    if profile is None or profile.is_empty():
        return ""

    labels = _LABELS.get(language, _LABELS["en"])
    lines = [labels["header"]]
    for field in (
        "allergies",
        "chronic_diseases",
        "current_medications",
        "conditions",
        "surgeries",
        "family_history",
        "vaccinations",
    ):
        value = (getattr(profile, field) or "").strip()
        if value:
            lines.append(f"- {labels[field]}: {value}")
    return "\n".join(lines)
