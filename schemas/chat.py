from typing import Literal, Optional

from pydantic import BaseModel, Field

from schemas.medical_profile import MedicalProfile
from schemas.records import DoctorNote, ReportSummary
from schemas.vitals import VitalSigns


class ChatMessage(BaseModel):
    role: Literal["patient", "ai"]
    content: str


class ChatRequest(BaseModel):
    patient_id: str
    message: str = Field(..., min_length=1)
    conversation_history: list[ChatMessage] = Field(default_factory=list)
    # The patient's standing medical situation — allergies, what they are
    # already taking, what they already have. Optional: without it the
    # guidance is the same as before, with it the guidance can account for
    # the person rather than the symptom alone.
    medical_profile: Optional[MedicalProfile] = None
    # What the patient's own device or their doctor has recorded. Dizziness
    # with a resting heart rate of 110 is not the same complaint as
    # dizziness alone.
    vitals: Optional[VitalSigns] = None
    # Records the patient already has. The caller sends what is relevant to
    # the question rather than everything on file.
    recent_reports: Optional[list[ReportSummary]] = Field(None, max_length=10)
    doctor_notes: Optional[list[DoctorNote]] = Field(None, max_length=10)


class ChatResponse(BaseModel):
    reply: str
    urgency: Literal["green", "yellow", "red"]
    possible_causes: list[str]
    recommended_specialty: Optional[str] = None
    suggested_tests: list[str]
    follow_up_questions: list[str]
    emergency_flag: bool
