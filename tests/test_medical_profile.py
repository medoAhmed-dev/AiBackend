from unittest.mock import patch

from fastapi.testclient import TestClient

from core.auth import verify_token
from main import app
from schemas.medical_profile import MedicalProfile, render

app.dependency_overrides[verify_token] = lambda: "test-sub"

client = TestClient(app)

PATIENT_ID = "38898a47-4728-4892-8b91-a80162cd34c3"

MOCK_REPLY = {
    "reply": "Rest and fluids should help.",
    "urgency": "green",
    "possible_causes": ["Viral infection"],
    "recommended_specialty": None,
    "suggested_tests": [],
    "follow_up_questions": [],
    "emergency_flag": False,
}

PROFILE = {
    "allergies": "Penicillin",
    "chronic_diseases": "Type 2 diabetes",
    "current_medications": "Warfarin",
}


# --- rendering -----------------------------------------------------------


def test_nothing_is_rendered_for_an_empty_profile():
    """A patient who has filled nothing in must be treated exactly as
    before — no empty headings, no 'unknown' lines implying the record was
    checked and found wanting."""
    assert render(MedicalProfile()) == ""
    assert render(None) == ""
    assert render(MedicalProfile(allergies="   ")) == ""


def test_only_the_fields_that_were_filled_in_appear():
    text = render(MedicalProfile(allergies="Penicillin"))

    assert "Penicillin" in text
    assert "Family history" not in text
    assert "Vaccinations" not in text


def test_profile_is_written_in_the_reply_language():
    """Same reason the symptom intake is: an Arabic answer wrapped around
    English labels drifts back into English."""
    arabic = render(MedicalProfile(allergies="بنسلين"), language="ar")

    assert "الحساسية" in arabic
    assert "Allergies" not in arabic


# --- it actually reaches the model ---------------------------------------


@patch("services.llm_client.get_llm_response", return_value=MOCK_REPLY)
def test_chat_passes_the_profile_to_the_model(mock_llm):
    client.post(
        "/chat",
        json={
            "patient_id": PATIENT_ID,
            "message": "Can I take aspirin for this headache?",
            "conversation_history": [],
            "medical_profile": PROFILE,
        },
        headers={"Authorization": "Bearer t"},
    )

    sent = mock_llm.call_args.kwargs["medical_profile"]
    assert "Penicillin" in sent, "an allergy must reach the model"
    assert "Warfarin" in sent, "what the patient is taking must reach the model"


@patch("services.llm_client.get_llm_response", return_value=MOCK_REPLY)
def test_chat_without_a_profile_still_works(mock_llm):
    """The profile is an addition, never a requirement."""
    response = client.post(
        "/chat",
        json={
            "patient_id": PATIENT_ID,
            "message": "I have a headache",
            "conversation_history": [],
        },
        headers={"Authorization": "Bearer t"},
    )

    assert response.status_code == 200
    assert mock_llm.call_args.kwargs["medical_profile"] == ""


@patch("services.llm_client.get_symptom_assessment")
def test_symptom_check_passes_the_profile_too(mock_llm):
    mock_llm.return_value = {
        "assessment": "Likely viral.",
        "urgency": "green",
        "possible_conditions": [],
        "recommended_action": "self_care",
        "recommended_specialty": None,
        "red_flags": [],
        "follow_up_questions": [],
        "emergency_flag": False,
    }

    client.post(
        "/symptom-check",
        json={
            "patient_id": PATIENT_ID,
            "symptoms": ["sore throat"],
            "medical_profile": PROFILE,
        },
        headers={"Authorization": "Bearer t"},
    )

    assert "Penicillin" in mock_llm.call_args.kwargs["medical_profile"]


def test_an_oversized_field_is_rejected_rather_than_truncated():
    """A thousand characters is already generous for a medication list.
    Silently cutting one in half could drop the drug that mattered."""
    response = client.post(
        "/chat",
        json={
            "patient_id": PATIENT_ID,
            "message": "hello",
            "conversation_history": [],
            "medical_profile": {"allergies": "x" * 1001},
        },
        headers={"Authorization": "Bearer t"},
    )

    assert response.status_code == 422
