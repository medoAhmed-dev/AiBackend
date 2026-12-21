from unittest.mock import patch

from fastapi.testclient import TestClient

from core.auth import verify_token
from main import app
from schemas.records import DoctorNote, ReportSummary, render

app.dependency_overrides[verify_token] = lambda: "test-sub"

client = TestClient(app)

PATIENT_ID = "38898a47-4728-4892-8b91-a80162cd34c3"

REPORT = {
    "name": "Complete Blood Count",
    "date": "2026-12-02",
    "text": "Haemoglobin 10.1 g/dL (low). White cells within range.",
    "status": "Review",
}

NOTE = {
    "title": "Follow-up",
    "date": "2026-12-05",
    "note": "Discussed tiredness. Advised iron-rich diet, review in a month.",
    "doctor_name": "Dr. Amira",
}

MOCK_CHAT = {
    "reply": "ok",
    "urgency": "yellow",
    "possible_causes": [],
    "recommended_specialty": None,
    "suggested_tests": [],
    "follow_up_questions": [],
    "emergency_flag": False,
}


# --- rendering -----------------------------------------------------------


def test_nothing_is_rendered_without_records():
    assert render(None, None) == ""
    assert render([], []) == ""


def test_a_report_is_rendered_with_what_it_says():
    text = render([ReportSummary(**REPORT)], None)

    assert "Complete Blood Count" in text
    assert "Haemoglobin 10.1" in text
    assert "Review" in text


def test_a_note_carries_who_wrote_it():
    text = render(None, [DoctorNote(**NOTE)])

    assert "Follow-up" in text
    assert "Dr. Amira" in text
    assert "iron-rich diet" in text


def test_the_model_is_told_these_are_extracts():
    """It must not reason as though it has the patient's whole file, and it
    must not state a value that is not in front of it — an invented number
    would be read as the patient's own result."""
    text = render([ReportSummary(**REPORT)], None)

    assert "extract" in text.lower()
    assert "never state a value" in text.lower()


def test_records_are_rendered_in_the_reply_language():
    text = render([ReportSummary(**REPORT)], None, language="ar")

    assert "تحاليل" in text
    assert "Lab reports already" not in text


# --- they reach the endpoints -------------------------------------------


@patch("services.llm_client.get_llm_response", return_value=MOCK_CHAT)
def test_chat_receives_reports_and_notes(mock_llm):
    client.post(
        "/chat",
        json={
            "patient_id": PATIENT_ID,
            "message": "Why am I so tired lately?",
            "conversation_history": [],
            "recent_reports": [REPORT],
            "doctor_notes": [NOTE],
        },
        headers={"Authorization": "Bearer t"},
    )

    sent = mock_llm.call_args.kwargs["records"]
    assert "Haemoglobin 10.1" in sent
    assert "iron-rich diet" in sent


@patch("services.llm_client.get_llm_response", return_value=MOCK_CHAT)
def test_chat_without_records_is_unchanged(mock_llm):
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
    assert mock_llm.call_args.kwargs["records"] == ""


@patch("services.llm_client.get_previsit_summary")
def test_previsit_receives_them_too(mock_llm):
    mock_llm.return_value = {
        "summary": "s",
        "key_points": [],
        "questions_for_doctor": [],
        "flags_for_clinician": [],
    }

    client.post(
        "/previsit-summary",
        json={
            "patient_id": PATIENT_ID,
            "reason_for_visit": "Tiredness",
            "recent_reports": [REPORT],
        },
        headers={"Authorization": "Bearer t"},
    )

    assert "Haemoglobin" in mock_llm.call_args.kwargs["records"]


def test_too_many_records_are_rejected():
    """A patient with forty reports does not want all of them weighed
    against a sore throat; the caller picks what is relevant."""
    response = client.post(
        "/chat",
        json={
            "patient_id": PATIENT_ID,
            "message": "hello",
            "conversation_history": [],
            "recent_reports": [REPORT] * 11,
        },
        headers={"Authorization": "Bearer t"},
    )

    assert response.status_code == 422


def test_an_oversized_report_is_rejected_rather_than_truncated():
    response = client.post(
        "/chat",
        json={
            "patient_id": PATIENT_ID,
            "message": "hello",
            "conversation_history": [],
            "recent_reports": [{**REPORT, "text": "x" * 4001}],
        },
        headers={"Authorization": "Bearer t"},
    )

    assert response.status_code == 422
