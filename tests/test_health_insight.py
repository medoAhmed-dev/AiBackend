from unittest.mock import patch

from fastapi.testclient import TestClient

from core.auth import verify_token
from main import app
from schemas.vitals import VitalSigns, render

app.dependency_overrides[verify_token] = lambda: "test-sub"

client = TestClient(app)

PATIENT_ID = "38898a47-4728-4892-8b91-a80162cd34c3"

HEALTHY = {
    "heart_rate_latest": 68,
    "heart_rate_average": 70,
    "blood_oxygen_latest": 98.0,
    "readings_count": 40,
    "days_covered": 7,
}

MOCK = {
    "insight": "Your heart rate has averaged 70 bpm this week, which is steady.",
    "level": "normal",
    "based_on": ["heart rate"],
    "needs_more_data": False,
}


def _post(payload: dict):
    return client.post(
        "/health-insight", json=payload, headers={"Authorization": "Bearer t"}
    )


# --- rendering -----------------------------------------------------------


def test_nothing_is_rendered_without_readings():
    assert render(VitalSigns()) == ""
    assert render(None) == ""
    assert render(VitalSigns(readings_count=0, heart_rate_latest=70)) == ""


def test_only_recorded_measurements_appear():
    text = render(VitalSigns(heart_rate_latest=72, readings_count=5, days_covered=3))

    assert "heart rate" in text.lower()
    assert "oxygen" not in text.lower()
    assert "pressure" not in text.lower()


def test_thin_data_is_declared_to_the_model():
    """Two readings from one afternoon do not support the word "trend", and
    the model should be told rather than left to judge it."""
    text = render(VitalSigns(heart_rate_latest=72, readings_count=2, days_covered=1))

    assert "trend" in text.lower()


def test_blood_pressure_needs_both_halves():
    text = render(
        VitalSigns(systolic_latest=120, readings_count=4, days_covered=2)
    )

    assert "120" not in text, "half a blood pressure reading is not a reading"


# --- the endpoint --------------------------------------------------------


@patch("services.llm_client.get_health_insight", return_value=MOCK)
def test_an_insight_is_returned(mock_llm):
    response = _post({"patient_id": PATIENT_ID, "vitals": HEALTHY})

    assert response.status_code == 200
    body = response.json()
    assert body["insight"]
    assert body["level"] == "normal"
    assert body["needs_more_data"] is False


@patch("services.llm_client.get_health_insight")
def test_no_readings_asks_for_data_without_calling_the_model(mock_llm):
    """An empty card is better than a sentence invented from nothing — and
    there is no reason to spend a request discovering that."""
    body = _post(
        {"patient_id": PATIENT_ID, "vitals": {"readings_count": 0}}
    ).json()

    assert body["needs_more_data"] is True
    assert body["insight"] == ""
    mock_llm.assert_not_called()


@patch("services.llm_client.get_health_insight", return_value=MOCK)
def test_thin_data_is_flagged_even_if_the_model_forgot(mock_llm):
    """The prompt says it; this makes it true on a bad day as well."""
    body = _post(
        {
            "patient_id": PATIENT_ID,
            "vitals": {"heart_rate_latest": 72, "readings_count": 2, "days_covered": 1},
        }
    ).json()

    assert body["needs_more_data"] is True


@patch("services.llm_client.get_health_insight")
def test_a_measurement_that_was_never_recorded_is_stripped(mock_llm):
    """The worst failure for this card: citing a measurement the patient
    never took. They would believe it came from their own device."""
    mock_llm.return_value = {
        **MOCK,
        "based_on": ["heart rate", "blood pressure", "sleep quality"],
    }

    body = _post({"patient_id": PATIENT_ID, "vitals": HEALTHY}).json()

    assert body["based_on"] == ["heart rate"]
    assert "blood pressure" not in body["based_on"]
    assert "sleep quality" not in body["based_on"]


@patch("services.llm_client.get_health_insight", return_value=MOCK)
def test_conditions_and_medication_reach_the_model(mock_llm):
    """A resting heart rate of 105 reads differently for someone already
    being treated for it."""
    _post(
        {
            "patient_id": PATIENT_ID,
            "vitals": HEALTHY,
            "chronic_conditions": "Atrial fibrillation",
            "current_medications": "Bisoprolol 5mg",
        }
    )

    sent = mock_llm.call_args.kwargs["context"]
    assert "Atrial fibrillation" in sent
    assert "Bisoprolol" in sent


def test_an_impossible_reading_is_rejected():
    """A heart rate of 400 is a broken sensor, not a patient."""
    response = _post(
        {
            "patient_id": PATIENT_ID,
            "vitals": {"heart_rate_latest": 400, "readings_count": 5},
        }
    )

    assert response.status_code == 422


# --- the other endpoints see them too ------------------------------------


@patch("services.llm_client.get_llm_response")
def test_chat_receives_the_readings(mock_llm):
    mock_llm.return_value = {
        "reply": "ok",
        "urgency": "yellow",
        "possible_causes": [],
        "recommended_specialty": None,
        "suggested_tests": [],
        "follow_up_questions": [],
        "emergency_flag": False,
    }

    client.post(
        "/chat",
        json={
            "patient_id": PATIENT_ID,
            "message": "I feel dizzy",
            "conversation_history": [],
            "vitals": {
                "heart_rate_latest": 118,
                "readings_count": 20,
                "days_covered": 4,
            },
        },
        headers={"Authorization": "Bearer t"},
    )

    assert "118" in mock_llm.call_args.kwargs["vitals"]
