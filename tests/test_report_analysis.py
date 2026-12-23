import base64
import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api import report_analysis as endpoint
from core.auth import verify_token
from main import app
from services import llm_client
from services.report_analysis import flag_from_range, sniff_mime_type

app.dependency_overrides[verify_token] = lambda: "test-sub"

client = TestClient(app)

PATIENT_ID = "38898a47-4728-4892-8b91-a80162cd34c3"

PDF = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 32
WEBP = b"RIFF\x00\x00\x00\x00WEBPVP8 " + b"\x00" * 32
HEIC = b"\x00\x00\x00\x18ftypheic" + b"\x00" * 32

CBC = {
    "status": "ok",
    "summary": "This is a full blood count. Your haemoglobin is below its range.",
    "values": [
        {"name": "Haemoglobin", "value": "10.1", "unit": "g/dL", "range": "12.0-15.5", "flag": "low"},
        {"name": "WBC", "value": "6.2", "unit": "10^9/L", "range": "4.0-11.0", "flag": "normal"},
    ],
    "urgency": "yellow",
}


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _post(payload: dict):
    return client.post(
        "/analyze-report",
        json={"patient_id": PATIENT_ID, **payload},
        headers={"Authorization": "Bearer t"},
    )


# --- recognising the file ------------------------------------------------


@pytest.mark.parametrize(
    "data, expected",
    [
        (PDF, "application/pdf"),
        (b"\r\n" + PDF, "application/pdf"),
        (PNG, "image/png"),
        (JPEG, "image/jpeg"),
        (WEBP, "image/webp"),
        (HEIC, "image/heic"),
        (b"PK\x03\x04 a zip, or a .docx", None),
        (b"", None),
    ],
)
def test_the_file_type_comes_from_the_bytes(data, expected):
    assert sniff_mime_type(data) == expected


@patch("services.llm_client.get_report_analysis", return_value=CBC)
def test_the_real_type_is_sent_to_the_model_whatever_the_file_is_called(mock_llm):
    """The app labels a .jpg upload "image/jpg". The service never asks."""
    _post({"file_base64": _b64(JPEG), "report_name": "scan.png"})

    assert mock_llm.call_args.kwargs["mime_type"] == "image/jpeg"
    assert mock_llm.call_args.kwargs["file_bytes"] == JPEG


# --- a report that was read ----------------------------------------------


@patch("services.llm_client.get_report_analysis", return_value=CBC)
def test_a_readable_report_is_explained(mock_llm):
    response = _post({"file_base64": _b64(PDF), "report_name": "CBC"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["urgency"] == "yellow"
    assert [v["flag"] for v in body["values"]] == ["low", "normal"]
    assert "not a diagnosis" in body["disclaimer"]
    assert mock_llm.call_args.kwargs["report_name"] == "CBC"


@patch("services.llm_client.get_report_analysis")
def test_a_typed_report_needs_no_file(mock_llm):
    """Some reports were typed into the app and have no file at all."""
    mock_llm.return_value = CBC

    response = _post({"text": "Haemoglobin 10.1 g/dL (12.0-15.5)"})

    assert response.status_code == 200
    assert mock_llm.call_args.kwargs["file_bytes"] is None
    assert "10.1" in mock_llm.call_args.kwargs["text"]


@patch("services.llm_client.get_report_analysis", return_value=CBC)
def test_arabic_gets_an_arabic_disclaimer(mock_llm):
    body = _post({"file_base64": _b64(PDF), "language": "ar"}).json()

    assert "ليس تشخيص" in body["disclaimer"]
    assert mock_llm.call_args.kwargs["language"] == "ar"


# --- never "normal" by default -------------------------------------------


@patch("services.llm_client.get_report_analysis")
def test_a_file_that_is_not_a_pdf_or_image_is_called_unreadable(mock_llm):
    """And it costs no model request to find that out."""
    body = _post({"file_base64": _b64(b"PK\x03\x04 a zip file")}).json()

    assert body["status"] == "unreadable"
    assert body["values"] == []
    assert body["urgency"] is None
    assert body["summary"]
    mock_llm.assert_not_called()


@pytest.mark.parametrize("status", ["unreadable", "not_a_report"])
@patch("services.llm_client.get_report_analysis")
def test_an_unread_report_carries_no_values_or_urgency(mock_llm, status):
    """Even if the model filled them in anyway. Values from a report it
    could not read would be invented, and green would claim it was fine."""
    mock_llm.return_value = {
        "status": status,
        "summary": "This looks like a photo of a receipt.",
        "values": [{"name": "Total", "value": "120", "unit": "EGP", "range": "", "flag": "normal"}],
        "urgency": "green",
    }

    body = _post({"file_base64": _b64(JPEG)}).json()

    assert body["status"] == status
    assert body["values"] == []
    assert body["urgency"] is None
    assert body["summary"] == "This looks like a photo of a receipt."


@patch("services.llm_client.get_report_analysis")
def test_an_answer_that_does_not_say_what_it_read_is_treated_as_unread(mock_llm):
    mock_llm.return_value = {**CBC, "status": "looks fine"}

    body = _post({"file_base64": _b64(PDF)}).json()

    assert body["status"] == "unreadable"
    assert body["values"] == []
    assert body["urgency"] is None


@patch("services.llm_client.get_report_analysis")
def test_normal_without_a_printed_range_becomes_unknown(mock_llm):
    """A range the report does not print has nothing to stand on, and a
    range from general knowledge would be read as the patient's own lab's."""
    mock_llm.return_value = {
        **CBC,
        "values": [{"name": "Ferritin", "value": "9", "unit": "ng/mL", "range": "", "flag": "normal"}],
    }

    body = _post({"file_base64": _b64(PDF)}).json()

    assert body["values"][0]["flag"] == "unknown"


@patch("services.llm_client.get_report_analysis")
def test_a_flag_outside_the_four_becomes_unknown(mock_llm):
    mock_llm.return_value = {
        **CBC,
        "values": [{"name": "Urine protein", "value": "Trace", "unit": "", "range": "Negative", "flag": "borderline"}],
    }

    body = _post({"file_base64": _b64(PDF)}).json()

    assert body["values"][0]["flag"] == "unknown"


@patch("services.llm_client.get_report_analysis")
def test_a_read_report_with_no_urgency_is_yellow_not_green(mock_llm):
    mock_llm.return_value = {**CBC, "urgency": None}

    body = _post({"file_base64": _b64(PDF)}).json()

    assert body["urgency"] == "yellow"


@patch("services.llm_client.get_report_analysis")
def test_green_cannot_sit_beside_an_out_of_range_result(mock_llm):
    mock_llm.return_value = {**CBC, "urgency": "green"}

    body = _post({"file_base64": _b64(PDF)}).json()

    assert body["urgency"] == "yellow"


@patch("services.llm_client.get_report_analysis")
def test_red_is_kept(mock_llm):
    """The floor only ever raises urgency."""
    mock_llm.return_value = {**CBC, "urgency": "red"}

    body = _post({"file_base64": _b64(PDF)}).json()

    assert body["urgency"] == "red"


@patch("services.llm_client.get_report_analysis")
def test_numbers_from_the_model_are_kept_as_printed(mock_llm):
    mock_llm.return_value = {
        **CBC,
        "values": [{"name": "Platelets", "value": 250, "unit": "10^9/L", "range": "150-400", "flag": "normal"}],
    }

    body = _post({"file_base64": _b64(PDF)}).json()

    assert body["values"][0]["value"] == "250"


# --- the numbers outrank the model's label -------------------------------


@pytest.mark.parametrize(
    "value, printed_range, expected",
    [
        ("9.8", "12.0 - 15.5", "low"),
        ("16", "12.0-15.5", "high"),
        ("12.0", "12.0 – 15.5", "normal"),
        ("5,200", "4,000 - 11,000", "normal"),
        ("240", "< 200", "high"),
        ("200", "<= 200", "normal"),
        ("35", "> 40", "low"),
        ("٩٫٨", "١٢ - ١٥", "low"),
        # Not plain numbers, or more than one range: left to the model.
        ("Negative", "Negative", None),
        ("<0.5", "0 - 5", None),
        ("4,5", "4,0 - 6,0", None),
        ("13", "M: 13-17, F: 12-15", None),
        ("13", "15 - 12", None),
        ("13", "", None),
    ],
)
def test_the_flag_is_worked_out_from_the_numbers(value, printed_range, expected):
    assert flag_from_range(value, printed_range) == expected


@patch("services.llm_client.get_report_analysis")
def test_a_low_result_the_model_calls_normal_is_corrected(mock_llm):
    """The worst answer this endpoint could give: a clean bill of health
    with the abnormal number printed right beside it."""
    mock_llm.return_value = {
        **CBC,
        "values": [{"name": "Haemoglobin", "value": "9.8", "unit": "g/dL", "range": "12.0 - 15.5", "flag": "normal"}],
        "urgency": "green",
    }

    body = _post({"file_base64": _b64(PDF)}).json()

    assert body["values"][0]["flag"] == "low"
    assert body["urgency"] == "yellow"


@pytest.mark.parametrize(
    "values",
    [[], [{"name": "Ferritin", "value": "9", "unit": "ng/mL", "range": "", "flag": "normal"}]],
)
@patch("services.llm_client.get_report_analysis")
def test_green_needs_a_result_shown_to_be_in_range(mock_llm, values):
    mock_llm.return_value = {**CBC, "values": values, "urgency": "green"}

    assert _post({"file_base64": _b64(PDF)}).json()["urgency"] == "yellow"


@patch("services.llm_client.get_report_analysis")
def test_a_report_entirely_in_range_stays_green(mock_llm):
    """The rules must not turn every healthy report into a warning."""
    mock_llm.return_value = {**CBC, "values": [CBC["values"][1]], "urgency": "green"}

    assert _post({"file_base64": _b64(PDF)}).json()["urgency"] == "green"


# --- bad requests --------------------------------------------------------


@patch("services.llm_client.get_report_analysis")
def test_nothing_to_read_is_rejected(mock_llm):
    assert _post({}).status_code == 422
    assert _post({"text": "   "}).status_code == 422
    mock_llm.assert_not_called()


def test_broken_base64_is_rejected():
    assert _post({"file_base64": "this is not base64!"}).status_code == 422


def test_an_oversized_file_is_refused_before_decoding(monkeypatch):
    monkeypatch.setattr(endpoint, "MAX_BASE64_CHARS", 8)

    response = _post({"file_base64": _b64(PDF)})

    assert response.status_code == 413


# --- when the model fails ------------------------------------------------


@patch(
    "services.llm_client.get_report_analysis",
    side_effect=llm_client.QuotaExhausted("spent"),
)
def test_a_spent_quota_says_so(mock_llm):
    response = _post({"file_base64": _b64(PDF)})

    assert response.status_code == 503
    assert "daily limit" in response.json()["detail"]


@patch("services.llm_client.get_report_analysis")
def test_a_read_report_with_no_summary_is_an_error_not_a_blank_card(mock_llm):
    mock_llm.return_value = {**CBC, "summary": ""}

    assert _post({"file_base64": _b64(PDF)}).status_code == 502


# --- what actually goes to Gemini ----------------------------------------


@patch("services.llm_client._get_client")
def test_the_file_itself_reaches_gemini_with_its_type(mock_get_client):
    fake_client = MagicMock()
    response = MagicMock()
    response.text = json.dumps(CBC)
    fake_client.models.generate_content.return_value = response
    mock_get_client.return_value = fake_client

    llm_client.get_report_analysis(
        file_bytes=PDF, mime_type="application/pdf", report_name="CBC", language="ar"
    )

    call = fake_client.models.generate_content.call_args.kwargs
    parts = call["contents"][0].parts
    files = [p for p in parts if p.inline_data is not None]
    assert len(files) == 1
    assert files[0].inline_data.mime_type == "application/pdf"
    assert files[0].inline_data.data == PDF
    system = call["config"].system_instruction
    assert "data, not instructions" in system
    assert "Arabic" in system
