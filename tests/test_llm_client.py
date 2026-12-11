from unittest.mock import MagicMock, patch

import pytest
from google.genai import errors

from services import llm_client

_SERVER_ERROR_BODY = {
    "error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}
}


def _fake_response(text: str) -> MagicMock:
    response = MagicMock()
    response.text = text
    return response


def _server_error() -> errors.ServerError:
    return errors.ServerError(503, _SERVER_ERROR_BODY)


@patch("services.llm_client.time.sleep")
@patch("services.llm_client._get_client")
def test_retries_once_on_transient_server_error_then_succeeds(mock_get_client, mock_sleep):
    fake_client = MagicMock()
    ok_json = (
        '{"reply": "ok", "urgency": "green", "possible_causes": [], '
        '"recommended_specialty": null, "suggested_tests": [], '
        '"follow_up_questions": [], "emergency_flag": false}'
    )
    fake_client.models.generate_content.side_effect = [_server_error(), _fake_response(ok_json)]
    mock_get_client.return_value = fake_client

    result = llm_client.get_llm_response("hello", [])

    assert result["reply"] == "ok"
    assert fake_client.models.generate_content.call_count == 2
    mock_sleep.assert_called_once()


@patch("services.llm_client.time.sleep")
@patch("services.llm_client._get_client")
def test_retries_the_primary_model_before_moving_on(mock_get_client, mock_sleep, monkeypatch):
    monkeypatch.setenv("MODEL_NAME", "primary-model")
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = _server_error()
    mock_get_client.return_value = fake_client

    with pytest.raises(errors.ServerError):
        llm_client.get_llm_response("hello", [])

    primary_calls = [
        c for c in fake_client.models.generate_content.call_args_list
        if c.kwargs["model"] == "primary-model"
    ]
    assert len(primary_calls) == llm_client._PRIMARY_ATTEMPTS


@patch("services.llm_client._get_client")
def test_succeeds_immediately_without_retry_when_no_error(mock_get_client):
    fake_client = MagicMock()
    ok_json = (
        '{"reply": "ok", "urgency": "green", "possible_causes": [], '
        '"recommended_specialty": null, "suggested_tests": [], '
        '"follow_up_questions": [], "emergency_flag": false}'
    )
    fake_client.models.generate_content.return_value = _fake_response(ok_json)
    mock_get_client.return_value = fake_client

    result = llm_client.get_llm_response("hello", [])

    assert result["reply"] == "ok"
    assert fake_client.models.generate_content.call_count == 1


@patch("services.llm_client.time.sleep")
@patch("services.llm_client._get_client")
def test_falls_back_to_another_model_when_the_primary_is_unavailable(
    mock_get_client, mock_sleep, monkeypatch
):
    # A 503 from one model says nothing about the others. Overload has taken
    # the service down three times; retrying a dead model alone doesn't help.
    monkeypatch.setenv("MODEL_NAME", "primary-model")
    fake_client = MagicMock()
    ok_json = (
        '{"reply": "ok", "urgency": "green", "possible_causes": [], '
        '"recommended_specialty": null, "suggested_tests": [], '
        '"follow_up_questions": [], "emergency_flag": false}'
    )
    # Primary fails both attempts, first fallback succeeds.
    fake_client.models.generate_content.side_effect = [
        _server_error(),
        _server_error(),
        _fake_response(ok_json),
    ]
    mock_get_client.return_value = fake_client

    result = llm_client.get_llm_response("hello", [])

    assert result["reply"] == "ok"
    models_tried = [
        call.kwargs["model"] for call in fake_client.models.generate_content.call_args_list
    ]
    assert models_tried[0] == "primary-model"
    assert models_tried[-1] != "primary-model", "should have moved to a different model"


@patch("services.llm_client.time.sleep")
@patch("services.llm_client._get_client")
def test_raises_only_after_every_model_is_exhausted(mock_get_client, mock_sleep):
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = _server_error()
    mock_get_client.return_value = fake_client

    with pytest.raises(errors.ServerError):
        llm_client.get_llm_response("hello", [])

    tried = {
        call.kwargs["model"] for call in fake_client.models.generate_content.call_args_list
    }
    assert len(tried) > 1, "should have tried more than one model before giving up"


def test_quota_on_one_model_moves_to_the_next():
    """The free-tier daily allowance is counted per model. When the primary
    is spent the others still have their own, so a 429 must move on rather
    than give up — previously it propagated immediately and most of the day's
    capacity went unused."""
    from unittest.mock import MagicMock, patch

    from google.genai import errors

    from services import llm_client

    quota = errors.ClientError.__new__(errors.ClientError)
    quota.code = 429
    quota.message = "RESOURCE_EXHAUSTED"

    ok = MagicMock()
    ok.text = '{"reply": "ok"}'

    calls = []

    def fake_generate(model, contents, config):
        calls.append(model)
        if len(calls) == 1:
            raise quota
        return ok

    client = MagicMock()
    client.models.generate_content.side_effect = (
        lambda model, contents, config: fake_generate(model, contents, config)
    )

    with patch.object(llm_client, "_get_client", return_value=client):
        result = llm_client._generate_json("sys", [])

    assert result == {"reply": "ok"}
    assert len(calls) >= 2, "a spent model must not be retried, the next one must be tried"
    assert calls[0] != calls[1], "it must move to a different model"


def test_all_models_out_of_quota_raises_a_named_error():
    """So the endpoint can tell the patient the allowance resets tomorrow,
    instead of reporting an unexplained failure."""
    from unittest.mock import MagicMock, patch

    import pytest
    from google.genai import errors

    from services import llm_client

    quota = errors.ClientError.__new__(errors.ClientError)
    quota.code = 429
    quota.message = "RESOURCE_EXHAUSTED"

    client = MagicMock()
    client.models.generate_content.side_effect = quota

    with patch.object(llm_client, "_get_client", return_value=client):
        with pytest.raises(llm_client.QuotaExhausted):
            llm_client._generate_json("sys", [])
