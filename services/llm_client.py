import json
import logging
import os
import time
from pathlib import Path

from google import genai
from google.genai import errors, types

from schemas.chat import ChatMessage

# Gemini's own client already retries internally, but during a real demand
# spike that's not always enough (observed firsthand: 503 UNAVAILABLE /
# "high demand", intermittently, even after its internal retry gave up).
# One extra layer of backoff here measurably improves success odds without
# making a failing request hang for too long.
_PRIMARY_ATTEMPTS = 2
_RETRY_BACKOFF_SECONDS = 1

# Retrying one model isn't enough: a model can be unavailable for a sustained
# stretch, not just a moment. This has taken the service down three separate
# times, each time with a different model overloaded while others answered
# fine. The "-latest" aliases are the worst affected — they're everyone's
# default, so they absorb the most load.
#
# So after the primary is exhausted, fall through to other models. Each
# fallback gets a single attempt: the point is to find one that's answering,
# not to wait out one that isn't.
_FALLBACK_MODELS = [
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
]

logger = logging.getLogger("medical_chat.llm")


class QuotaExhausted(Exception):
    """Every model has used up its daily free-tier allowance.

    Worth separating from an ordinary failure: nothing is broken, the
    allowance simply resets tomorrow, and the patient should be told that
    rather than "something went wrong".
    """



def _models_to_try() -> list[str]:
    primary = os.getenv("MODEL_NAME", _FALLBACK_MODELS[0])
    return [primary] + [m for m in _FALLBACK_MODELS if m != primary]

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

_CHAT_JSON_INSTRUCTIONS = """
Respond with a single JSON object only, matching exactly this shape:
{
  "reply": "string — natural language response to show the patient",
  "urgency": "green" | "yellow" | "red",
  "possible_causes": ["string", ...],
  "recommended_specialty": "one value from the specialty list below, or null",
  "suggested_tests": ["string", ...],
  "follow_up_questions": ["string", ...],
  "emergency_flag": true | false
}

recommended_specialty must be EXACTLY ONE of these, written in English even
when the rest of your answer is in Arabic, or null when no specialty fits:

Cardiology, Dermatology, Gastroenterology, Neurology, Orthopedics,
Pediatrics, Psychiatry, Ophthalmology, ENT, Urology, Gynecology,
Endocrinology, Pulmonology, Nephrology, Rheumatology, Oncology, Dentistry,
General Practice

Name the specialist who actually treats the problem, not the generalist who
would refer them on: stomach pain is Gastroenterology, a rash is
Dermatology, blurred vision is Ophthalmology. Use General Practice only when
the complaint genuinely spans several systems or is too vague to place.

Never combine two ("Dermatology or Primary Care"), never add a parenthetical
("General Practitioner (GP)"), never translate it. The app matches this
string against its own list of doctors, so anything else fails to match and
the patient is shown a doctor who cannot help them.
"""

_SYMPTOM_JSON_INSTRUCTIONS = """
Respond with a single JSON object only, matching exactly this shape:
{
  "assessment": "string — a short plain-language summary for the patient",
  "urgency": "green" | "yellow" | "red",
  "possible_conditions": [
    {
      "name": "string",
      "likelihood": "low" | "moderate" | "high",
      "reasoning": "string — why this fits the reported symptoms"
    }
  ],
  "recommended_action": "self_care" | "see_doctor_soon" | "urgent_care" | "emergency",
  "recommended_specialty": "one value from the specialty list below, or null",
  "red_flags": ["string", ...],
  "follow_up_questions": ["string", ...],
  "emergency_flag": true | false
}

Order possible_conditions with the most likely first, and list at most five.
Never state a condition as confirmed — these are possibilities to discuss with
a doctor, not a diagnosis.

recommended_specialty must be EXACTLY ONE of these, written in English even
when the rest of your answer is in Arabic, or null when no specialty fits:

Cardiology, Dermatology, Gastroenterology, Neurology, Orthopedics,
Pediatrics, Psychiatry, Ophthalmology, ENT, Urology, Gynecology,
Endocrinology, Pulmonology, Nephrology, Rheumatology, Oncology, Dentistry,
General Practice

Name the specialist who actually treats the problem, not the generalist who
would refer them on: stomach pain is Gastroenterology, a rash is
Dermatology, blurred vision is Ophthalmology. Use General Practice only when
the complaint genuinely spans several systems or is too vague to place.

Never combine two ("Dermatology or Primary Care"), never add a parenthetical
("General Practitioner (GP)"), never translate it. The app matches this
string against its own list of doctors, so anything else fails to match and
the patient is shown a doctor who cannot help them.
"""

_PREVISIT_JSON_INSTRUCTIONS = """
Respond with a single JSON object only, matching exactly this shape:
{
  "summary": "string — the brief itself, a short paragraph for the doctor",
  "key_points": ["string", ...],
  "questions_for_doctor": ["string", ...],
  "flags_for_clinician": ["string", ...]
}

Leave an array empty rather than padding it. flags_for_clinician is for
things that would change the clinician's approach — red-flag symptoms,
relevant history, allergies — not for routine detail.
"""

_QA_JSON_INSTRUCTIONS = """
Respond with a single JSON object only, matching exactly this shape:
{
  "answer": "string — a direct answer first, then the detail behind it",
  "key_points": ["string", ...],
  "needs_assessment": true | false,
  "related_questions": ["string", ...]
}

Set needs_assessment to true when the question is really about symptoms the
person is experiencing right now, rather than a general question — the app
uses it to steer them to a proper symptom assessment.
"""

_INSIGHT_JSON_INSTRUCTIONS = """
Respond with a single JSON object only, matching exactly this shape:
{
  "insight": "string — one or two sentences for the patient to read",
  "level": "normal" | "watch" | "attention",
  "based_on": ["string", ...],
  "needs_more_data": true | false
}

based_on names the measurements the sentence actually used, in plain words.
It is shown to the patient, so it must not list anything you were not given.
"""

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    return _client


def _load_prompt(filename: str, json_instructions: str) -> str:
    base = (_PROMPTS_DIR / filename).read_text(encoding="utf-8")
    return base + "\n" + json_instructions


def _role_for_gemini(role: str) -> str:
    return "model" if role == "ai" else "user"


def _generate_json(system_prompt: str, contents: list[types.Content]) -> dict:
    """Single retry-hardened call path shared by every LLM-backed feature.

    Retries the configured model, then falls through to alternatives if it
    stays unavailable — a 503 from one model says nothing about the others.
    """
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        response_mime_type="application/json",
    )

    models = _models_to_try()
    last_error: Exception | None = None
    quota_exhausted: list[str] = []

    for index, model in enumerate(models):
        is_primary = index == 0
        attempts = _PRIMARY_ATTEMPTS if is_primary else 1

        for attempt in range(attempts):
            try:
                response = _get_client().models.generate_content(
                    model=model, contents=contents, config=config
                )
                if not is_primary:
                    logger.warning(
                        "Primary model %s unavailable; served by fallback %s",
                        models[0],
                        model,
                    )
                return json.loads(response.text)
            except errors.ServerError as exc:
                # Transient (5xx, e.g. 503 "high demand").
                last_error = exc
                if attempt < attempts - 1:
                    time.sleep(_RETRY_BACKOFF_SECONDS)
            except errors.ClientError as exc:
                # 429 is the daily free-tier allowance, which is counted per
                # model: when one is spent the others still have their own.
                # Previously this propagated on the first model and the rest
                # were never tried, throwing away most of the day's capacity.
                # Retrying the same model is pointless — a quota does not
                # recover in a second — so move straight on.
                if getattr(exc, "code", None) != 429:
                    raise
                quota_exhausted.append(model)
                last_error = exc
                break

    if len(quota_exhausted) == len(models):
        logger.error("Daily quota spent on every model: %s", ", ".join(models))
        raise QuotaExhausted(
            "All configured models have used their daily allowance."
        )

    logger.error("Every model was unavailable: %s", ", ".join(models))
    raise last_error


def get_llm_response(
    message: str,
    conversation_history: list[ChatMessage],
    language: str = "en",
    medical_profile: str = "",
    vitals: str = "",
    records: str = "",
) -> dict:
    """`language` is decided in code ('en' or 'ar'), never inferred by the
    model. Left to infer, a one-word English message ("headache") came back
    in Arabic 4 times out of 5 — short messages give it too little to go on."""
    contents = [
        types.Content(role=_role_for_gemini(turn.role), parts=[types.Part.from_text(text=turn.content)])
        for turn in conversation_history
    ]
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=message)]))

    rule = _LANGUAGE_RULE.get(language, _LANGUAGE_RULE["en"])
    base = _load_prompt("medical_system_prompt.txt", _CHAT_JSON_INSTRUCTIONS)
    base = _with_profile(base, medical_profile)
    base = _with_vitals(base, vitals)
    base = _with_records(base, records)
    return _generate_json(f"{rule}\n\n{base}\n\n{rule}", contents)


# Naming the output language in the *system* instruction is what actually
# holds. With the directive only in the user content, a fully-Arabic report
# still came back in English every time — the long English system prompt won.
# The directive is written in English on purpose, even when the answer must be
# Arabic: the model follows an English meta-instruction far more reliably than
# an Arabic one, so long as it names the target language explicitly.
_LANGUAGE_RULE = {
    "en": "CRITICAL: every string value in your JSON response must be written in English.",
    "ar": (
        "CRITICAL: every string value in your JSON response must be written in "
        "Arabic (العربية). Do not answer in English under any circumstances."
    ),
}


def get_symptom_assessment(
    intake: str,
    language: str = "en",
    medical_profile: str = "",
    vitals: str = "",
    records: str = "",
) -> dict:
    """`intake` is the structured symptom report rendered as text — see
    services/symptom_intake.py for how it's built from the request.
    `language` is decided in code ('en' or 'ar'), never inferred by the model."""
    rule = _LANGUAGE_RULE.get(language, _LANGUAGE_RULE["en"])
    base = _load_prompt("symptom_checker_prompt.txt", _SYMPTOM_JSON_INSTRUCTIONS)
    base = _with_profile(base, medical_profile)
    base = _with_vitals(base, vitals)
    base = _with_records(base, records)
    system_prompt = f"{rule}\n\n{base}\n\n{rule}"

    contents = [types.Content(role="user", parts=[types.Part.from_text(text=intake)])]
    return _generate_json(system_prompt, contents)


_PROFILE_DIRECTIVE = """
Use the record above when it changes what you should say, and say why.

This is the point of having it: a painkiller suggestion is different for
someone already taking a blood thinner, a sore throat is different for
someone on chemotherapy, and nothing should ever be suggested that the
patient is recorded as allergic to. If the record makes something unsafe or
more urgent than the symptom alone suggests, raise the urgency and tell the
patient which part of their record caused that.

Do not recite the record back at them, do not comment on parts of it that
are irrelevant to what they asked, and never claim it is complete — it holds
only what has been entered.
"""


def _with_profile(base: str, profile: str) -> str:
    """Puts the patient's record in front of the model, if there is one."""
    if not profile.strip():
        return base
    return f"{base}\n\n{profile}\n{_PROFILE_DIRECTIVE}"


_VITALS_DIRECTIVE = """
Use these readings where they change what you should say.

Dizziness with a resting heart rate of 110 is not the same complaint as
dizziness alone, and a reading that is well outside the usual range can
raise the urgency on its own. When a reading changes your answer, say which
one and what it was, so the patient can see why.

Do not mention a measurement that is not listed above, and do not describe
anything as rising or falling when you have been told the data is too thin
for a trend. Most readings are unremarkable: say nothing about them rather
than manufacturing a concern.
"""


def _with_vitals(base: str, vitals: str) -> str:
    """Puts the patient's recent readings in front of the model, if any."""
    if not vitals.strip():
        return base
    return f"{base}\n\n{vitals}\n{_VITALS_DIRECTIVE}"


_RECORDS_DIRECTIVE = """
These are the patient's own records. Use them where they change what you
should say, and name the report or note you are drawing on, so the reader
can check it.

They are extracts, not whole documents, and there may be others not listed.
Never state a value that does not appear above — a number you invent will be
read as having come from the patient's own results. If the records contradict
what the patient has said, say so plainly rather than choosing one silently.
"""


def _with_records(base: str, records: str) -> str:
    """Puts the patient's reports and doctor's notes in front of the model."""
    if not records.strip():
        return base
    return f"{base}\n\n{records}\n{_RECORDS_DIRECTIVE}"


def _with_language(rule: str, base: str) -> str:
    """Language rule stated at both ends: a trailing instruction carries more
    weight than one buried above a long prompt, and the leading one sets the
    frame before the model reads anything else."""
    separator = "\n\n"
    return separator.join([rule, base, rule])


def get_previsit_summary(
    intake: str, language: str = "en", records: str = ""
) -> dict:
    """`intake` is the appointment context rendered as text. `language` is
    decided in code ('en' or 'ar'), never inferred by the model."""
    rule = _LANGUAGE_RULE.get(language, _LANGUAGE_RULE["en"])
    base = _load_prompt("previsit_summary_prompt.txt", _PREVISIT_JSON_INSTRUCTIONS)
    base = _with_records(base, records)
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=intake)])]
    return _generate_json(_with_language(rule, base), contents)


def get_health_insight(vitals: str, context: str = "", language: str = "en") -> dict:
    """One observation about the patient's own recorded measurements.

    `vitals` is the rendered summary — see schemas/vitals.py. `context` is
    anything that changes how a reading should be read, such as a chronic
    condition or a medication that explains it.
    """
    rule = _LANGUAGE_RULE.get(language, _LANGUAGE_RULE["en"])
    base = _load_prompt("health_insight_prompt.txt", _INSIGHT_JSON_INSTRUCTIONS)
    body = vitals if not context else f"{vitals}\n\n{context}"
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=body)])]
    return _generate_json(_with_language(rule, base), contents)


_REPORT_JSON_INSTRUCTIONS = """
Respond with a single JSON object only, matching exactly this shape:
{
  "status": "ok" | "unreadable" | "not_a_report",
  "summary": "string",
  "values": [
    {
      "name": "string",
      "value": "string",
      "unit": "string",
      "range": "string",
      "flag": "low" | "normal" | "high" | "unknown"
    }
  ],
  "urgency": "green" | "yellow" | "red" | null
}
"""

# The general language rule says every string must be in the target
# language, which is wrong here: a test name, a value and a range must be
# copied as printed or the patient cannot match them to the paper in their
# hand. Only the explanation follows the reader's language.
_REPORT_LANGUAGE_RULE = {
    "en": (
        "CRITICAL: write the summary in English. Copy test names, values, "
        "units and ranges exactly as printed on the report, in whatever "
        "language they appear."
    ),
    "ar": (
        "CRITICAL: write the summary in Arabic (العربية), never in English. "
        "Copy test names, values, units and ranges exactly as printed on the "
        "report, in whatever language they appear."
    ),
}


def get_report_analysis(
    file_bytes: bytes | None = None,
    mime_type: str | None = None,
    text: str = "",
    report_name: str = "",
    language: str = "en",
) -> dict:
    """Reads one lab report, given as a file, as typed text, or both.

    The file goes to the model as-is: Gemini reads PDFs and photos directly,
    so there is no separate text-extraction step to get wrong.
    """
    rule = _REPORT_LANGUAGE_RULE.get(language, _REPORT_LANGUAGE_RULE["en"])
    base = _load_prompt("report_analysis_prompt.txt", _REPORT_JSON_INSTRUCTIONS)

    parts: list[types.Part] = []
    if report_name:
        parts.append(types.Part.from_text(text=f"The patient named this report: {report_name}"))
    if file_bytes:
        parts.append(types.Part.from_bytes(data=file_bytes, mime_type=mime_type))
    if text.strip():
        parts.append(types.Part.from_text(text=f"Report text as typed into the app:\n{text}"))

    contents = [types.Content(role="user", parts=parts)]
    return _generate_json(_with_language(rule, base), contents)


def get_medical_answer(question: str, language: str = "en") -> dict:
    """A general medical question, not a symptom report."""
    rule = _LANGUAGE_RULE.get(language, _LANGUAGE_RULE["en"])
    base = _load_prompt("medical_qa_prompt.txt", _QA_JSON_INSTRUCTIONS)
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]
    return _generate_json(_with_language(rule, base), contents)
