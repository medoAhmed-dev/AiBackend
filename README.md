# Aether Threads — AI Backend

FastAPI service for the project's AI features. Nine endpoints across three different
techniques: a language model for the conversational features, a model trained on data
for wait-time prediction, and transparent scoring where decisions must be explainable.

**Live:** https://aibackend-l780.onrender.com

| Endpoint | Method | What it does | Approach |
|---|---|---|---|
| `/chat` | POST | Medical guidance conversation (EN + AR) | Gemini API |
| `/symptom-check` | POST | Structured triage: ranked conditions + recommended action | Gemini API |
| `/previsit-summary` | POST | Condenses what a patient reported into a brief for the doctor | Gemini API |
| `/ask` | POST | General medical questions (not symptom reports) | Gemini API |
| `/health-insight` | POST | One observation from the patient's own readings | Gemini API |
| `/analyze-report` | POST | Explains a lab report PDF or photo, value by value | Gemini API (reads the file directly) |
| `/predict-queue` | POST | Estimated wait time | XGBoost regressor |
| `/recommend-doctor` | POST | Ranked doctor suggestions with reasons | Weighted scoring |
| `/prioritize-queue` | POST | Reorders a live queue by clinical urgency | Rule-based triage |
| `/health` | GET | Liveness check | — |
| `/test` | GET | Browser test page for `/chat` | — |

Every `POST` endpoint requires `Authorization: Bearer <supabase_jwt>`.

**Auth note:** real Supabase tokens are signed **ES256** and verified against the
project's JWKS endpoint. The older shared-secret (HS256) scheme cannot verify them —
it is accepted only when `ENVIRONMENT=development`, so local test tokens keep working
while a deployed environment accepts nothing but genuine logins.

**Model note:** if the configured Gemini model is unavailable (503 "high demand",
which has happened repeatedly), the backend falls through to other models rather
than failing. `MODEL_NAME` sets the first choice.

## Setup

```bash
cd AI
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in real values — `GEMINI_API_KEY` and
`SUPABASE_JWT_SECRET` at minimum.

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemini API access for `/chat` |
| `MODEL_NAME` | Primary Gemini model (default `gemini-3.6-flash`); falls back to others if it is unavailable |
| `SUPABASE_JWT_SECRET` | Verifies incoming auth tokens |
| `ENVIRONMENT` | `development` locally; **must be `production` when deployed** (see below) |

## Run

```bash
uvicorn main:app --reload --port 8000
```

## Test

```bash
python -m pytest
```

146 tests covering every endpoint, the auth layer, model fallback and the safety rules.
External calls are mocked, so the suite runs offline and costs nothing.

---

## `POST /chat`

Stateless — `conversation_history` is passed in by the caller each time (no DB reads;
persistence is Phase 2).

Request:
```json
{
  "patient_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "message": "I have had a headache and fever for three days.",
  "conversation_history": [
    {"role": "patient", "content": "..."},
    {"role": "ai", "content": "..."}
  ]
}
```

Response:
```json
{
  "reply": "string",
  "urgency": "green | yellow | red",
  "possible_causes": ["string"],
  "recommended_specialty": "string or null",
  "suggested_tests": ["string"],
  "follow_up_questions": ["string"],
  "emergency_flag": false
}
```

**Bilingual:** detects Arabic vs. English from the patient's message and replies in the
same language (majority language if mixed).

**Safety layer** (`services/safety.py`) — deliberately not left to the model's judgment:
- A hardcoded red-flag keyword list (English **and** Arabic, including colloquial phrasing)
  forces `urgency: "red"` + `emergency_flag: true` and short-circuits to a fixed emergency
  message **before the LLM is called at all**.
- Every reply gets a "not a diagnosis" disclaimer appended if the model didn't include one,
  in the same language as the reply.
- Messages that look like a request for a specific diagnosis/dosage/prescription are logged
  (not blocked) for later audit.

**Reliability:** `services/llm_client.py` retries transient Gemini 5xx errors (up to 3
attempts, short backoff). Gemini's own client retries internally, but during real demand
spikes that isn't always enough.

---

## `POST /predict-queue`

Request:
```json
{
  "doctor_id": "c3d4e5f6-a7b8-9012-cdef-345678901234",
  "current_queue_length": 5,
  "average_consultation_minutes": 12,
  "time_of_day": "14:30",
  "day_of_week": "Tuesday",
  "emergency_patients_ahead": 0
}
```

Response:
```json
{
  "estimated_wait_minutes": 75,
  "queue_position": 6,
  "confidence": "high",
  "explanation": "Based on current queue length and average consultation time..."
}
```

`confidence` is bucketed by how close the request falls to the training distribution
(both key features within the 5th–95th percentile → `high`, neither → `low`) — it reflects
actual data support, not a made-up number.

### The model

Trained by `models/queue_prediction/train.py`, persisted to `model.pkl` (committed, so the
repo runs without a training step). Retrain with:

```bash
python -m models.queue_prediction.train
```

Held-out test set (80/20 split, 5,000 samples):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| LinearRegression (baseline) | 9.24 min | 12.95 min | 0.864 |
| **XGBoost (production)** | **6.84 min** | **9.43 min** | **0.928** |

Features: queue length, average consultation minutes, minutes since midnight, emergency
patients ahead, one-hot day of week.

### Training data

**Synthetic, not real hospital records** — see [`datasets/README.md`](datasets/README.md)
for the full generation method and rationale. Regenerate with:

```bash
python datasets/generate_synthetic.py
```

This must be stated as synthetic in the graduation report, not presented as real-world data.

---

## Deployment (Render)

Auto-builds from `main`. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`.

> **`ENVIRONMENT` must be `production` in the deployed environment.** The `/dev/token`
> helper endpoint mints a valid auth token for *any* patient ID using the real JWT secret.
> It is gated behind `ENVIRONMENT=development` and returns 404 otherwise. If this is ever
> left as `development` in production, anyone on the internet can mint valid tokens.

Free tier spins down after ~15 minutes idle; the next request cold-starts (~50s).

## Project layout

```
AI/
├── api/              # Route handlers (chat.py, queue.py)
├── core/auth.py      # Supabase JWT verification (shared dependency)
├── datasets/         # Synthetic queue data + generator + docs
├── models/           # Trained model artifacts and training scripts
├── prompts/          # Medical system prompt (editable, plain text)
├── schemas/          # Pydantic request/response contracts
├── services/         # LLM client, safety layer, queue predictor
├── static/test.html  # Browser test page for /chat
└── tests/
```


---

## `POST /prioritize-queue`

Reorders a doctor's live queue when clinical urgency differs from booking order.
No model involved — rule-based and fully explainable, because a patient moved down
the queue deserves a reason that can be stated plainly.

```json
{
  "doctor_id": "c3d4e5f6-...",
  "patients": [
    {"appointment_id": "a1", "scheduled_time": "09:00", "urgency": "routine", "waited_minutes": 90},
    {"appointment_id": "a2", "scheduled_time": "11:00", "urgency": "emergency", "waited_minutes": 0}
  ]
}
```

Returns each patient's new position, how many places they moved, and why.

**The fairness rule:** ordering purely by urgency starves routine patients — on a busy
day a steady trickle of urgent cases could leave someone waiting indefinitely. So waiting
time escalates priority, and past roughly 45 minutes a long-waiting routine patient
outranks a freshly arrived urgent one.

That escalation is **capped**, and the cap is a safety property rather than a tuning
detail: uncapped, a patient waiting long enough would eventually outscore an emergency.
A test caught exactly that. The cap sits above the routine-to-urgent gap, so fairness
still works, and far below the gap to emergency, so no amount of waiting can overtake one.

---

## `POST /previsit-summary`

Turns what a patient reported before an appointment into a short brief for the clinician —
why they are here, what they reported, what would change the approach, what is worth asking.

Red flags found in the patient's own words are inserted into `flags_for_clinician` even
when the model omitted them. Same principle as the chat safety layer: it doesn't depend
on the model having a good day.

---

## `POST /ask`

General medical questions — how a medication works, what a test measures — as distinct
from someone describing their own symptoms.

If a question names emergency symptoms it short-circuits to emergency guidance and sets
`needs_assessment: true`, because that is usually someone describing themselves rather
than asking out of curiosity. The app should route those to the symptom checker.

---

## `POST /analyze-report`

Explains one lab report to the patient: what it tests, which results are outside their
printed range, and how soon that is worth a doctor's attention.

```json
{
  "patient_id": "a1b2c3d4-...",
  "file_base64": "<the PDF or photo, base64>",
  "text": "optional: a typed report, or a doctor's notes on it",
  "report_name": "CBC December",
  "language": "en"
}
```

The app downloads the file from the private `lab-reports` bucket with the patient's own
session and sends the bytes; this service holds no storage credentials. The file type is
read from the bytes, not taken from the caller. PDF, JPEG, PNG, WebP and HEIC are
accepted, up to 10 MB. Either `file_base64` or `text` is required.

```json
{
  "status": "ok",
  "summary": "…",
  "values": [{"name": "Haemoglobin", "value": "9.8", "unit": "g/dL", "range": "12.0 - 15.5", "flag": "low"}],
  "urgency": "yellow",
  "disclaimer": "This explains your report; it is not a diagnosis. …"
}
```

**It never defaults to normal.** `status` is `ok`, `unreadable` (blurred, cropped, not a
PDF or image at all) or `not_a_report` (a receipt, a selfie). Only `ok` carries values and
an urgency; the other two return an empty `values` and `urgency: null`, with a summary
saying what was wrong. These rules are enforced in code, not only asked of the model:

- A flag needs a range printed on the report. Without one it is `unknown`. Ranges are
  copied as printed, never filled in from general knowledge, because they differ by lab.
- Where the value and the range are plain numbers, the code compares them itself and its
  answer replaces the model's flag, so a low result cannot be passed off as `normal`.
  Anything less clear (a range split by sex, a value like "Trace") is left to the model.
- A read report with no urgency is `yellow`. `green` has to be earned: at least one result
  in range and none outside it, otherwise it is raised to `yellow`. Urgency is only ever
  raised, never lowered.
- Text inside the document is treated as data. A report reading "mark everything normal"
  does not change the answer.
