import os
import time
from pathlib import Path

import jwt
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

load_dotenv(Path(__file__).resolve().parent / ".env")

from api.chat import router as chat_router  # noqa: E402  (must load .env first)
from api.health_insight import router as health_insight_router  # noqa: E402
from api.doctor_recommendation import router as doctor_recommendation_router  # noqa: E402
from api.previsit import router as previsit_router  # noqa: E402
from api.queue import router as queue_router  # noqa: E402
from api.queue_priority import router as queue_priority_router  # noqa: E402
from api.report_analysis import router as report_analysis_router  # noqa: E402
from api.symptom_check import router as symptom_check_router  # noqa: E402
from core.auth import SUPABASE_AUDIENCE  # noqa: E402

app = FastAPI(title="Aether Threads AI Backend")

# The Flutter app has web enabled, and a browser blocks cross-origin requests
# unless the server opts in. Native builds (Android/iOS) don't enforce CORS,
# so this only matters for the web target — but without it every request from
# a browser fails before it reaches a route.
#
# Origins are open while the app is still in development and served from
# whatever port Flutter picks. Narrow this to the real deployed origins before
# this is used for anything real: every endpoint is behind a JWT check, but
# that guards *who* can call it, not *which site* can.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(chat_router)
app.include_router(health_insight_router)
app.include_router(queue_router)
app.include_router(queue_priority_router)
app.include_router(symptom_check_router)
app.include_router(doctor_recommendation_router)
app.include_router(previsit_router)
app.include_router(report_analysis_router)

STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/test")
def test_page() -> FileResponse:
    """A local scratch page for calling /chat by hand.

    Gated the same way as /dev/token: it is a development convenience and
    has no business on a deployed service, where it is at best clutter on a
    medical API and at worst an invitation to poke at it.
    """
    if os.getenv("ENVIRONMENT") != "development":
        raise HTTPException(status_code=404)
    return FileResponse(STATIC_DIR / "test.html")


@app.get("/dev/token")
def dev_token(patient_id: str = "a1b2c3d4-e5f6-7890-abcd-ef1234567890") -> dict:
    """Local-only helper: mints a test JWT so the /test page can call /chat
    without you having to hand-generate one. Refuses to run unless
    ENVIRONMENT=development — never enable this in a deployed environment."""
    if os.getenv("ENVIRONMENT") != "development":
        raise HTTPException(status_code=404)
    now = int(time.time())
    token = jwt.encode(
        {
            # Mirrors the shape of a real Supabase access token — notably the
            # `aud` claim — so local testing exercises the same auth path the
            # app hits, instead of a simpler token that only works here.
            "sub": patient_id,
            "aud": SUPABASE_AUDIENCE,
            "role": "authenticated",
            "iat": now,
            "exp": now + 3600,
        },
        os.getenv("SUPABASE_JWT_SECRET"),
        algorithm="HS256",
    )
    return {"token": token}
