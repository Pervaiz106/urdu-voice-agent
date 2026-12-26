"""FastAPI service: REST API for voice and text turns, dashboards, health, and the web UI.

Run:  uvicorn app.main:app --reload        API docs: http://127.0.0.1:8000/docs
"""
import base64
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import db, observability, services
from .speech import synthesize, transcribe

STATIC = Path(__file__).parent / "static"
MAX_AUDIO_BYTES = 5 * 1024 * 1024

app = FastAPI(title="Urdu Voice Receptionist", version="2.0",
              description="LangGraph voice agent for clinic bookings in Urdu, Roman Urdu and English.")
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        from .graph import VoiceAgent
        _agent = VoiceAgent()
    return _agent


def set_agent(agent):
    """Used by tests and evals to inject an agent."""
    global _agent
    _agent = agent


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=2000)
    speak: bool = False


class TurnResponse(BaseModel):
    session_id: str
    transcript: str | None = None
    reply: str
    awaiting_confirmation: bool
    blocked: bool
    trace: list
    metrics: dict
    audio_b64: str | None = None


async def _run_turn(session_id: str, text: str, speak: bool, transcript: str | None = None,
                    stt_ms: float = 0.0) -> TurnResponse:
    try:
        result = await run_in_threadpool(get_agent().turn, session_id, text,
                                         observability.tracing_callbacks(session_id))
    except RuntimeError as e:  # e.g. missing API key
        raise HTTPException(503, str(e)) from e
    except Exception as e:     # provider outage after fallbacks
        raise HTTPException(502, f"The language model failed: {str(e)[:200]}") from e

    audio_b64, tts_ms = None, 0.0
    if speak:
        t0 = time.perf_counter()
        try:
            audio_b64 = base64.b64encode(await synthesize(result.reply)).decode()
        except Exception as e:  # voice is a bonus; the text reply still goes out
            print(f"TTS failed: {e}")
        tts_ms = (time.perf_counter() - t0) * 1000

    metrics = observability.record_turn(session_id, result, stt_ms=stt_ms, tts_ms=tts_ms)
    return TurnResponse(session_id=session_id, transcript=transcript, reply=result.reply,
                        awaiting_confirmation=result.awaiting_confirmation, blocked=result.blocked,
                        trace=result.trace, metrics=metrics, audio_b64=audio_b64)


@app.post("/api/chat", response_model=TurnResponse, summary="Send a text turn")
async def chat(req: ChatRequest):
    return await _run_turn(req.session_id, req.text.strip(), req.speak)


@app.post("/api/voice", response_model=TurnResponse, summary="Send a voice turn (audio file)")
async def voice(session_id: str = Form(..., min_length=1, max_length=64), audio: UploadFile = File(...)):
    data = await audio.read()
    if not data:
        raise HTTPException(400, "Empty audio.")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "Audio too long. Keep turns under about a minute.")
    t0 = time.perf_counter()
    try:
        text = await run_in_threadpool(transcribe, data, audio.filename or "audio.webm")
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e
    stt_ms = (time.perf_counter() - t0) * 1000
    if not text:
        raise HTTPException(422, "No speech detected. Please try again.")
    return await _run_turn(session_id, text, speak=True, transcript=text, stt_ms=stt_ms)


@app.get("/api/bookings", summary="Upcoming confirmed bookings")
def bookings():
    return services.upcoming_bookings()


@app.get("/api/handoffs", summary="Open handoffs to staff")
def handoffs():
    return services.open_handoffs()


@app.get("/api/metrics", summary="Tokens, cost, latency and error rates")
def metrics():
    return observability.summary()


@app.get("/health", summary="Liveness/readiness probe")
def health():
    db.query("SELECT 1")
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")
