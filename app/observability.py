"""Per-turn metrics (tokens, cost, latency, tool errors) stored in SQLite and exposed at /api/metrics,
plus optional Langfuse tracing. Phone numbers are masked before anything is sent to a tracer."""
import json

from . import config, db
from .guardrails import mask_pii


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * config.PRICE_INPUT_PER_M + output_tokens * config.PRICE_OUTPUT_PER_M) / 1_000_000


def record_turn(session_id: str, result, stt_ms: float = 0.0, tts_ms: float = 0.0) -> dict:
    tool_errors = sum(1 for t in result.trace
                      if isinstance(t.get("result"), dict) and not t["result"].get("ok", True))
    row = {"session_id": session_id, "model": result.model,
           "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
           "cost_usd": round(cost_usd(result.input_tokens, result.output_tokens), 6),
           "stt_ms": round(stt_ms), "agent_ms": round(result.agent_ms), "tts_ms": round(tts_ms),
           "tool_calls": sum(1 for t in result.trace if "tool" in t), "tool_errors": tool_errors,
           "blocked": int(result.blocked)}
    db.execute(f"INSERT INTO turns({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()))
    return row


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


def summary() -> dict:
    rows = db.query("SELECT * FROM turns")
    if not rows:
        return {"turns": 0}
    sessions = {r["session_id"] for r in rows}
    agent = [r["agent_ms"] for r in rows if not r["blocked"]]
    total_cost = sum(r["cost_usd"] for r in rows)
    tool_calls = sum(r["tool_calls"] for r in rows)
    return {
        "turns": len(rows), "conversations": len(sessions),
        "avg_tokens_per_turn": round(sum(r["input_tokens"] + r["output_tokens"] for r in rows) / len(rows)),
        "est_cost_per_conversation_usd": round(total_cost / len(sessions), 5),
        "agent_latency_ms": {"p50": _percentile(agent, 50), "p95": _percentile(agent, 95)},
        "stt_latency_ms_p50": _percentile([r["stt_ms"] for r in rows if r["stt_ms"]], 50),
        "tts_latency_ms_p50": _percentile([r["tts_ms"] for r in rows if r["tts_ms"]], 50),
        "tool_error_rate": round(sum(r["tool_errors"] for r in rows) / tool_calls, 3) if tool_calls else 0.0,
        "blocked_inputs": sum(r["blocked"] for r in rows),
    }


def _mask(data, **kwargs):
    try:
        return json.loads(mask_pii(json.dumps(data, ensure_ascii=False, default=str)))
    except Exception:
        return data


_langfuse_ready: bool | None = None


def tracing_callbacks(session_id: str) -> list:
    """Langfuse callback if keys are set; otherwise nothing. Tracing must never break a request."""
    global _langfuse_ready
    if not (config.LANGFUSE_PUBLIC_KEY and config.LANGFUSE_SECRET_KEY) or _langfuse_ready is False:
        return []
    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler  # Langfuse v3 SDK
        if _langfuse_ready is None:
            Langfuse(mask=_mask)                          # initialise once, with PII masking
            _langfuse_ready = True
        return [CallbackHandler()]
    except Exception as e:
        print(f"Langfuse tracing disabled: {e}")
        _langfuse_ready = False
        return []
