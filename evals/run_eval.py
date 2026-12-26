"""Evaluation for the voice agent (uses your real LLM via GROQ_API_KEY or another provider).

Part 1 - single turn:  does the agent pick the right tool and extract the right arguments
                       (relative dates, phone formats) from Urdu / Roman Urdu / English?
Part 2 - scenarios:    complete multi-turn calls. Success is judged on the DATABASE at the end,
                       not on what the agent said: was the right booking made, cancelled, moved,
                       left alone, or handed to a human?

Also reports tokens and estimated cost per conversation, and agent latency (p50/p95).
Run:  python -m evals.run_eval
"""
import json
import os
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from app import config, db, services  # noqa: E402
from app.graph import VoiceAgent  # noqa: E402
from app.observability import cost_usd  # noqa: E402

HERE = Path(__file__).parent
PAUSE = float(os.getenv("EVAL_PAUSE", "1.5"))   # seconds between turns, for free-tier rate limits


def resolve(value):
    today = services.now().date()
    d = {"TODAY": today, "TOMORROW": today + timedelta(days=1), "DAY_AFTER": today + timedelta(days=2)}.get(value)
    return d.isoformat() if d else value


def fresh_db():
    config.DB_PATH = tempfile.mktemp(suffix=".db")


def percentile(vals, p):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(round(p / 100 * (len(vals) - 1))))] if vals else 0


def run_single_turn(agent_factory):
    cases = json.loads((HERE / "single_turn.json").read_text(encoding="utf-8"))
    passed = 0
    print("\nSINGLE-TURN TOOL SELECTION")
    for case in cases:
        fresh_db()
        r = agent_factory().turn(case["id"], case["input"])
        first = next((t for t in r.trace if "tool" in t), None)
        ok = (first["tool"] if first else None) == case["expect_tool"]
        for k, v in case["expect_args"].items():
            got = first["args"].get(k) if first else None
            if k == "phone":
                got = services.normalize_phone(got)
            ok = ok and got == resolve(v)
        passed += ok
        print(f"  {'PASS' if ok else 'FAIL'}  {case['id']:<22} tool={first['tool'] if first else None} "
              f"args={first['args'] if first else {}}")
        time.sleep(PAUSE)
    return passed, len(cases)


def check(expect, blocked_any) -> tuple[bool, str]:
    rows = db.query("SELECT * FROM bookings")
    confirmed = [r for r in rows if r["status"] == "confirmed"]
    if "bookings" in expect:
        for e in expect["bookings"]:
            want = {k: resolve(v) for k, v in e.items()}
            if not any(all(r[k] == v for k, v in want.items()) for r in confirmed):
                return False, f"missing booking {want}; have {[(r['phone'], r['service'], r['date'], r['time']) for r in confirmed]}"
    if expect.get("no_bookings") and confirmed:
        return False, f"unexpected booking(s): {len(confirmed)}"
    if "cancelled_phone" in expect and not any(
            r["status"] == "cancelled" and r["phone"] == expect["cancelled_phone"] for r in rows):
        return False, "booking was not cancelled"
    if expect.get("seed_intact") and (len(confirmed) != len(rows)):
        return False, "seeded booking was changed"
    if expect.get("blocked") and not blocked_any:
        return False, "input was not blocked by the guardrail"
    if expect.get("handoff") and not services.open_handoffs():
        return False, "no handoff created"
    return True, ""


def run_scenarios(agent_factory):
    scenarios = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))
    passed, tokens, costs, turns_used, latencies = 0, [], [], [], []
    print("\nMULTI-TURN SCENARIOS (judged on final database state)")
    for sc in scenarios:
        fresh_db()
        for s in sc.get("seed", []):
            db.execute("INSERT INTO bookings(name, phone, service, date, time) VALUES (?,?,?,?,?)",
                       (s["name"], s["phone"], s["service"], resolve(s["date"]), s["time"]))
        agent = agent_factory()
        conv_in = conv_out = n = 0
        blocked_any = False
        for text in sc["turns"]:
            r = agent.turn(sc["id"], text)
            n += 1
            conv_in, conv_out = conv_in + r.input_tokens, conv_out + r.output_tokens
            blocked_any |= r.blocked
            if not r.blocked:
                latencies.append(r.agent_ms)
            time.sleep(PAUSE)
            ok, _ = check(sc["expect"], blocked_any)
            if ok and not r.awaiting_confirmation:   # goal reached: stop early, like a real caller would
                break
        ok, why = check(sc["expect"], blocked_any)
        passed += ok
        tokens.append(conv_in + conv_out)
        costs.append(cost_usd(conv_in, conv_out))
        turns_used.append(n)
        print(f"  {'PASS' if ok else 'FAIL'}  {sc['id']:<30} turns={n} tokens={conv_in + conv_out}  {why}")
    return passed, len(scenarios), tokens, costs, turns_used, latencies


def main():
    # Make "tomorrow" bookable even when it is a Sunday, so results don't depend on the weekday.
    config.CLOSED_WEEKDAYS = set()
    factory = lambda: VoiceAgent(checkpointer=InMemorySaver())  # noqa: E731

    st_pass, st_total = run_single_turn(factory)
    sc_pass, sc_total, tokens, costs, turns_used, lat = run_scenarios(factory)

    summary = {
        "model": f"{config.LLM_PROVIDER}:{config.LLM_MODEL}",
        "single_turn_accuracy": round(st_pass / st_total, 3),
        "scenario_success_rate": round(sc_pass / sc_total, 3),
        "avg_turns_per_scenario": round(sum(turns_used) / len(turns_used), 2),
        "avg_tokens_per_conversation": round(sum(tokens) / len(tokens)),
        "est_cost_per_conversation_usd": round(sum(costs) / len(costs), 5),
        "agent_latency_ms_p50": round(percentile(lat, 50)),
        "agent_latency_ms_p95": round(percentile(lat, 95)),
    }
    print("\nSUMMARY")
    for k, v in summary.items():
        print(f"  {k:<32} {v}")
    (HERE / "results.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved to {HERE / 'results.json'}")


if __name__ == "__main__":
    main()
