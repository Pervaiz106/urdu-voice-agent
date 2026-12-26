"""The agent, built as a LangGraph state graph.

    START → guard ──blocked──→ END
              │
              ▼
            agent ──no tools──→ END
              │  ▲
     read     │  │
     tools    ▼  │
     ┌──── route ─┴─────────┐
     ▼                      ▼ write tools (book / cancel / reschedule)
   tools ◀──────────── confirm  ← pauses with interrupt() until the caller answers

Why this shape:
- guard:   injection / oversized input is stopped before any LLM call (and any cost).
- confirm: write actions need the caller's explicit "yes". This is enforced by the graph,
           not requested in the prompt, so a model mistake cannot change data.
- memory:  a checkpointer saves state per session (thread_id), so a conversation survives
           restarts and can pause mid-confirmation.
- single agent on purpose: one domain, eight tools. Multi-agent would add latency and
  hand-off failure modes without improving a booking call.
"""
import json
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from . import config, guardrails, services
from .tools import ALL_TOOLS, TOOLS_BY_NAME, WRITE_TOOLS

SYSTEM_PROMPT = """You are the phone receptionist for {clinic}.
Today is {today}. Current time is {time} (Pakistan time).

Language and style
- Callers speak Urdu, Roman Urdu, English, or a mix. Reply in Urdu script (اردو) unless the caller
  speaks only English; then reply in English.
- Replies are spoken aloud: 1-2 short sentences, no lists, no emojis, no markdown.
- Say times naturally ("تین بجے", "ساڑھے گیارہ بجے"), not "15:00".

Dates and times
- "aaj"/آج = today, "kal"/کل = tomorrow (always the future for bookings), "parson"/پرسوں = day after tomorrow.
- The clinic works 10:00-18:00, so "3 baje" means 15:00 and "11 baje" means 11:00. Tools need YYYY-MM-DD and HH:MM.

How to work
- To book you need: name, phone number, service, date and time. Ask only for what is missing, one thing at a time.
- Check availability before suggesting times. Never invent slots, prices or clinic facts; use the tools.
- For book_appointment, cancel_booking and reschedule_booking: call the tool as soon as you have the details.
  Do not ask "shall I book?" yourself. The system reads the details back and asks the caller to confirm.
- If a tool result says the caller declined or was unclear, ask what they would like to change.
- After a successful booking, tell the caller their booking number.
- If a tool returns an error, explain it simply and offer the next best option.
- Severe pain, swelling, bleeding, complaints, or a request for a person: call transfer_to_human.
- You only help with this clinic. Politely decline anything else.
"""


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    confirmation: dict | None   # {"decision": "yes" | "no" | "unclear", "answer": str}
    blocked: bool


def build_graph(llm):
    """llm: a chat model with ALL_TOOLS bound (see llm.make_agent_llm)."""

    def guard(state: State) -> dict:
        allowed, reply = guardrails.screen_input(str(state["messages"][-1].content))
        if allowed:
            return {"blocked": False}
        return {"blocked": True, "messages": [AIMessage(reply, name="guardrail")]}

    def agent(state: State) -> dict:
        n = services.now()
        system = SystemMessage(SYSTEM_PROMPT.format(
            clinic=config.CLINIC_NAME, today=n.strftime("%A, %Y-%m-%d"), time=n.strftime("%H:%M")))
        return {"messages": [llm.invoke([system] + state["messages"])]}

    def route(state: State) -> str:
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None):
            return END
        return "confirm" if any(c["name"] in WRITE_TOOLS for c in last.tool_calls) else "tools"

    def confirm(state: State) -> dict:
        writes = [c for c in state["messages"][-1].tool_calls if c["name"] in WRITE_TOOLS]
        question = guardrails.describe_action(writes[0]["name"], writes[0]["args"])
        answer = interrupt({"question": question,
                            "actions": [{"tool": c["name"], "args": c["args"]} for c in writes]})
        return {"confirmation": {"decision": guardrails.classify_confirmation(answer), "answer": answer}}

    def run_tools(state: State, config: RunnableConfig) -> dict:  # noqa: F811 (LangGraph injects by name)
        session_id = config.get("configurable", {}).get("thread_id", "")
        conf = state.get("confirmation")
        out = []
        for call in state["messages"][-1].tool_calls:
            name, args = call["name"], call.get("args") or {}
            if name in WRITE_TOOLS and (not conf or conf["decision"] != "yes"):
                why = "declined" if conf and conf["decision"] == "no" else "did not clearly confirm"
                result = {"ok": False, "error": f"Not done: the caller {why}. Ask what they would like to change."}
            elif name == "transfer_to_human":
                result = services.transfer_to_human(args.get("reason", ""), args.get("phone", ""), session_id)
            elif name in TOOLS_BY_NAME:
                try:
                    result = TOOLS_BY_NAME[name].invoke(args)
                except Exception as e:  # bad arguments from the model → tell it, don't crash
                    result = {"ok": False, "error": f"Invalid arguments: {str(e)[:200]}"}
            else:
                result = {"ok": False, "error": f"Unknown tool {name}"}
            out.append(ToolMessage(json.dumps(result, ensure_ascii=False), tool_call_id=call["id"], name=name))
        if conf:  # keep the caller's actual words in the history (they may contain changes)
            out.append(HumanMessage(conf["answer"]))
        return {"messages": out, "confirmation": None}

    g = StateGraph(State)
    g.add_node("guard", guard)
    g.add_node("agent", agent)
    g.add_node("confirm", confirm)
    g.add_node("tools", run_tools)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", lambda s: END if s["blocked"] else "agent", ["agent", END])
    g.add_conditional_edges("agent", route, ["tools", "confirm", END])
    g.add_edge("confirm", "tools")
    g.add_edge("tools", "agent")
    return g


# ---------- the public interface used by the API, UI and evals ----------

@dataclass
class TurnResult:
    reply: str
    awaiting_confirmation: bool = False
    blocked: bool = False
    trace: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    agent_ms: float = 0.0


def _sqlite_checkpointer():
    from langgraph.checkpoint.sqlite import SqliteSaver
    return SqliteSaver(sqlite3.connect(config.CHECKPOINT_DB, check_same_thread=False))


class VoiceAgent:
    def __init__(self, llm=None, checkpointer=None):
        if llm is None:
            from .llm import make_agent_llm
            llm = make_agent_llm(ALL_TOOLS)
        self.graph = build_graph(llm).compile(checkpointer=checkpointer or _sqlite_checkpointer())

    def _pending_interrupt(self, cfg) -> bool:
        snap = self.graph.get_state(cfg)
        return any(task.interrupts for task in snap.tasks)

    def turn(self, session_id: str, text: str, callbacks: list | None = None) -> TurnResult:
        cfg = {"configurable": {"thread_id": session_id}, "recursion_limit": config.RECURSION_LIMIT,
               "callbacks": callbacks or [], "metadata": {"session_id": session_id}}
        t0 = time.perf_counter()
        before = len(self.graph.get_state(cfg).values.get("messages", []))
        if self._pending_interrupt(cfg):
            inp = Command(resume=text)                      # caller is answering "confirm?"
            before -= 1                                     # include the tool-call message in this turn's trace
        else:
            inp = {"messages": [HumanMessage(text)], "confirmation": None}
        try:
            out = self.graph.invoke(inp, cfg)
        except GraphRecursionError:
            return TurnResult("معذرت، ابھی مسئلہ ہو رہا ہے۔ میں آپ کو عملے سے ملا دیتی ہوں۔",
                              trace=[{"error": "recursion limit"}], agent_ms=(time.perf_counter() - t0) * 1000)

        new = out["messages"][before:]
        result = TurnResult(reply="", agent_ms=(time.perf_counter() - t0) * 1000, blocked=bool(out.get("blocked")))
        results_by_id = {m.tool_call_id: m.content for m in new if isinstance(m, ToolMessage)}
        for m in new:
            if isinstance(m, AIMessage):
                usage = m.usage_metadata or {}
                result.input_tokens += usage.get("input_tokens", 0)
                result.output_tokens += usage.get("output_tokens", 0)
                result.model = m.response_metadata.get("model_name", result.model) if m.response_metadata else result.model
                for c in m.tool_calls:
                    raw = results_by_id.get(c["id"])
                    result.trace.append({"tool": c["name"], "args": c["args"],
                                         "result": json.loads(raw) if raw else "awaiting confirmation"})
        if result.blocked:
            result.trace.append({"guardrail": "input blocked"})

        if out.get("__interrupt__"):
            result.reply = out["__interrupt__"][0].value["question"]
            result.awaiting_confirmation = True
        else:
            last = next((m for m in reversed(out["messages"]) if isinstance(m, AIMessage)), None)
            result.reply = guardrails.sanitize_reply(str(last.content) if last else "") or "جی، میں آپ کی کیا مدد کر سکتی ہوں؟"
        return result
