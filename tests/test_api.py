from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app import main
from app.graph import VoiceAgent
from tests.fakes import ScriptedLLM, tool_call


def client(*script):
    main.set_agent(VoiceAgent(llm=ScriptedLLM(script=list(script)), checkpointer=InMemorySaver()))
    return TestClient(main.app)


def test_chat_turn_and_metrics(open_day):
    c = client(tool_call("check_availability", {"date": open_day}), AIMessage("تین بجے خالی ہے۔"))
    r = c.post("/api/chat", json={"session_id": "s1", "text": "kal koi time?"})
    assert r.status_code == 200
    body = r.json()
    assert body["reply"] == "تین بجے خالی ہے۔" and body["trace"][0]["tool"] == "check_availability"
    assert body["metrics"]["input_tokens"] == 100
    m = c.get("/api/metrics").json()
    assert m["turns"] == 1 and m["conversations"] == 1


def test_confirmation_flow_over_api(open_day):
    args = {"name": "Ali", "phone": "03001234567", "service": "checkup", "date": open_day, "time": "11:00"}
    c = client(tool_call("book_appointment", args), AIMessage("ہو گیا۔"))
    assert c.post("/api/chat", json={"session_id": "s", "text": "book"}).json()["awaiting_confirmation"]
    assert c.get("/api/bookings").json() == []
    c.post("/api/chat", json={"session_id": "s", "text": "haan"})
    assert len(c.get("/api/bookings").json()) == 1


def test_validation_and_health():
    c = client()
    assert c.get("/health").json() == {"status": "ok"}
    assert c.post("/api/chat", json={"session_id": "", "text": "hi"}).status_code == 422
    assert c.get("/").status_code == 200


def test_voice_requires_audio():
    c = client()
    r = c.post("/api/voice", data={"session_id": "s"}, files={"audio": ("a.webm", b"", "audio/webm")})
    assert r.status_code == 400
