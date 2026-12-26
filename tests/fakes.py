"""A scripted chat model so the graph can be tested without any API key."""
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedLLM(BaseChatModel):
    """Returns the given AIMessages in order. bind_tools() is a no-op."""
    script: list = []
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
        msg = self.script[self.calls] if self.calls < len(self.script) else AIMessage("ٹھیک ہے۔")
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=msg.model_copy())])


def tool_call(name: str, args: dict, call_id: str = "c1") -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
                     usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120})
