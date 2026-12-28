"""LangGraph: create_react_agent with a scripted chat model."""
from importlib.metadata import version
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, messages_to_dict
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool as as_tool
from langgraph.prebuilt import create_react_agent

NAME, VERSION, KINDS = "LangGraph", version("langgraph"), ("sync", "async")
ROUNDS = {1: (1, 2), 2: (3, 4)}    # the scripted model: two calls, two more calls, then "done"
CALL = lambda i: {"name": "delete_file", "args": {"i": i}, "id": f"c{i}", "type": "tool_call"}


class Scripted(BaseChatModel):
    seen: Any = None

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **k):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **k):
        self.seen.append(str(messages_to_dict(messages)))
        todo = ROUNDS.get(len(self.seen))
        m = AIMessage("", tool_calls=[CALL(i) for i in todo]) if todo else AIMessage("done")
        return ChatResult(generations=[ChatGeneration(message=m)])


async def run(tool, seen, ctl):
    agent = create_react_agent(Scripted(seen=seen), [as_tool(tool)])
    out = await agent.ainvoke({"messages": [("user", "delete files 1-4")]}, {"max_concurrency": 1})
    return out["messages"][-1].content
