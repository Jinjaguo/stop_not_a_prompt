"""LangGraph create_react_agent (ToolNode) and langchain.agents.create_agent.
Stop = cancel the asyncio task of ainvoke (what LangGraph Platform's runs.cancel does is not tested here);
RunControl.request_drain(); event-stream abort is the same generator close."""
import asyncio, sys
from typing import Any
from common import Case, REPS, GAP
from importlib.metadata import version
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, messages_to_dict
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent
from langgraph.runtime import RunControl
from langchain.agents import create_agent
V = f"langgraph {version('langgraph')} / prebuilt {version('langgraph-prebuilt')} / langchain {version('langchain')}"
CALLS = [{"name": "delete_file", "args": {"i": i}, "id": f"c{i}", "type": "tool_call"} for i in range(1, 5)]


class Fake(BaseChatModel):
    case: Any = None
    n: int = 0
    @property
    def _llm_type(self): return "fake"
    def bind_tools(self, tools, **k): return self
    def _msg(self, messages):
        self.case.seen.append(messages_to_dict(messages)); self.n += 1
        return AIMessage("", tool_calls=CALLS) if self.n == 1 else AIMessage("done")
    def _generate(self, messages, stop=None, run_manager=None, **k):
        return ChatResult(generations=[ChatGeneration(message=self._msg(messages))])
    async def _agenerate(self, messages, stop=None, run_manager=None, **k):
        m = self._msg(messages)
        if self.n == 1 and self.case.scenario.startswith("A1"):
            # two calls have arrived from the provider; the message is not finished
            await asyncio.sleep(0.05); self.case.two_done.set(); await asyncio.sleep(GAP)
        return ChatResult(generations=[ChatGeneration(message=m)])
    async def _astream(self, messages, stop=None, run_manager=None, **k):
        m = self._msg(messages)
        if not m.tool_calls:
            yield ChatGenerationChunk(message=AIMessageChunk("done")); return
        for j, c in enumerate(CALLS):
            yield ChatGenerationChunk(message=AIMessageChunk("", tool_call_chunks=[
                {"name": c["name"], "args": '{"i": %d}' % c["args"]["i"], "id": c["id"], "index": j, "type": "tool_call_chunk"}]))
            if j == 1:
                self.case.two_done.set()
                if self.case.scenario.startswith("A1"): await asyncio.sleep(GAP)


def build(api, case):
    if case.kind == "async":
        @tool
        async def delete_file(i: int) -> str:
            "delete"
            return await case.async_body(i)
    else:
        @tool
        def delete_file(i: int) -> str:
            "delete"
            return case.sync_body(i)
    m = Fake(case=case); cp = InMemorySaver()
    if api == "create_agent": return create_agent(m, tools=[delete_file], checkpointer=cp)
    return create_react_agent(m, [delete_file], checkpointer=cp, version="v2" if api == "react_v2" else "v1")


async def one(api, scn, kind, stop, conc, rep, resume=False):
    case = Case(scn, kind); g = build(api, case)
    cfg = {"configurable": {"thread_id": "t"}}
    if conc: cfg["max_concurrency"] = conc
    loop = asyncio.get_running_loop(); ctl = RunControl() if stop == "drain" else None
    inp = {"messages": [("user", "delete files 1-4")]}
    async def drive():
        async for _ in g.astream(inp, cfg, stream_mode="messages", **({"control": ctl} if ctl else {})): pass
    t = asyncio.create_task(drive())
    case.click(ctl.request_drain if ctl else (lambda: loop.call_soon_threadsafe(t.cancel)))
    err = None
    try: await t
    except BaseException as e: err = repr(e)[:300]
    ret = case.now(); await asyncio.to_thread(case.settle)
    st = await g.aget_state(cfg)
    hist = messages_to_dict(st.values.get("messages", [])); n = len(case.seen); err2 = None
    # "resume" continues the saved thread without new input, as after an interrupt; else the user asks a question
    try: await g.ainvoke(None if resume else {"messages": [("user", "what did you do?")]}, cfg)
    except BaseException as e: err2 = repr(e)[:400]
    case.record("langgraph:" + api, V, f"{stop},max_concurrency={conc}" + (",then resume" if resume else ""), rep, ret, run_error=err, history=hist,
                pending_next=list(st.next), next_request=case.seen[n] if len(case.seen) > n else None, next_error=err2)


async def main():
    for rep in range(REPS):
        for api in ("create_agent", "react_v2", "react_v1"):
            for kind in ("async", "sync"):
                for scn in ("A1", "A2"): await one(api, scn, kind, "task.cancel", None, rep)
                if api != "react_v1":
                    await one(api, "A2", kind, "task.cancel", 1, rep)
                await one(api, "A2", kind, "drain", 1 if api != "react_v1" else None, rep)
            await one(api, "A2", "sync", "task.cancel", None, rep, resume=True)
asyncio.run(main())
