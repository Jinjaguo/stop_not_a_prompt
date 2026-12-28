"""Google ADK. Stop = Runner.run_async(abort_signal=asyncio.Event()); second way = cancel the consuming task."""
import asyncio
from typing import Any
from common import Case, REPS, GAP
from importlib.metadata import version
from google.adk.agents import LlmAgent
from google.adk.agents.run_config import RunConfig, StreamingMode, ToolThreadPoolConfig
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
V = version("google-adk")


def brief(contents):
    out = []
    for c in contents:
        for p in (c.parts or []) if c else []:
            if p.function_call: out.append(f"{c.role}: CALL {p.function_call.id} {p.function_call.args}")
            elif p.function_response: out.append(f"{c.role}: RESULT {p.function_response.id} {p.function_response.response}")
            elif p.text: out.append(f"{c.role}: {p.text}")
    return out


class Fake(BaseLlm):
    case: Any = None
    n: int = 0
    async def generate_content_async(self, req, stream=False):
        self.case.seen.append(brief(req.contents)); self.n += 1
        if self.n > 1:
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="done")])); return
        parts = [types.Part(function_call=types.FunctionCall(id=f"c{i}", name="delete_file", args={"i": i})) for i in range(1, 5)]
        for j in (0, 1):
            yield LlmResponse(content=types.Content(role="model", parts=[parts[j]]), partial=True)
        self.case.two_done.set()
        if self.case.scenario.startswith("A1"): await asyncio.sleep(GAP)
        yield LlmResponse(content=types.Content(role="model", parts=parts), partial=False)


async def one(scn, kind, stop, pool, rep):
    case = Case(scn, kind)
    if kind == "async":
        async def delete_file(i: int) -> str:
            "delete"
            return await case.async_body(i)
    else:
        def delete_file(i: int) -> str:
            "delete"
            return case.sync_body(i)
    ss = InMemorySessionService()
    ag = LlmAgent(name="a", model=Fake(model="fake", case=case), tools=[delete_file])
    r = Runner(app_name="app", agent=ag, session_service=ss)
    s = await ss.create_session(app_name="app", user_id="u")
    sig = asyncio.Event(); loop = asyncio.get_running_loop()
    rc = RunConfig(streaming_mode=StreamingMode.SSE, tool_thread_pool_config=ToolThreadPoolConfig(max_workers=pool) if pool else None)
    async def drive(text, **k):
        async for _ in r.run_async(user_id="u", session_id=s.id, run_config=rc,
                                   new_message=types.Content(role="user", parts=[types.Part(text=text)]), **k): pass
    t = asyncio.create_task(drive("delete files 1-4", abort_signal=sig))
    case.click(lambda: loop.call_soon_threadsafe(sig.set if stop == "abort_signal" else t.cancel)); err = None
    try: await t
    except BaseException as e: err = repr(e)[:300]
    ret = case.now(); await asyncio.to_thread(case.settle)
    sess = await ss.get_session(app_name="app", user_id="u", session_id=s.id)
    hist = [f"{e.author}/{e.error_code}: {b}" for e in sess.events for b in (brief([e.content]) or [""])]
    n = len(case.seen); err2 = None
    try: await drive("what did you do?")
    except BaseException as e: err2 = repr(e)[:300]
    case.record("google-adk", V, f"{stop},tool_thread_pool={pool}", rep, ret, run_error=err, history=hist,
                next_request=case.seen[n] if len(case.seen) > n else None, next_error=err2, model_calls_before_next=n)


async def main():
    for rep in range(REPS):
        for stop in ("abort_signal", "task.cancel"):
            for kind in ("async", "sync"):
                for scn in ("A1", "A2"): await one(scn, kind, stop, None, rep)
            for w in (4, 1): await one("A2", "sync", stop, w, rep)
asyncio.run(main())
