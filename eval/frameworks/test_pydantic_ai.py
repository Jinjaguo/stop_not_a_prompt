"""PydanticAI. Stop = AgentRun.cancel() (thread-safe). Typed message = AgentRun.enqueue("stop")."""
import asyncio
from common import Case, REPS, GAP
from importlib.metadata import version
from pydantic_ai import Agent
from pydantic_ai.exceptions import RunCancelled
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
V = version("pydantic-ai-slim")


def brief(ms): return [{"kind": m["kind"], "state": m.get("state"), "parts": [
    {k: p.get(k) for k in ("part_kind", "tool_call_id", "content", "outcome") if p.get(k) is not None} for p in m["parts"]]}
    for m in ModelMessagesTypeAdapter.dump_python(ms, mode="json")]


async def one(scn, kind, stop, mode, rep):
    case = Case(scn, kind); state = {"n": 0}
    async def stream(messages, info):
        case.seen.append(brief(messages)); state["n"] += 1
        if state["n"] > 1: yield "done"; return
        for j in range(4):
            yield {j: DeltaToolCall(name="delete_file", json_args='{"i": %d}' % (j + 1), tool_call_id=f"c{j+1}")}
            if j == 1:
                case.two_done.set()
                if scn.startswith("A1"): await asyncio.sleep(GAP)
    ag = Agent(FunctionModel(stream_function=stream))
    if kind == "async":
        @ag.tool_plain
        async def delete_file(i: int) -> str: return await case.async_body(i)
    else:
        @ag.tool_plain
        def delete_file(i: int) -> str: return case.sync_body(i)
    err, hist = None, None
    async def drive():
        async with ag.iter("delete files 1-4") as run:
            case.click(run.cancel if stop == "cancel" else (lambda: run.enqueue("stop")))
            async for node in run:
                if Agent.is_model_request_node(node):
                    async with node.stream(run.ctx) as s:
                        async for _ in s: pass
            return run.all_messages()
    try:
        with ag.parallel_tool_call_execution_mode(mode): hist = await drive()
    except RunCancelled as e: err = repr(e); hist = e.all_messages()
    except BaseException as e: err = repr(e)
    ret = case.now(); await asyncio.to_thread(case.settle)
    n = len(case.seen); err2 = None
    if stop == "enqueue":
        nxt = case.seen[1]
    else:
        try: 
            async with ag.run_stream("what did you do?", message_history=hist) as r: await r.get_output()
        except BaseException as e: err2 = repr(e)[:400]
        nxt = case.seen[n] if len(case.seen) > n else None
    case.record("pydantic-ai", V, f"{stop},{mode}", rep, ret, run_error=err, history=brief(hist) if hist else None,
                next_request=nxt, next_error=err2, model_calls_before_next=n)


async def main():
    for rep in range(REPS):
        for kind in ("async", "sync"):
            for scn in ("A1", "A2"): await one(scn, kind, "cancel", "parallel", rep)
            await one("A2", kind, "cancel", "sequential", rep)
            await one("B", kind, "enqueue", "sequential", rep)
            await one("B", kind, "enqueue", "parallel", rep)
asyncio.run(main())
