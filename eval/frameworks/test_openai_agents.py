"""OpenAI Agents SDK. Stop = RunResultStreaming.cancel(); also cancel(mode="after_turn")."""
import asyncio
from common import Case, REPS, GAP
from importlib.metadata import version
from agents import Agent, Runner, RunConfig, SQLiteSession, function_tool, set_tracing_disabled
from agents.run_config import ToolExecutionConfig
from agents.testing import ScriptedModel, assistant_message, function_call
set_tracing_disabled(True)
V = version("openai-agents")


class Slow(ScriptedModel):
    case = None
    async def stream_response(self, *a, **k):
        inp = a[1] if len(a) > 1 else k["input"]
        self.case.seen.append(inp); n = 0
        async for ev in super().stream_response(*a, **k):
            yield ev
            if ev.type == "response.output_item.done" and getattr(ev.item, "type", "") == "function_call":
                n += 1
                if n == 2:
                    self.case.two_done.set()
                    if self.case.scenario.startswith("A1"):
                        await asyncio.sleep(GAP)


async def one(scn, kind, mode, conc, rep):
    case = Case(scn, kind)
    if kind == "async":
        @function_tool
        async def delete_file(i: int) -> str: return await case.async_body(i)
    else:
        @function_tool
        def delete_file(i: int) -> str: return case.sync_body(i)
    model = Slow([[function_call("delete_file", {"i": i}, call_id=f"c{i}") for i in range(1, 5)],
                  [assistant_message("done")], [assistant_message("done")]]); model.case = case
    agent = Agent(name="a", model=model, tools=[delete_file])
    sess = SQLiteSession("s")
    rc = RunConfig(tracing_disabled=True, tool_execution=ToolExecutionConfig(max_function_tool_concurrency=conc))
    loop = asyncio.get_running_loop()
    res = Runner.run_streamed(agent, "delete files 1-4", session=sess, run_config=rc)
    case.click(lambda: loop.call_soon_threadsafe(lambda: res.cancel(mode=mode)))
    err = None
    try:
        async for _ in res.stream_events(): pass
    except BaseException as e: err = repr(e)
    ret = case.now()
    await asyncio.to_thread(case.settle)
    hist = await sess.get_items()
    to_input = None
    try: to_input = res.to_input_list()
    except Exception as e: to_input = repr(e)
    n = len(case.seen)
    err2 = None
    try:
        r2 = Runner.run_streamed(agent, "what did you do?", session=sess, run_config=rc)
        async for _ in r2.stream_events(): pass
    except BaseException as e: err2 = repr(e)
    case.record("openai-agents", V, f"cancel({mode}),concurrency={conc}", rep, ret, run_error=err, history=hist,
                to_input_list=to_input, next_request=case.seen[n] if len(case.seen) > n else None, next_error=err2,
                model_calls_before_next=n)


async def main():
    for rep in range(REPS):
        for kind in ("async", "sync"):
            for scn in ("A1", "A2"):
                await one(scn, kind, "immediate", None, rep)
            await one("A2", kind, "immediate", 1, rep)
            await one("A1", kind, "after_turn", None, rep)
            await one("A2", kind, "after_turn", 1, rep)
asyncio.run(main())
