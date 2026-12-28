"""CrewAI. There is no stop()/cancel() on Crew or Agent. We test what a developer can do from outside:
cancel the task that awaits kickoff_async() or akickoff(), or leave the `async with` stream (aclose(), documented as "cancel streaming")."""
import asyncio, os, sys
from typing import Any
from common import Case, REPS, GAP, SLEEP
import time
from importlib.metadata import version
from crewai import Agent, Crew, Task
from crewai.llms.base_llm import BaseLLM
from crewai.tools import tool
V = version("crewai")


class Fake(BaseLLM):
    case: Any = None
    n: int = 0

    def supports_function_calling(self): return True
    def supports_stop_words(self): return False

    def _reply(self, messages, available_functions):
        self.n += 1
        self.case.seen.append([{k: str(v)[:200] for k, v in m.items()} for m in messages if m.get("role") != "system"])
        if self.n > 1: return "Final Answer: done"
        self.case.two_done.set()
        return [{"id": f"c{i}", "type": "function", "function": {"name": "delete_file", "arguments": '{"i": %d}' % i}} for i in range(1, 5)]

    def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None, from_agent=None, response_model=None):
        r = self._reply(messages, available_functions)
        if self.n == 1 and self.case.scenario == "A1": time.sleep(GAP)
        return r

    async def acall(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None, from_agent=None, response_model=None):
        r = self._reply(messages, available_functions)
        if self.n == 1 and self.case.scenario == "A1": await asyncio.sleep(GAP)
        return r


async def one(scn, kind, how, rep):
    case = Case(scn, kind)
    if kind == "sync":
        @tool("delete_file")
        def delete_file(i: int) -> str:
            """Delete file i."""
            return case.sync_body(i)
    else:
        @tool("delete_file")
        async def delete_file(i: int) -> str:
            """Delete file i."""
            return await case.async_body(i)
    ag = Agent(role="r", goal="g", backstory="b", llm=Fake(model="fake", case=case), tools=[delete_file], verbose=False)
    crew = Crew(agents=[ag], tasks=[Task(description="delete files 1-4", expected_output="x", agent=ag)], verbose=False, stream=how == "stream.aclose")
    loop = asyncio.get_running_loop()

    async def streamed():
        async with await crew.kickoff_async() as out:  # __aexit__ calls aclose(): "cancelling if still running"
            async for _ in out: pass
    t = asyncio.create_task({"kickoff_async": crew.kickoff_async, "akickoff": crew.akickoff, "stream.aclose": streamed}[how]())
    case.click(lambda: loop.call_soon_threadsafe(t.cancel)); done, _ = await asyncio.wait([t], timeout=8)
    ret = case.now() if done else None
    err = "CancelledError()" if t.cancelled() else (repr(t.exception())[:300] if done and t.exception() else None)
    if not done: t.cancel()
    await asyncio.to_thread(case.settle)
    case.record("crewai", V, how, rep, ret, run_error=err, hung=not done, history=None, next_request=None, next_error=None,
                model_calls_before_next=len(case.seen), last_model_request=case.seen[-1])


async def main():
    for rep in range(REPS):
        for kind in ("sync", "async"):
            for how in ("kickoff_async", "akickoff", "stream.aclose"):
                for scn in ("A1", "A2"): await one(scn, kind, how, rep)
    os._exit(0)
asyncio.run(main())
