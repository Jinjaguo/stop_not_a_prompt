"""AutoGen AgentChat. Stop = CancellationToken.cancel(); team stop = ExternalTermination.set() ("after the current turn");
asyncio task.cancel() on agent.run is added because the token leaves the run hanging in A2 (HANG s is our limit)."""
import asyncio, os
from common import Case, REPS, GAP
from importlib.metadata import version
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import ExternalTermination, MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_core import CancellationToken, FunctionCall
from autogen_core.models import CreateResult, RequestUsage
from autogen_ext.models.replay import ReplayChatCompletionClient
V = version("autogen-agentchat")
HANG = 6
U = RequestUsage(prompt_tokens=1, completion_tokens=1)
CALLS = [FunctionCall(id=f"c{i}", name="delete_file", arguments='{"i": %d}' % i) for i in range(1, 5)]


class Fake(ReplayChatCompletionClient):
    case = None; n = 0
    def _res(self, messages):
        self.case.seen.append([m.model_dump(mode="json") for m in messages]); self.n += 1
        return CreateResult(finish_reason="function_calls", content=CALLS, usage=U, cached=False) if self.n == 1 else \
            CreateResult(finish_reason="stop", content="done", usage=U, cached=False)
    async def _wait(self, token):
        """A well-behaved client links its pending request to the token, as the OpenAI client does."""
        f = asyncio.ensure_future(asyncio.sleep(0.02))
        if token: token.link_future(f)
        await f
        if self.n == 1:
            self.case.two_done.set()
            if self.case.scenario.startswith("A1"):
                f = asyncio.ensure_future(asyncio.sleep(GAP))
                if token: token.link_future(f)
                await f
    async def create(self, messages, *, cancellation_token=None, **k):
        r = self._res(messages); await self._wait(cancellation_token); return r
    async def create_stream(self, messages, *, cancellation_token=None, **k):
        r = self._res(messages); yield "x"; await self._wait(cancellation_token); yield r


async def one(scn, kind, stop, rep):
    case = Case(scn, kind)
    if kind == "async":
        async def delete_file(i: int) -> str:
            "delete"
            return await case.async_body(i)
    else:
        def delete_file(i: int) -> str:
            "delete"
            return case.sync_body(i)
    m = Fake(["x"], model_info={"vision": False, "function_calling": True, "json_output": False, "family": "unknown", "structured_output": False})
    m.case = case
    ag = AssistantAgent("a", model_client=m, tools=[delete_file], model_client_stream=True, reflect_on_tool_use=True)
    loop = asyncio.get_running_loop(); tok = CancellationToken(); ext = ExternalTermination()
    box = {}
    if stop == "task.cancel":
        runner = lambda: ag.run(task="delete files 1-4"); fn = lambda: loop.call_soon_threadsafe(lambda: box["t"].cancel())
        again = lambda: ag.run(task="what did you do?")
    elif stop == "token":
        runner = lambda: ag.run(task="delete files 1-4", cancellation_token=tok); fn = lambda: loop.call_soon_threadsafe(tok.cancel)
        again = lambda: ag.run(task="what did you do?")
    else:
        team = RoundRobinGroupChat([ag], termination_condition=ext | MaxMessageTermination(6))
        again = lambda: team.run(task="what did you do?")
        if stop == "team-token":
            runner = lambda: team.run(task="delete files 1-4", cancellation_token=tok); fn = lambda: loop.call_soon_threadsafe(tok.cancel)
        else:
            runner = lambda: team.run(task="delete files 1-4"); fn = lambda: loop.call_soon_threadsafe(ext.set)
    box["t"] = asyncio.create_task(runner()); case.click(fn); err = None
    done, _ = await asyncio.wait([box["t"]], timeout=HANG)
    hung = not done; ret = None if hung else case.now()
    if hung: box["t"].cancel(); await asyncio.wait([box["t"]], timeout=2)
    elif box["t"].cancelled(): err = "CancelledError()"
    elif box["t"].exception(): err = repr(box["t"].exception())[:300]
    await asyncio.to_thread(case.settle)
    hist = [x.model_dump(mode="json") for x in await ag.model_context.get_messages()]; n = len(case.seen); err2 = None
    t2 = asyncio.create_task(again()); done, _ = await asyncio.wait([t2], timeout=HANG)
    if not done: err2 = f"next turn still pending after {HANG} s"; t2.cancel()
    elif t2.exception(): err2 = repr(t2.exception())[:300]
    case.record("autogen-agentchat", V, stop, rep, ret, run_error=err, hung=hung, history=hist,
                next_request=case.seen[n] if len(case.seen) > n else None, next_error=err2, model_calls_before_next=n)


async def main():
    for rep in range(REPS):
        for kind in ("async", "sync"):
            for scn in ("A1", "A2"):
                for stop in ("token", "task.cancel", "team-token", "team-ExternalTermination"): await one(scn, kind, stop, rep)
    os._exit(0)  # hung runs cannot be cancelled, so do not wait for them
asyncio.run(main())
