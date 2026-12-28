"""OpenHands SDK. Stops: conversation.interrupt() during arun() and during run(); conversation.pause(). Typed: send_message("stop").
Tool executors are sync only. The default is tool_concurrency_limit=1 (one call after the other)."""
import asyncio, json, logging, os, sys, tempfile, threading, time
os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")
from typing import Any
from common import Case, REPS, GAP
from importlib.metadata import version
from openhands.sdk import Agent, LocalConversation, Tool
from openhands.sdk.llm import Message, MessageToolCall, TextContent
from openhands.sdk.testing import TestLLM
from openhands.sdk.tool.tool import DeclaredResources
from openhands.sdk.tool import Action, Observation, ToolDefinition, ToolExecutor, register_tool
from pydantic import PrivateAttr
logging.disable(logging.CRITICAL)
V = version("openhands-sdk")
CUR = {}


class DelAction(Action):
    i: int


class DelObservation(Observation):
    pass


class DelExecutor(ToolExecutor):
    def __call__(self, action, conversation=None):
        return DelObservation.from_text(CUR["case"].sync_body(action.i))


class DeleteFileTool(ToolDefinition[DelAction, DelObservation]):
    def declared_resources(self, action):  # each call touches another file, so concurrency=4 really runs 4 at once
        return DeclaredResources(keys=(f"file:/f{action.i}",), declared=True)

    @classmethod
    def create(cls, conv_state=None, **k):
        return [cls(description="delete", action_type=DelAction, observation_type=DelObservation, executor=DelExecutor())]


register_tool("DeleteFileTool", DeleteFileTool)


def brief(msgs):
    out = []
    for m in msgs:
        if m.role == "system": continue
        t = " ".join(c.text for c in m.content if isinstance(c, TextContent))[:300]
        out.append({"role": m.role, "text": t, "calls": [c.id for c in m.tool_calls or []], "for": m.tool_call_id})
    return out


class Fake(TestLLM):
    _n: int = PrivateAttr(default=0)

    def _before(self, messages):
        CUR["case"].seen.append(brief(messages)); self._n += 1
        if self._n == 1: CUR["case"].two_done.set()
        return self._n == 1 and CUR["case"].scenario.startswith("A1")

    def completion(self, messages, *a, **k):
        if self._before(messages): time.sleep(GAP)
        return super().completion(messages, *a, **k)

    async def acompletion(self, messages, *a, **k):
        wait, r = self._before(messages), TestLLM.completion(self, messages)  # take the scripted reply first: a cancelled one must not come back
        if wait: await asyncio.sleep(GAP)
        return r


def one(scn, how, stop, limit, rep):
    case = CUR["case"] = Case(scn, "sync")
    calls = [MessageToolCall(id=f"c{i}", name="delete_file", arguments=json.dumps({"i": i}), origin="completion") for i in range(1, 5)]
    say = lambda t: Message(role="assistant", content=[TextContent(text=t)])
    llm = Fake.from_messages([Message(role="assistant", content=[TextContent(text="")], tool_calls=calls)] + [say("done")] * 4)
    ag = Agent(llm=llm, tools=[Tool(name="DeleteFileTool")], include_default_tools=[], tool_concurrency_limit=limit)
    c = LocalConversation(agent=ag, workspace=tempfile.mkdtemp(dir=sys.argv[1]), visualizer=None)
    go = (lambda: asyncio.run(c.arun())) if how == "arun" else c.run
    c.send_message("delete files 1-4")
    case.click({"interrupt": c.interrupt, "pause": c.pause, "send_message": lambda: c.send_message("stop")}[stop]); err = None
    try: go()
    except BaseException as e: err = repr(e)[:300]
    ret = case.now(); case.settle()
    evs = [f"{type(e).__name__}/{e.source}: {str(getattr(e, 'error', '') or '')}" for e in c.state.events][1:]
    n = len(case.seen); err2 = None; status = str(c.state.execution_status)
    if stop != "send_message":
        c.send_message("what did you do?")
        try: go()
        except BaseException as e: err2 = repr(e)[:300]
    k = 1 if stop == "send_message" else n
    case.record("openhands-sdk", V, f"{how}+{stop},concurrency={limit}", rep, ret, run_error=err, status=status, history=evs,
                next_request=case.seen[k] if len(case.seen) > k else None, next_error=err2, model_calls_before_next=n)
    c.close()


for rep in range(REPS):
    for how in ("arun", "run"):
        for scn in ("A1", "A2"): one(scn, how, "interrupt", 1, rep)
        one("A2", how, "interrupt", 4, rep)
        one("A2", how, "pause", 1, rep)
        one("B", how, "send_message", 1, rep)
    one("A1", "arun", "pause", 1, rep)
os._exit(0)
