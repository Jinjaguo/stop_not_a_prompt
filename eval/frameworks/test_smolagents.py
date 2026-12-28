"""smolagents ToolCallingAgent. Stop = agent.interrupt() (a flag). Tools are sync only."""
import threading, time
from common import Case, REPS, GAP
from importlib.metadata import version
from smolagents import ToolCallingAgent, tool
from smolagents.models import (ChatMessage, ChatMessageStreamDelta, ChatMessageToolCall, ChatMessageToolCallFunction,
                               ChatMessageToolCallStreamDelta, Model, TokenUsage)
V = version("smolagents")


class Fake(Model):
    def __init__(self, case): super().__init__(model_id="fake"); self.case, self.n = case, 0
    def _see(self, messages):
        self.case.seen.append([{"role": str(getattr(m.role, "value", m.role)), "content": str(m.content)[:600]} for m in messages][1:])
        self.n += 1
    def _calls(self):
        return [("delete_file", i) for i in range(1, 5)] if self.n == 1 else [("final_answer", None)]
    def generate(self, messages, **k):
        self._see(messages)
        return ChatMessage(role="assistant", content="", token_usage=TokenUsage(1, 1), tool_calls=[
            ChatMessageToolCall(id=f"c{self.n}{j}", type="function", function=ChatMessageToolCallFunction(
                name=nm, arguments={"i": i} if i else {"answer": "done"})) for j, (nm, i) in enumerate(self._calls())])
    def generate_stream(self, messages, **k):
        self._see(messages)
        for j, (nm, i) in enumerate(self._calls()):
            yield ChatMessageStreamDelta(tool_calls=[ChatMessageToolCallStreamDelta(index=j, id=f"c{self.n}{j}", type="function",
                function=ChatMessageToolCallFunction(name=nm, arguments='{"i": %d}' % i if i else '{"answer": "done"}'))])
            if i == 2:
                self.case.two_done.set()
                if self.case.scenario.startswith("A1"): time.sleep(GAP)


def one(scn, threads, rep):
    case = Case(scn, "sync")
    @tool
    def delete_file(i: int) -> str:
        """Delete a file.

        Args:
            i: number
        """
        return case.sync_body(i)
    a = ToolCallingAgent(tools=[delete_file], model=Fake(case), max_tool_threads=threads, stream_outputs=True, verbosity_level=0)
    case.click(a.interrupt); err = None
    try: a.run("delete files 1-4")
    except BaseException as e: err = repr(e)
    ret = case.now(); case.settle(); n = len(case.seen); err2 = None
    hist = [{"role": str(getattr(m.role, "value", m.role)), "content": str(m.content)[:600]} for m in a.write_memory_to_messages()][1:]
    try: a.run("what did you do?", reset=False)
    except BaseException as e: err2 = repr(e)
    case.record("smolagents", V, f"interrupt(),max_tool_threads={threads}", rep, ret, run_error=err, history=hist,
                next_request=case.seen[n] if len(case.seen) > n else None, next_error=err2, model_calls_before_next=n)

for rep in range(REPS):
    one("A1", None, rep); one("A2", None, rep); one("A1", 1, rep); one("A2", 1, rep)
