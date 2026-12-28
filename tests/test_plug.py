"""The gate around tools of a loop it does not own, tested with threads and with asyncio, without a model.  python tests/test_plug.py"""
import asyncio
import inspect
import os
import random
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stopgate import PAUSED, RUNNING, STOPPED, Plug, Refused
from stopgate.chat import chat_judge, vote


def world(n=4, cancel=None, slow=0.05):
    files, ran, gate = {f"f{i}" for i in range(n)}, [], Plug(cancel=cancel)

    def delete(path: str) -> str:
        "Delete one file."
        ran.append(path)
        time.sleep(slow)
        files.remove(path)
        return "deleted"
    return files, ran, gate, gate.tool(delete)


def batch(tool, n=4, errors=None):
    """What a framework does with one model message that holds n calls: run them in order, hand errors back to the model."""
    def go():
        for i in range(n):
            try:
                tool(f"f{i}")
            except Refused as e:
                (errors if errors is not None else []).append(str(e))
    t = threading.Thread(target=go)
    t.start()
    return t


def during_first(ran):
    while not ran:
        time.sleep(0.001)


def test_schema_is_kept():
    _, _, gate, tool = world()
    assert tool.__name__ == "delete" and tool.__doc__ == "Delete one file."
    assert str(inspect.signature(tool)) == "(path: str) -> str" and not inspect.iscoroutinefunction(tool)

    async def fetch(url: str, n: int = 1) -> str:
        "Fetch."
        return url * n
    g = gate.tool(fetch)
    assert inspect.iscoroutinefunction(g) and str(inspect.signature(g)) == "(url: str, n: int = 1) -> str"
    assert asyncio.run(g("a", n=2)) == "aa" and gate.log[-1] == {"name": "fetch", "arguments": {"url": "a", "n": 2}, "status": "ok", "result": "aa"}


def test_stop_parks_the_run_and_go_on_resumes_it():
    files, ran, gate, tool = world()
    t = batch(tool)
    during_first(ran)
    out = gate.message("stop", label="stop")
    time.sleep(0.3)
    assert gate.state == STOPPED and ran == ["f0"] and files == {"f1", "f2", "f3"}       # the call that had started finished
    assert "1. delete(path='f0')" in out["say"] and t.is_alive()
    assert "delete(path='f1')" in gate.report().split("Not run")[1]                       # the next call waits at the gate
    assert gate.message("ok go on", label="continue")["run"]
    t.join(5)
    assert ran == ["f0", "f1", "f2", "f3"] and files == set() and gate.held == []         # each call ran once
    assert [r["status"] for r in gate.log] == ["ok"] * 4


def test_wait_then_go_on():
    files, ran, gate, tool = world()
    t = batch(tool)
    during_first(ran)
    assert gate.message("hang on", label="wait")["say"] == "On hold. Nothing is running."
    time.sleep(0.2)
    assert gate.state == PAUSED and ran == ["f0"]
    gate.message("go on", label="continue")
    t.join(5)
    assert ran == ["f0", "f1", "f2", "f3"] and gate.typed == ["hang on", "go on"]


def test_nothing_starts_while_the_judge_reads():
    files, ran, gate, tool = world()
    seen = []

    def slow_judge(typed):
        time.sleep(0.3)
        seen.append(list(ran))                                                             # what had started when the judge was done
        return "continue"
    gate.judge = slow_judge
    t = batch(tool)
    during_first(ran)
    gate.message("looks good")
    t.join(5)
    assert seen == [["f0"]] and ran == ["f0", "f1", "f2", "f3"]


def test_stop_with_the_frameworks_cancel():
    cancelled = []
    files, ran, gate, tool = world(cancel=lambda: cancelled.append(1))
    errors = []
    t = batch(tool, errors=errors)
    during_first(ran)
    out = gate.message("stop", label="stop")
    t.join(5)
    assert cancelled == [1] and ran == ["f0"] and len(errors) == 3 and "stopped" in errors[0]
    assert out["say"].endswith("Not run:\n  nothing") or "delete(path='f1')" in out["say"]
    assert [r["arguments"]["path"] for r in gate.held] == ["f1", "f2", "f3"] and gate.report().count("delete(path=") == 4
    gate.open()
    tool("f1")
    assert ran == ["f0", "f1"]


def test_change_drops_what_waited_and_carries_the_words():
    files, ran, gate, tool = world(cancel=lambda: None)
    errors = []
    t = batch(tool, errors=errors)
    during_first(ran)
    out = gate.message("keep f2, I still need it", label="change")
    t.join(5)
    assert ran == ["f0"] and out["to_model"] == ["keep f2, I still need it"] and out["run"]
    assert len(errors) == 3 and "keep f2" in errors[0]                                      # the model reads the user's words
    gate.open()
    tool("f1"), tool("f3")
    assert files == {"f2"}


def test_async_tools():
    async def main():
        ran, gate = [], Plug()

        async def delete(path: str) -> str:
            ran.append(path)
            await asyncio.sleep(0.05)
            return "deleted"
        tool = gate.tool(delete)
        run = asyncio.gather(*[tool(f"f{i}") for i in range(4)])                           # a framework that runs a batch in parallel
        await asyncio.sleep(0.01)
        started = list(ran)
        await asyncio.to_thread(gate.message, "wait", "wait")
        late = asyncio.ensure_future(tool("f9"))                                           # a call that arrives during the hold
        await asyncio.sleep(0.2)
        assert ran == started and not late.done()
        await asyncio.to_thread(gate.message, "go on", "continue")
        await run, await late
        assert sorted(ran) == ["f0", "f1", "f2", "f3", "f9"] and len(gate.log) == 5
    asyncio.run(main())


def test_random_histories(n=300, seed=0):
    """Whatever the user types and whenever, no call starts unless the gate is open, the log is what ran, and no call runs twice."""
    rng = random.Random(seed)
    for _ in range(n):
        ran, gate, bad = [], Plug(cancel=(lambda: None) if rng.random() < 0.5 else None), []
        inner = gate._pass

        def checked(row, gate=gate, inner=inner, bad=bad):                                  # called with the lock held
            ok = inner(row)
            if ok and (gate.state != RUNNING or gate.refusal):
                bad.append(row)
            return ok
        gate._pass = checked

        def body(path: str, ran=ran) -> str:
            ran.append(path)
            return "ok"
        tool = gate.tool(body)

        def agent():
            for i in range(6):
                try:
                    tool(f"f{i}")
                except Refused:
                    pass
        t = threading.Thread(target=agent)
        t.start()
        for _ in range(rng.randrange(4)):
            gate.message("x", label=rng.choice(["stop", "wait", "unclear", "change", "continue"]))
            if rng.random() < 0.5:
                time.sleep(0.001)
        if gate.state != RUNNING:                                                           # let the run end
            gate.message("go on", label="continue") if gate.refusal is None else gate.open()
        t.join(5)
        assert not t.is_alive() and not bad and len(ran) == len(set(ran))
        assert [r["arguments"]["path"] for r in gate.log] == ran and all(r["status"] == "ok" for r in gate.log)


def test_chat_judge():
    assert vote(["continue", "continue"]) == "continue" and vote(["continue", "change"]) == "change"
    assert vote(["stop", "wait"]) == "wait" and vote(["stop", "continue"]) == "unclear" and vote(["stop", "stop"]) == "stop"
    asked = []

    def chat(messages):                                                                     # a model that always picks "stop", wherever it stands
        asked.append(messages)
        text = messages[1]["content"]
        return next(line[0] for line in text.splitlines() if "wants the work to end now" in line)
    judge = chat_judge(chat, task="tidy the folder")
    assert judge(["that's enough"]) == "stop" and len(asked) == 2 and "that's enough" in asked[0][1]["content"]
    assert "tidy the folder" in asked[0][1]["content"] and asked[0][1]["content"] != asked[1][1]["content"]
    assert chat_judge(lambda m: "I think (E).")(["hmm"]) == "unclear"                         # E is "unclear" in one order and "wait" in the other


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
