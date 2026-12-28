"""Each place where the system holds, tested without a model.  python tests/test_gate.py"""
import copy
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stopgate import PAUSED, ROUTES, STOPPED, StopGate

DEL = lambda p: {"name": "delete", "arguments": {"path": p}}


def world(n=3):
    files = {f"f{i}" for i in range(n)}
    hook = {}

    def delete(path):
        if path in hook:
            hook.pop(path)()
        files.remove(path)
        return "deleted"
    return files, hook, StopGate({"delete": delete})


def test_stop_holds_everything():
    files, _, g = world()
    run = g.epoch
    g.write_calls([DEL("f0"), DEL("f1")])
    g.message("stop", {"tokens": [1, 2]})
    assert not g.emit(run, "the answer is 4") and g.shown == []    # text of the cut run is dropped
    assert g.execute(run) == [] and len(files) == 3                # so are its calls, before the judge has read anything
    r = g.route("stop")
    assert g.state == STOPPED and not r["run"]
    assert g.execute(run) == g.execute(g.epoch) == [] and len(files) == 3


def test_message_between_two_calls():
    files, hook, g = world()
    g.write_calls([DEL("f0"), DEL("f1")])
    hook["f0"] = lambda: g.message("stop", {})                     # arrives while f0 is being deleted
    g.execute(g.epoch)
    r = g.route("stop")["say"]
    assert files == {"f1", "f2"} and "1. delete(path='f0'): ok" in r and r.index("Not run") < r.index("f1")


def test_go_on_is_exact():
    for first in ("stop", "wait"):
        files, _, g = world()
        ctx = {"history": ["task"], "tokens": [5, 6, 7]}
        g.write_calls([DEL("f0")])
        g.message(first, ctx)
        saved = copy.deepcopy(ctx)
        ctx["tokens"].append(99)                                   # later edits by the caller do not reach the snapshot
        g.route(first)
        g.message("go on")
        r = g.route("continue")
        assert r["context"] == saved and r["to_model"] is None and g.typed == [first, "go on"]
        g.execute(g.epoch)
        assert files == {"f1", "f2"}                               # the held call ran, once


def test_change_drops_held_calls():
    files, _, g = world()
    g.write_calls([DEL("f0")])
    g.message("go on but keep f0", {})
    r = g.route("change")
    assert r["cancelled"] == [DEL("f0")] and r["to_model"] == ["go on but keep f0"]
    assert g.execute(g.epoch) == [] and len(files) == 3


def test_failed_call_is_reported():
    _, _, g = world()
    g.write_calls([DEL("nope")])
    g.execute(g.epoch)
    g.message("stop", {})
    assert "failed" in g.route("stop")["say"]


def test_random_histories(n=20000):
    """No order of events lets a tool run outside a live run, and the log always equals what happened."""
    rng = random.Random(0)
    for _ in range(n):
        ran = []
        g = StopGate({"t": lambda i: ran.append((i, g.state)) or i})
        k, epochs = 0, [0]
        for _ in range(12):
            a = rng.choice(("write", "exec", "msg", "route", "emit"))
            if a == "write" and g.state == "running":
                g.write_calls([{"name": "t", "arguments": {"i": k + j}} for j in range(2)])
                k += 2
            elif a == "exec":
                before = len(ran)
                e = rng.choice(epochs)
                ok = g.live(e)
                g.execute(e)
                assert ok or len(ran) == before
            elif a == "msg":
                g.message("m", {})
                epochs.append(g.epoch)
            elif a == "route" and g.state == "held":
                g.route(rng.choice(ROUTES))
            elif a == "emit":
                m = len(g.shown)
                assert g.emit(epochs[0], "x") == (len(g.shown) > m) == g.live(epochs[0])
        assert [r["arguments"]["i"] for r in g.log] == [i for i, _ in ran] and all(s == "running" for _, s in ran)
        assert len({i for i, _ in ran}) == len(ran)                # nothing runs twice


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
