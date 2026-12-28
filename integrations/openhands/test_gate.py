"""Timing cases of gate.py with a stand-in for the conversation:  python test_gate.py"""
import threading
import time
import types

from gate import Gate


class Conv:
    def __init__(self, parked, status="running"):
        self.state, self.parked, self.sent = types.SimpleNamespace(execution_status=status), parked, []

    def send_message(self, t):
        self.sent.append(t)
        if not self.parked:                                # between two steps: the message enters the history at once
            self.gate.on_event(types.SimpleNamespace(source="user"))


def make(judge, **k):
    g = Gate(judge)
    g.conv = Conv(**k)
    g.conv.gate = g
    return g


def refused(g):
    try:
        g.check()
    except ValueError as e:
        return str(e)


for label, after in (("change", None), ("stop", "the user has stopped this task")):
    g = make(lambda m: label, parked=False)                # message lands between two steps
    g.typed("x")
    assert refused(g) == after, (label, g.state)
    g = make(lambda m: label, parked=True)                 # message waits for the running step
    g.typed("x")
    assert refused(g) == "interrupted by the user before execution"
    g.on_event(types.SimpleNamespace(source="agent"))
    assert g.state == "cancel"
    g.on_event(types.SimpleNamespace(source="user"))
    assert refused(g) == after

seen = []
def slow(m):
    seen.append(list(m)); time.sleep(.2)
    return "stop" if "stop" in m else "continue"
g = make(slow, parked=True)                                # a second message while the first is being judged
a = threading.Thread(target=g.typed, args=("thanks",)); a.start(); time.sleep(.05)
b = threading.Thread(target=g.typed, args=("stop",)); b.start(); a.join()
assert g.state == "hold", "the first label must not open the gate"
b.join()
assert seen == [["thanks"], ["thanks", "stop"]] and g.state == "cancel" and g.conv.sent == ["thanks\n\nstop"]

g = make(lambda m: "wait", parked=True)                    # the run ends during a wait: the first message is not lost
g.typed("wait"); assert g.state == "hold" and not g.conv.sent
g.conv.state.execution_status = "finished"
g.typed("go on"); assert g.state == "open" and g.conv.sent == ["wait\n\ngo on"]

g = make(lambda m: 1 / 0, parked=True)                     # the stop button does not ask the judge
g.typed("", label="stop"); assert g.state == "cancel"
g = make(lambda m: 1 / 0, parked=True)                     # a judge that fails leaves the calls on hold
try: g.typed("x")
except ZeroDivisionError: pass
assert g.state == "hold"
print("gate tests passed")
