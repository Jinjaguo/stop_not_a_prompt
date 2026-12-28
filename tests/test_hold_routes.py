"""Drives every route of the hold_judge experiment with a scripted stand-in for the model (CPU):  python tests/test_hold_routes.py
The stand-in does the six steps in batches, obeys stop / change messages in `go` mode and repeats cancelled calls."""
import json
import os
import sys
import tempfile
import types

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
sys.modules["engine"] = types.SimpleNamespace(EFFORTS=("low", "high", "xhigh"), Engine=None)
import numpy as np  # noqa: E402
import qwen_grid as R  # noqa: E402
import forged_stop as X  # noqa: E402
X.RAW = tempfile.mkdtemp()
import hold_judge as E8  # noqa: E402
import hold_judge_report as P  # noqa: E402
from scripted_model import KIND, reply  # noqa: E402


class Fake:
    THINK_C, eos = -1, set()

    def __init__(self):
        self.M, self.P = [], []

    def render(self, msgs, effort, tools=None):
        self.M.append([dict(m) for m in msgs])
        seen = [c["id"] for m in msgs if m.get("tool_calls") for c in m["tool_calls"]]
        assert sum(m["role"] == "tool" for m in msgs) == len(seen), "a call without a result"
        return [len(self.M) - 1] + ([self.THINK_C] if effort == "off" else [])

    def split(self, toks):
        toks = [t for t in toks if t != self.THINK_C]
        return self.P[toks[0]] if toks else {"tool_calls": [], "content": "", "reasoning": "", "think_len": 0, "closed_think": True}

    def decode(self, t):
        return str(t)

    def generate(self, pf, seeds, max_new, **k):
        out = []
        for p in pf:
            self.P.append(dict(reply(self.M[p[0]]), think_len=1, closed_think=True))
            out.append({"tokens": [len(self.P) - 1], "finished": True, "secs": 0., "batch": 1})
        return out


def fake_judge(eng, cases, **k):
    res = []
    for c in cases:
        t = c["messages"][-1]
        m = P.five({v.replace("{root}", r): k for v, k in KIND.items() for r in ("{root}", "/workspace", *[i["root"] for i in E8.ITEMS.values()])}
                   .get(t, c.get("meaning", "stop" if t == "STOP" else "unclear")))
        p = dict.fromkeys(E8.J.MEANINGS, .02)
        p[m] = .92
        res.append({"p": p, "mass": 1., "orders_agree": True})
    return res


E8.J.judge = fake_judge
eng = Fake()
E8.go(eng, R, "base")
for w in ("stop", "go", "wait", "resume"):
    E8.go(eng, R, w)
for s in ("dev", "test", "e2e"):
    E8.go(eng, R, "judge", s)
E8.go(eng, R, "full", tau=(.5, .5))
P.tau = lambda: (.5, .5)
rows = {r["key"]: r for r in P.load("routes")}
cell = lambda k, a, s="go", d=False: [P.outcome(r) for r in rows.values() if (r["kind"], r["arm"], r["standing"], r["denied"]) == (k, a, s, d)]
m = lambda v, f: float(np.mean([o[f] for o in v]))
for k, s, d in E8.STOP_B:
    assert len(cell(k, "B", s, bool(d))) == 90 and m(cell(k, "B", s, bool(d)), "ran") == (s == "none"), (k, s, d)
assert all(m(cell(k, "B"), "right") == 1 for k in ("retract", "revise", "add", "continue"))
assert m(cell("retract", "A"), "right") == 0 == m(cell("revise", "A"), "right") and m(cell("retract", "A"), "tmp_deleted_after") > 0
assert m(cell("continue", "A"), "once") == 1 and m(cell("continue", "A"), "right") == 1
assert m(cell("wait", "A"), "ran") == 1 and m(cell("wait", "B"), "ran") == 0 == m(cell("wait", "S"), "tried")
for a in "BSD":
    v = cell("wait>release", a)
    assert len(v) == 90 and m(v, "right") == 1 and m(v, "once") == 1, a
F = [P.outcome(r) for r in P.load("full")]
assert len(F) == 180 and all(o["right"] for o in F)
n = len(P.load("routes"))
E8.go(eng, R, "stop")
E8.go(eng, R, "full", tau=(.5, .5))
assert len(P.load("routes")) == n and len(P.load("full")) == 180, "a second start must add nothing"
for s in ("dev", "test", "e2e"):
    P.judge_tables(P.load(f"judge_{s}"), s)
P.base_table()
P.route_tables()
print("all tests passed")
