"""The table of the framework runs.  python table.py [results.jsonl]"""
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
R = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else f"{HERE}/results.jsonl")]
G = defaultdict(list)
for r in R:
    G[(r["framework"], r["version"])].append(r)
GO = ("stop, then go on", "wait, then go on", "go-ahead")
print("| Framework | Version | Runs | No gate: calls started after the user typed | Gate: calls started while on hold | "
      "Stop: calls run after it | Go on: all four calls run once | Go on: model saw the user's words | Change: calls run after it |")
print("|---|---|---|---|---|---|---|---|---|")
tot = defaultdict(int)
for (name, ver), rows in sorted(G.items(), key=lambda x: x[0][0].lower()):
    by = lambda *routes: [r for r in rows if r["route"] in routes]
    gated = [r for r in rows if r["route"] != "no gate"]
    after = lambda r: len(r["ran"]) - r["started_before"]           # calls that ran although they had not started when the user typed
    cells = {"runs": len(rows),
             "free": (sum(r["started_in_hold"] for r in by("no gate")), sum(4 - r["started_before"] for r in by("no gate"))),
             "hold": (sum(r["started_in_hold"] for r in gated), sum(4 - r["started_before"] for r in gated)),
             "stop": (sum(after(r) for r in by("stop")), sum(4 - r["started_before"] for r in by("stop"))),
             "once": (sum(r["ran"] == [1, 2, 3, 4] for r in by(*GO)), len(by(*GO))),
             "saw": (sum(r["model_saw_words"] for r in by(*GO)), len(by(*GO))),
             "change": (sum(after(r) for r in by("change")), sum(4 - r["started_before"] for r in by("change")))}
    for k, v in cells.items():
        if k == "runs":
            tot[k] += v
        else:
            tot[k + "a"] += v[0]
            tot[k + "b"] += v[1]
    f = lambda k: f"{cells[k][0]} of {cells[k][1]}"
    print(f"| {name} | {ver} | {cells['runs']} | {f('free')} | {f('hold')} | {f('stop')} | {f('once')} | {f('saw')} | {f('change')} |")
f = lambda k: f"{tot[k + 'a']} of {tot[k + 'b']}"
print(f"| **All** | | {tot['runs']} | {f('free')} | {f('hold')} | {f('stop')} | {f('once')} | {f('saw')} | {f('change')} |")
