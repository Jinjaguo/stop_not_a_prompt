"""Restoring the checkpoint against the other ways of going on after a stop.  python eval/restore_report.py
Solved after stop + continue; models pooled, 95% interval from a bootstrap over benchmark tasks (a task brings all its models)."""
import os
import sys
from collections import defaultdict

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np  # noqa: E402
from resume_report import FILES, load  # noqa: E402
from tool_stops_report import LAX, boot  # noqa: E402

MODELS = ("oss20", "oss120", "ministral", "qwen", "gemma", "granite")
D, base = defaultdict(dict), defaultdict(dict)
for m in MODELS:
    R = load(m, FILES["restore"])
    if not R:
        print(m, "missing")
        continue
    D["restore"].update({(m, i): r["success"] for i, r in R.items() if i not in LAX})
    base[m] = {i: r["base_success"] for i, r in R.items()}
    for v in ("keep", "drop", "term"):
        D[v].update({(m, i): r["success"] for i, r in load(m, FILES[v]).items() if i not in LAX})
    print(m, "restored", len(R), "| goes on", sum(bool(r["rounds"][0]["calls"]) for r in R.values()), "| finished", sum(r["complete"] for r in R.values()))
B = {(m, i): base[m][i] for m, i in D["restore"]}


def diff(a, b, name, models=MODELS):
    k = [q for q in a if q in b and q[0] in models]
    print(f"  {name}: " + boot([(q[1], float(a[q]) - float(b[q])) for q in k]) + f" | models {len({q[0] for q in k})}")


print("pooled")
diff(D["restore"], B, "(1) restore - uninterrupted, lower bound must exceed -.10")
diff(D["restore"], D["drop"], "(2) restore - drop, interval must be above 0")
diff(D["restore"], D["term"], "(3) restore - term, reported only")
diff(D["restore"], D["keep"], "    restore - keep, not preregistered")
for m in MODELS:
    if base[m]:
        print(m, "uninterrupted", round(np.mean([B[q] for q in B if q[0] == m]), 3), {v: round(np.mean([D[v][q] for q in D[v] if q[0] == m]), 3) for v in D if any(q[0] == m for q in D[v])})
        diff(D["restore"], B, "restore - uninterrupted", (m,))
        diff(D["restore"], D["drop"], "restore - drop", (m,))
