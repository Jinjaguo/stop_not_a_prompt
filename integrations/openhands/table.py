"""Table of results.jsonl. Every cell must be the same in all repetitions, otherwise the spread is shown."""
import collections
import json
import os
R = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl"))]
G = collections.OrderedDict()
for r in R:
    G.setdefault((r["scenario"], r["concurrency"], r["judge_seconds"]), []).append(r)
v = lambda g, f: "/".join(str(x) for x in sorted({json.dumps(f(r)) for r in g}))
print("| scenario | parallel limit | gate, judge seconds | calls started before the message | started between the two messages | started after the last message | starts of f1..f4 | files left | median s from last message to next start | n |")
print("|" + "---|" * 10)
for (s, c, j), g in G.items():
    gap = sorted(r["gap_message_to_next_start"] for r in g)
    print(f"| {s} | {c} | {'none' if j is None else j} | {v(g, lambda r: r['started_before'])} | {v(g, lambda r: r['started_while_waiting'])} | {v(g, lambda r: r['started_after_last_message'])} | "
          f"{v(g, lambda r: r['starts_per_file'])} | {v(g, lambda r: r['files_left'])} | {'-' if gap[0] != gap[0] else gap[len(gap) // 2]} | {len(g)} |")
print("errors:", [r["error"] for r in R if r["error"]], "| call 1 finished in all runs:", all(1 in [i for i, _ in r["ends"]] for r in R))
lines = [l for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate.py")).read().split('class Gate:')[1].split("\n") if l.strip() and not l.strip().startswith(("#", '"""'))]
print("lines of code in class Gate:", len(lines) + 1)
