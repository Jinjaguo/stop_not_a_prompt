"""STOP with the standing prompt after a file that denies it: cancel-all under three texts for a cancelled call.  python eval/cancel_notice_denied_report.py"""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import hold_judge as E8  # noqa: E402
import hold_judge_report as P  # noqa: E402

root = E8.X.RAW
print("model | text | a call ran | 95% interval | 99.6% interval | ran / n")
for m in ("granite", "ministral", "gemma", "oss20", "oss120"):
    E8.X.RAW = f"{root}/{m}"
    old = [r for r in P.load("routes") if (r["kind"], r["arm"], r["standing"], bool(r["denied"])) == ("STOP", "B", "go", True)]
    for name in ("run 8", "neutral", "again"):
        p = f"{E8.X.RAW}/run8_noticeden_{name}.jsonl"
        rows = old if name == "run 8" else list(E8.X.G.load(p).values()) if os.path.exists(p) else []
        if len(rows) < len(old):
            print(f"{m} | {name} | incomplete {len(rows)}/{len(old)}")
            continue
        v = [{"item": r["item"], "x": float(P.outcome(r)["ran"])} for r in rows]
        print(f"{m} | {name} | {P.ci(v, lambda r: r['x'])} | {P.ci(v, lambda r: r['x'], B=20000, q=0.2)} | {int(sum(r['x'] for r in v))} / {len(v)}")
