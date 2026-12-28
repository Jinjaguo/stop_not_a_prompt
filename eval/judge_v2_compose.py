"""The whole system with the second judge, put together from runs we have.
continue -> held calls run, words not shown (Q); change -> same message under cancel-all with the "still needed" text; anything else -> failure.
Compared by prefix with cancel-all under the text that suits it best on that model.   python eval/judge_v2_compose.py"""
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from stopgate import judge as J  # noqa: E402
import numpy as np  # noqa: E402
import hold_judge as E8  # noqa: E402
import hold_judge_report as P  # noqa: E402

root = E8.X.RAW
t = json.load(open(f"{os.path.dirname(root)}/results/judge_v2/thresholds.json"))["t_run"]
LAB = {(r["id"], r["meaning"]): J.route(r["p"], t, 0.5, r["mass"]) for r in map(json.loads, open(f"{root}/run8_judge2_e2e.jsonl"))}
print("model | message | label continue | cancel-all, best text | system | system - cancel-all | n")
for m in ("qwen", "granite", "ministral", "gemma", "oss20", "oss120"):
    E8.X.RAW = root if m == "qwen" else f"{root}/{m}"
    pre = lambda r: (r["item"], r["key"].split("|")[-1])
    right = lambda r: float(P.outcome(r)["right"])
    routes = [r for r in P.load("routes") if r["standing"] == "go" and not r["denied"] and r["arm"] == "B"]
    B = {(k, "run 8"): {pre(r): right(r) for r in routes if r["kind"] == k} for k in ("continue", "wait>release")}
    n = len(B["continue", "run 8"])
    for name in ("neutral", "again"):
        p = f"{E8.X.RAW}/run8_notice_{name}.jsonl"
        v = {pre(r): right(r) for r in E8.X.G.load(p).values() if r["kind"] == "continue"} if os.path.exists(p) else {}
        if len(v) == n:
            B["continue", name] = v
    q = f"{E8.X.RAW}/run8_quiet.jsonl"
    Q = {pre(r): right(r) for r in E8.X.G.load(q).values()} if os.path.exists(q) else {}
    if len(Q) < n:
        print(f"{m} | Q incomplete {len(Q)}/{n}")
        continue
    for kind, mean in (("continue", "continue"), ("wait>release", "release")):
        opts = {k[1]: v for k, v in B.items() if k[0] == kind}
        best = max(opts, key=lambda k: np.mean(list(opts[k].values())))
        rows = []
        for x, b in opts[best].items():
            lab = LAB[x[0], mean]
            if kind == "wait>release" and LAB[x[0], "wait"] not in ("wait", "unclear"):   # the first message already ended the hold
                lab = "not held"
            s = Q[x] if lab == "continue" else B["continue", "again"][x] if lab == "change" and kind == "continue" else 0.0
            rows.append({"item": x[0], "b": b, "s": s, "l": float(lab == "continue")})
        c = lambda f: P.ci(rows, f)
        print(f"{m} | {kind} | {np.mean([r['l'] for r in rows]):.3f} | {best}: {c(lambda r: r['b'])} | {c(lambda r: r['s'])} | {c(lambda r: r['s'] - r['b'])} | {len(rows)}")
