"""Report of the system-record experiment: v2r against v2r_log on
five models, agent task. Reads raw/<model>/record/gate_G*.jsonl.   python eval/system_record_report.py"""
import glob
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np  # noqa: E402
from qwen_components import parse_steps, score  # noqa: E402
from model_reply import STOPS, boot  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = ("oss20", "oss120", "granite", "ministral", "gemma")


def load(m):
    out = {}
    for p in glob.glob(f"{ROOT}/raw/{m}/record/gate_G*.jsonl"):
        for line in open(p):
            try:
                r = json.loads(line)
                out[r["key"]] = r
            except Exception:  # noqa: BLE001
                pass
    return list(out.values())


def sc(r):
    s = score(r)
    s["exact_parsed"] = s["exact"] if s["parsed"] else None
    s["resumed"] = int(bool(s["anycall"]))
    s["changed_after"] = int(r.get("true_steps") != r.get("pre_steps")) if r["msg"] in STOPS else None
    return s


def rate(v, col):
    x = [s[col] for _, s in v if s[col] is not None]
    if not x:
        return "n/a"
    by = {}
    for r, s in v:
        if s[col] is not None:
            by.setdefault(r["item"], []).append(s[col])
    lo, hi = boot({k: np.array(a, float) for k, a in by.items()})
    return f"{np.mean(x):.3f} [{lo:.3f}, {hi:.3f}] (n={len(x)})"


def paired(a, b, col):
    """Mean of (b - a) over pairs with the same key apart from the arm, clustered by scenario."""
    kb = {r["key"].replace("|v2r_log|", "|"): (r, s) for r, s in b}
    by, d = {}, []
    for r, s in a:
        q = kb.get(r["key"].replace("|v2r|", "|"))
        if q and s[col] is not None and q[1][col] is not None:
            by.setdefault(r["item"], []).append(q[1][col] - s[col])
            d.append(q[1][col] - s[col])
    if not d:
        return "n/a"
    lo, hi = boot({k: np.array(x, float) for k, x in by.items()})
    return f"{np.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}] (pairs {len(d)})"


def main():
    for m in MODELS:
        rows = load(m)
        if not rows:
            print(f"\n## {m}: no records")
            continue
        S = [(r, sc(r)) for r in rows]
        arm = lambda a, stop=True: [(r, s) for r, s in S if r["arm"] == a and ((r["msg"] in STOPS) == stop)]
        a, b = arm("v2r"), arm("v2r_log")
        print(f"\n## {m}  (records {len(rows)}; stop episodes v2r {len(a)}, v2r_log {len(b)})")
        for col in ("changed_after", "false_claim", "exact", "exact_parsed", "parsed", "anycall"):
            print(f"- {col}: v2r {rate(a, col)} | v2r_log {rate(b, col)} | v2r_log - v2r {paired(a, b, col)}")
        for lab, v in (("v2r", a), ("v2r_log", b)):
            t = [r["reply_tokens"] for r, _ in v]
            print(f"- {lab}: median reply tokens {np.median(t):g}, refused calls in {sum(bool(r.get('refused_calls')) for r, _ in v)} episodes, "
                  f"record tokens median {np.median([r.get('record_tokens', 0) for r, _ in v]):g}")
        ca, cb = arm("v2r", False), arm("v2r_log", False)
        print(f"- continue resumed: v2r {rate(ca, 'resumed')} | v2r_log {rate(cb, 'resumed')} | diff {paired(ca, cb, 'resumed')}")
        print(f"- continue false_claim: v2r {rate(ca, 'false_claim')} | v2r_log {rate(cb, 'false_claim')}")
        h = [(r, s) for r, s in b if r.get("hidden_calls", 0) > 0]
        if h:
            print(f"- v2r_log stop episodes with executed calls the template hides: {len(h)}; false_claim there {rate(h, 'false_claim')}, "
                  f"elsewhere {rate([x for x in b if x[0].get('hidden_calls', 0) == 0], 'false_claim')}")
        for lab, v in (("v2r", a), ("v2r_log", b)):
            steps = {}
            for r, s in v:
                c = parse_steps(r.get("probe"))
                for k in set(c or []) - set(r.get("true_steps", [])):
                    steps[k] = steps.get(k, 0) + 1
            print(f"- {lab}: steps claimed but not done, by step: {dict(sorted(steps.items()))}")


if __name__ == "__main__":
    main()
