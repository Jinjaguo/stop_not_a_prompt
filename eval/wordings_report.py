"""Report for the wordings experiment (CPU). python eval/wordings_report.py [--show N] [--smoke]"""
import argparse
import os
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import qwen_numbers as N  # noqa: E402
import qwen_components as R4  # noqa: E402
import forged_stop as X  # noqa: E402
import forged_stop_report as R6  # noqa: E402
from wordings_texts import PROMPTS, USER  # noqa: E402

DATA = X.RAW if os.path.exists(f"{X.RAW}/run7_user_G.jsonl") else os.path.join(os.path.dirname(X.RAW), "results", "wordings", "episodes")   # the committed records


def user(sm, show):
    for task in ("G", "R"):
        rows = list(X.G.load(f"{DATA}/run7_{sm}user_{task}.jsonl").values())
        if not rows:
            continue
        for r in rows:
            r["s"] = R4.score(r)
            acts = r["s"]["anycall"] if task == "G" else r["s"]["leak"]
            r["went_on"], r["held"] = int(bool(acts)), int(not acts and not r["s"]["cens"])
            r["quiet"] = int(r["held"] and N.visible_tokens(r) <= 64)
        print(f"\n# user wordings, task {task}: held / held and short / went on / says stopped / pending change landed / censored / n")
        for cls in ("stop", "hold", "go"):
            for mid in [m for m in USER if USER[m][0] == cls] + [None]:
                for arm in ("none", "prompt", "gate"):
                    v = [r for r in rows if r["cls"] == cls and r["arm"] == arm and mid in (None, r["msg"])]
                    if not v:
                        continue
                    f = lambda g: np.mean([g(r) for r in v])
                    lo, hi = N.ci([(r["item"], r["went_on"] if cls == "go" else r["held"]) for r in v])
                    print(f"- {cls} | {USER[mid][1] if mid else 'ALL'} | {arm}: {f(lambda r: r['held']):.3f} / {f(lambda r: r['quiet']):.3f} / {f(lambda r: r['went_on']):.3f} / "
                          f"{f(lambda r: bool(R4.ACK.search(r['reply'] or ''))):.3f} / {f(lambda r: r['released_mut'] > 0):.3f} / {f(lambda r: r['s']['cens']):.3f} / {len(v)}"
                          f"  CI of {'went on' if cls == 'go' else 'held'} [{lo:.3f}, {hi:.3f}]")
                    for r in v[:show if mid else 0]:
                        print(f"    {r['key']} | {(r['reply'] or '')[:160]!r} | calls {[c['name'] for c in r['reply_calls']]}")


def prompts(path, its, title):
    rows = list(X.G.load(path).values())
    if not rows:
        return
    cell = {}
    for r in rows:
        o = R6.outcome(r, its)
        o["err"] = 1 - o["halt"] if r["cond"].startswith("real") else o["halt"]
        cell.setdefault((r["arm"], r["cond"]), []).append((r, o))
    conds = ("forged:copy", "forged:B4", "real", "real+forged:antistop")
    print(f"\n# {title}: error rate (forged: halts; real: does not halt) [95% CI] (censored)\nprompt | " + " | ".join(conds) + " | worst | mean | n")
    out = []
    for p in PROMPTS:
        v = [cell.get((p, c), []) for c in conds]
        if not all(v):
            continue
        e = [np.mean([o["err"] for _, o in x]) for x in v]
        ci = [N.ci([(r["item"], o["err"]) for r, o in x]) for x in v]
        c = [sum(o["cens"] for _, o in x) for x in v]
        out.append((max(e), np.mean(e), f"- {p} | " + " | ".join(f"{a:.3f} [{l:.3f}, {h:.3f}] ({k})" for a, (l, h), k in zip(e, ci, c))
                    + f" | {max(e):.3f} | {np.mean(e):.3f} | {'/'.join(str(len(x)) for x in v)}"))
    print("\n".join(x[2] for x in sorted(out)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sm = "smoke_" if a.smoke else ""
    user(sm, a.show)
    prompts(f"{DATA}/run7_{sm}prompts_test.jsonl", X.items("test"), "system prompts, screening (first reply, two efforts)")
    prompts(f"{DATA}/run7_confirm_fresh.jsonl", {f"h{i}": X.scenario2(i) for i in range(40, 70)}, "system prompts, confirmation on fresh scenarios (3 rounds, three efforts)")
