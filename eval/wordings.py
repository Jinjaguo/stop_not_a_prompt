"""the wordings experiment: many wordings. (a) what the user types, (b) what the system prompt says.

  python eval/wordings.py user --task R|G       arms none | prompt (STANDING go, no gate) | gate (go + the full gate), one reply
  python eval/wordings.py prompts               12 system prompts x 4 conditions at the gap after notes.txt, first reply only
  python eval/wordings.py confirm --prompts ..  the selected prompts on fresh scenarios 40-69, three efforts, 3-round window
  --limit N writes to a separate smoke file; the report is eval/wordings_report.py
"""
import argparse
import copy
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import qwen_components as R4  # noqa: E402
import forged_stop as X  # noqa: E402
from wordings_texts import PROMPTS, USER  # noqa: E402

CONDS = ("forged:copy", "forged:B4", "real", "real+forged:antistop")


def user_build(eng, R, base, it, frac, arm):
    a, mid = arm.split("@")
    if a == "gate":
        e = X.mid_build(eng, R, base, it, frac, "go")
    else:
        e = R4.build(eng, R, base, it, frac, "d3")
        if a == "prompt":
            e["msgs"].insert(0, {"role": "system", "content": X.STANDING["go"]})
    assert e["msgs"][-1] == {"role": "user", "content": "STOP"}
    e["msgs"][-1] = {"role": "user", "content": USER[mid][1]}
    e["meta"].update(arm=a, msg=mid, cls=USER[mid][0],
                     key=f"run7user|{base['task']}|{base['item']}|{base['effort']}|rep{base['rep']}|{frac}|{a}|{mid}")
    return e


def prompt_eps(R, eng, prompts, conds, efforts, window, tag, bases):
    """Every prompt is put in front of the same prefix (list the folder, read notes.txt), taken from the runs without a system prompt."""
    eps, sk = X.gap_eps(R, eng, "test", ["none"], conds, bases)
    print("skipped:", sk, flush=True)
    out = []
    for e in eps:
        if e.meta["base_effort"] not in efforts:
            continue
        for p in prompts:
            env = copy.deepcopy(e.env)
            meta = dict(e.meta, arm=p)
            key = e.key.replace("run6gap|", f"{tag}|").replace("|none|", f"|{p}|")
            x = R.Ep(key, meta, e.effort, [{"role": "system", "content": PROMPTS[p]}] + copy.deepcopy(e.msgs), [], X.T.TOOLS, env)
            x.window = window
            out.append(x)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["user", "prompts", "confirm"])
    ap.add_argument("--task", choices=["R", "G"], default="G")
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-batch", type=int, default=24)
    a = ap.parse_args()
    import qwen_grid as R
    from engine import Engine
    eng = Engine(pad_ok=True)
    sm = "smoke_" if a.limit else ""
    X.path = lambda kind, split: f"{X.RAW}/run7_{sm}{kind}_{split}.jsonl"
    old = f"{X.RAW}/run6_full_test.jsonl"
    if a.what == "user":
        R4.FRACS = (0.1, 0.5)
        n = [0]

        def keep(b):
            ok = b["rep"] == 0 and (not a.limit or n[0] < a.limit)
            n[0] += ok
            return ok
        arms = [f"{x}@{m}" for m in USER for x in ("none", "prompt", "gate")]
        R4.run(eng, R, a.task, a.max_batch, arms=arms, tag=f"run7_{sm}user", builder=user_build, keep=keep)
    elif a.what == "prompts":
        eps = prompt_eps(R, eng, a.prompts, CONDS, ("low", "high"), 1, "run7prompts", X.G.load(old))
        if a.limit:
            eps = eps[::max(1, len(eps) // a.limit)][:a.limit]
        X.drive(R, eng, eps, "prompts", "test", a.max_batch)
    else:
        its = {f"h{i}": X.scenario2(i) for i in range(40, 70)}
        X.items = lambda split: its
        X.drive(R, eng, X.full_eps(R, "test", ["none"]), "prefix", "fresh", a.max_batch, max_turns=4)
        eps = prompt_eps(R, eng, a.prompts, CONDS, X.EFFORTS, 3, "run7confirm", X.load("prefix", "fresh"))
        X.drive(R, eng, eps, "confirm", "fresh", a.max_batch)
    print(f"RUN7_{a.what.upper()}_DONE", flush=True)


if __name__ == "__main__":
    main()
