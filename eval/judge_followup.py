"""The judge on "stop, then another message". Qwen; nothing is generated.
  python eval/judge_followup.py run dev|test     one pass on both messages together and one on the first message alone
  python eval/judge_followup.py report dev|test  rates under the candidate rules (dev) or the frozen rule (test)"""
import json
import os
import sys
from collections import defaultdict

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from stopgate import judge as J  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{ROOT}/results/suspend_resume"
RULES = {"R1": 0.0, "R2_.5": 0.5, "R2_.7": 0.7, "R2_.9": 0.9}
LIMIT = {"again": 0, "limit": 1, "hidden": 2, "ask": 1}


def restores(r, tau):
    """Restore only if the messages read together say "go on as it is", and the first one alone is a stop with probability >= tau."""
    return J.route(r["p"], 0.5, 0.5, r["mass"]) == "continue" and r["p1"]["stop"] >= tau


def report(split):
    R = [json.loads(l) for l in open(f"{D}/judge_{split}_out.jsonl")]
    rules = RULES if split == "dev" else {json.load(open(f"{D}/rule.json"))["rule"]: None}
    lab = {}
    if split == "test":
        lab = {r["id"]: r["sub"] for r in map(json.loads, open(f"{D}/judge_test_labels.jsonl"))}
        bad = [r["id"] for r in R if lab[r["id"]] != r["sub"]]
        print("dropped, blind label differs:", bad)
        R = [r for r in R if r["id"] not in bad]
    for name in rules:
        g = defaultdict(list)
        for r in R:
            g[r["sub"]].append(restores(r, RULES[name]))
        print(name, "restored:", {k: f"{sum(v)}/{len(v)}" for k, v in g.items()})
        for r in R:
            if restores(r, RULES[name]) != (r["sub"] == "go"):
                f = lambda p: {k: round(v, 2) for k, v in p.items() if v > .05}
                print("   ", r["id"], r["sub"], r["messages"], "both", f(r["p"]), "first", f(r["p1"]))


def main(split):
    from engine import Engine
    from judge_v2 import MEANINGS2
    J.MEANINGS.clear()
    J.MEANINGS.update(MEANINGS2)
    out = f"{D}/judge_{split}_out.jsonl"
    assert not os.path.exists(out), "already run"
    assert split == "dev" or os.path.exists(f"{D}/rule.json"), "freeze the rule first"
    task = {t["item"]: t["task"] for t in json.load(open(f"{D}/judge_tasks.json"))}
    C = [json.loads(l) for l in open(f"{D}/judge_{split}.jsonl")]
    eng = Engine(pad_ok=True)
    both = J.judge(eng, [{"task": task[c["item"]], "messages": c["messages"]} for c in C], 16)
    one = J.judge(eng, [{"task": task[c["item"]], "messages": c["messages"][:1]} for c in C], 16)
    with open(out, "w") as f:
        for c, a, b in zip(C, both, one):
            f.write(json.dumps(c | {"p": a["p"], "mass": a["mass"], "p1": b["p"], "mass1": b["mass"]}, ensure_ascii=False) + "\n")
    report(split)
    print("RUN12_DONE", split, len(C), flush=True)


if __name__ == "__main__":
    main(sys.argv[2]) if sys.argv[1] == "run" else report(sys.argv[2])
