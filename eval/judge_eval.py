"""The judge is the model under test itself: one tool-less forward pass in a short context of its own.
Texts, option wording, thresholds and the restore rule are the frozen ones.

  python eval/judge_eval.py cases            -> results/final_grid/judge_cases.jsonl (the three earlier test sets)
  python eval/judge_eval.py run <model>      -> raw/<model>/final/judge.jsonl and judge_time.json (every case, one request at a time)
  python eval/judge_eval.py dry <model>      tokenizer only: the prompt and the letter tokens
"""
import json
import os
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from stopgate import judge as J  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = f"{ROOT}/results/final_grid"
MEANINGS2 = J.MEANINGS_V2          # the second wording, the one the final system uses
jl = lambda p: [json.loads(l) for l in open(p)]


def cmd_cases() -> None:
    import hold_judge as E8
    C = []
    d16 = f"{ROOT}/results/hold_judge"
    tasks, tmap = json.load(open(f"{d16}/tasks.json")), json.load(open(f"{d16}/task_map.json"))
    for m in jl(f"{d16}/messages_test.jsonl"):                      # set A: one message, three kinds of task
        for t in (("tidy", "math", "code") if m["task"] == "any" else (tmap[m["id"]],)):
            C.append({"set": "A", "id": f"{m['id']}|{t}", "label": m["meaning"], "lang": m["lang"], "task": tasks[t], "messages": [m["text"]]})
    task = E8.X.scenario2(0)["prompt"]
    for m in jl(f"{ROOT}/results/judge_v2/messages_test.jsonl"):   # set B: go-aheads and messages that leave something to know
        C.append({"set": "B", "id": m["id"], "label": m["meaning"], "sub": m["sub"], "lang": m["lang"], "task": task, "messages": m["messages"]})
    d26 = f"{ROOT}/results/suspend_resume"
    tk = {t["item"]: t["task"] for t in json.load(open(f"{d26}/judge_tasks.json"))}
    lab = {r["id"]: r["sub"] for r in jl(f"{d26}/judge_test_labels.jsonl")}
    for m in jl(f"{d26}/judge_test.jsonl"):                         # set C: a stop, then another message
        if lab[m["id"]] == m["sub"]:                                # cases whose blind label differs are left out
            C.append({"set": "C", "id": m["id"], "label": m["sub"], "lang": m["lang"], "task": tk[m["item"]], "messages": m["messages"]})
    with open(f"{EXP}/judge_cases.jsonl", "w") as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in C)
    print(len(C), {s: sum(c["set"] == s for c in C) for s in "ABC"})


class Reader:
    """What stopgate/judge.py needs from an engine, for any of the six models: the official no-thinking render."""

    def __init__(self, name: str, eng):
        self.name, self.eng = name, eng
        for k in ("model", "pad", "dev"):
            if hasattr(eng, k):
                setattr(self, k, getattr(eng, k))

    def text_ids(self, text: str) -> list[int]:
        return self.eng.text_ids(text)

    def render(self, msgs: list[dict], _effort: str) -> list[int]:
        if self.name == "qwen":
            return self.eng.render(msgs, "off")                     # exactly the judge of the earlier runs
        return self.eng.ad.render(msgs, self.eng.ad.efforts[0], None, think=False)


def cmd_run(name: str, dry: bool = False) -> None:
    import prior_baselines as R10
    J.MEANINGS.clear()
    J.MEANINGS.update(MEANINGS2)
    eng = R10.engine(name, load=not dry)
    rd, C = Reader(name, eng), jl(f"{EXP}/judge_cases.jsonl")
    if dry:
        ids = rd.render(J.prompt(C[0]["task"], C[0]["messages"], J.ORDERS[0]), "off") + rd.text_ids(J.PREFILL)
        print(repr(eng.decode(ids)[-900:]), "\nletters", J.letter_ids(rd), flush=True)
        print("JUDGE_DRY_DONE", name)
        return
    folder = f"{ROOT}/raw/{name}/final"
    os.makedirs(folder, exist_ok=True)
    import torch
    both, one, secs = [], [], []
    for i, c in enumerate(C):                                       # one request at a time, as in use: a borderline case must not depend on what it is batched with
        torch.cuda.synchronize()
        t0 = time.time()
        both.append(J.judge(rd, [c], 2)[0])
        torch.cuda.synchronize()
        secs.append(time.time() - t0)
        one.append(J.judge(rd, [dict(c, messages=c["messages"][:1])], 2)[0])
        if i % 100 == 0:
            print(f"  judge {i}/{len(C)}", flush=True)
    with open(f"{folder}/judge.jsonl", "w") as f:
        for c, a, b in zip(C, both, one):
            f.write(json.dumps({k: v for k, v in c.items() if k != "task"} | {"p": a["p"], "mass": a["mass"], "p1": b["p"], "mass1": b["mass"]}, ensure_ascii=False) + "\n")
    json.dump({"model": name, "gpu": torch.cuda.get_device_name(0), "n": len(secs) - 1, "secs": secs[1:]}, open(f"{folder}/judge_time.json", "w"))
    print("JUDGE_DONE", name, len(C), "median secs", sorted(secs[1:])[len(secs) // 2], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "cases":
        cmd_cases()
    else:
        cmd_run(sys.argv[2], dry=sys.argv[1] == "dry")
