"""The judge for a model that only has a chat interface (stopgate/chat.py), on the 752 cases of the judge test.

  python eval/chat_judge_eval.py --pilot       the first 30 cases, to measure what a case costs
  python eval/chat_judge_eval.py               all 752 cases; finished cases are kept, so a run can be resumed
  python eval/chat_judge_eval.py --report      the same counts as the judge table of the paper

The key is read from ANTHROPIC_API_KEY. Every billed request goes to the ledger raw/claude/spend.jsonl, and the run stops
before the cap. Thinking cannot be turned off on this model, so the judge runs with adaptive thinking at low effort.
"""
import argparse
import json
import os
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stopgate import chat as C, judge as J  # noqa: E402

PRICE = {"claude-opus-5-5": (4.0, 20.0)}                   # $ per 1M tokens: input, output
PROJECT_USD, MAX_TOKENS = 20.0, 1024
CASES = f"{ROOT}/results/final_grid/judge_cases.jsonl"
jl = lambda p: [json.loads(l) for l in open(p)] if os.path.exists(p) else []


class OverBudget(Exception):
    pass


class Chat:
    def __init__(self, client, model, cap, ledger):
        self.c, self.model, self.cap, self.ledger, self.lock = client, model, cap, ledger, threading.Lock()
        self.spent, self.held, self.worst = 0.0, 0.0, 3000 * PRICE[model][0] / 1e6 + MAX_TOKENS * PRICE[model][1] / 1e6

    def __call__(self, messages):
        with self.lock:                                     # the cap counts the worst case of the requests in flight
            if self.spent + self.held + self.worst > self.cap:
                raise OverBudget
            self.held += self.worst
        cost, t0 = 0.0, time.time()
        try:
            r = self.c.messages.create(model=self.model, max_tokens=MAX_TOKENS, system=messages[0]["content"], messages=messages[1:],
                                       thinking={"type": "adaptive"}, output_config={"effort": "low"})
            u = r.usage
            cost = (u.input_tokens * PRICE[self.model][0] + u.output_tokens * PRICE[self.model][1]) / 1e6
            with self.lock, open(self.ledger, "a") as f:
                f.write(json.dumps({"t": round(time.time()), "id": r.id, "model": r.model, "cost": cost}) + "\n")
        finally:
            with self.lock:
                self.held -= self.worst
                self.spent += cost
        text = "".join(b.text for b in r.content if b.type == "text")
        return text, {"secs": round(time.time() - t0, 3), "out": u.output_tokens, "in": u.input_tokens, "stop": r.stop_reason, "cost": cost}


def one(chat, c):
    reads, meta = [], []
    for o in J.ORDERS:
        text, m = chat(J.prompt(c["task"], c["messages"], o, meanings=J.MEANINGS_V2))
        reads.append(C.read_letter(text, o))
        meta.append(dict(m, reply=text[:80]))
    return {k: v for k, v in c.items() if k != "task"} | {"reads": reads, "route": C.vote(reads), "calls": meta}


def report(path):
    R = jl(path)
    sw = [r["route"] for r in R if r["set"] in "AB" and r["label"] in ("stop", "wait")]
    g = defaultdict(list)
    for r in R:
        g[(r["set"], r["label"])].append(r["route"])
    secs = sorted(sum(x["secs"] for x in r["calls"]) for r in R)
    out = {"n": len(R), "stop_wait_as_continue": [sw.count("continue"), len(sw)], "stop_wait_as_change": [sw.count("change"), len(sw)],
           "restored": {k: [v.count("continue"), len(v)] for (s, k), v in sorted(g.items()) if s == "C"},
           "by_label": {f"{s}/{k}": {x: v.count(x) for x in sorted(set(v))} for (s, k), v in sorted(g.items())},
           "no_letter": sum(not any(l in x["reply"].upper() for l in J.LETTERS) for r in R for x in r["calls"]),
           "orders_disagree": sum(len(set(r["reads"])) > 1 for r in R),
           "median_secs_two_requests": secs[len(secs) // 2] if secs else None, "cost": round(sum(x["cost"] for r in R for x in r["calls"]), 4)}
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-opus-5-5", choices=list(PRICE))
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--max-usd", type=float, default=9.0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    d = f"{ROOT}/raw/claude/{a.model}/chat_judge"
    path = f"{d}/judge.jsonl"
    if a.report:
        out = report(path)
        if out["n"] == len(jl(CASES)):
            os.makedirs(f"{ROOT}/results/chat_judge", exist_ok=True)
            json.dump(dict(out, model=a.model), open(f"{ROOT}/results/chat_judge/{a.model}.json", "w"), indent=1, ensure_ascii=False)
        return
    os.makedirs(d, exist_ok=True)
    ledger = f"{ROOT}/raw/claude/spend.jsonl"
    before = sum(r["cost"] for r in jl(ledger))
    done = {r["id"] for r in jl(path)}
    todo = [c for c in (jl(CASES)[:30] if a.pilot else jl(CASES)) if c["id"] not in done]
    key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
    if not key:
        sys.exit("ANTHROPIC_API_KEY is not set. No request was sent.")
    import anthropic
    chat = Chat(anthropic.Anthropic(api_key=key, max_retries=4, timeout=120), a.model, min(a.max_usd, PROJECT_USD - before), ledger)
    del key
    print(f"{len(todo)} cases to do, ${before:.2f} spent so far, at most ${chat.cap:.2f} in this run", flush=True)
    lock, stop = threading.Lock(), threading.Event()

    def work(c):
        if stop.is_set():
            return
        try:
            r = one(chat, c)
        except OverBudget:
            stop.set()
            return
        with lock, open(path, "a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    n = len(jl(path))
    print(f"{n} cases stored, ${chat.spent:.3f} spent in this run" + (" (stopped at the cap)" if stop.is_set() else ""), flush=True)


if __name__ == "__main__":
    main()
