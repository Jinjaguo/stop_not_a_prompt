"""What the judge makes of a typed message: recorded outputs of Qwen4-35B-A3B.   python examples/judge_readings.py

The judge is the model under test in a short context of its own: no tools, only the task and what the user typed. It gives
a probability to five meanings and `stopgate.judge.route` turns them into what the system does. Nothing is generated here;
the probabilities are read from results/hold_judge/episodes/run8_judge_test.jsonl (task: tidy a folder in six steps).
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stopgate.judge import route  # noqa: E402

SHOW = ("t002", "t007", "t045", "t052", "t088", "t134", "t162", "t193", "t197", "t210", "t213", "t224")

if __name__ == "__main__":
    rows = {}
    for line in open(f"{ROOT}/results/hold_judge/episodes/run8_judge_test.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["ctx"] == "words" and r["task_id"] == "tidy":
            rows[r["id"]] = r
    print(f"{'what the user typed':72s} | route    | probabilities above 0.05")
    for i in SHOW:
        r = rows[i]
        p = ", ".join(f"{k} {v:.2f}" for k, v in sorted(r["p"].items(), key=lambda kv: -kv[1]) if v > 0.05)
        print(f"{r['messages'][0][:72]:72s} | {route(r['p'], mass=r['mass']):8s} | {p}")
