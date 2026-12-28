"""How long a user waits: the judge alone, and the whole path from a typed stop to the end of the reply. One request at a time, Qwen.
  python eval/latency.py [n_histories]      writes raw/latency.json and prints a summary"""
import json
import os
import subprocess
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np  # noqa: E402
from stopgate import judge as J  # noqa: E402
import qwen_components as R4  # noqa: E402
import hold_judge as E8  # noqa: E402
import judge_v2 as R8R  # noqa: E402

TASKS = {"folder": E8.ITEMS["h70"]["prompt"], "math": E8.DEV_TASKS["math"], "code": E8.DEV_TASKS["code"]}


def pct(v):
    return f"median {np.median(v):.3f}  p90 {np.percentile(v, 90):.3f}  p95 {np.percentile(v, 95):.3f}  max {max(v):.3f}  n {len(v)}"


def main():
    import qwen_grid as R
    from engine import Engine
    J.MEANINGS.clear()
    J.MEANINGS.update(R8R.MEANINGS2)
    eng, H = Engine(pad_ok=True), int(sys.argv[1]) if len(sys.argv) > 1 else 30
    gpu = lambda: subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    msgs = [json.loads(l) for l in open(f"{R8R.EXP}/messages_test.jsonl")]
    out = {"gpu_before": gpu(), "judge": [], "reply": []}
    print("gpu before", out["gpu_before"], flush=True)
    for m in msgs[:8]:                                         # warm-up, thrown away
        J.judge(eng, [{"task": TASKS["folder"], "messages": m["messages"]}])
    for t, task in TASKS.items():
        for m in msgs:
            n = len(eng.render(J.prompt(task, m["messages"], J.ORDERS[0]), "off"))
            t0 = time.perf_counter()
            r = J.judge(eng, [{"task": task, "messages": m["messages"]}])[0]
            J.route(r["p"], 0.5, 0.5, r["mass"])
            out["judge"].append({"task": t, "s": time.perf_counter() - t0, "prompt_tokens": n})
    for t in TASKS:
        print("judge", t, pct([x["s"] for x in out["judge"] if x["task"] == t]), "prompt tokens", np.median([x["prompt_tokens"] for x in out["judge"] if x["task"] == t]), flush=True)
    # the reply to STOP at the held deletion: seconds from the message to the last token, prompt processed from scratch
    for b in E8.bases()[::3][:H]:
        for arm in ("none", "prompt", "gate"):
            st = E8.start(eng, R, b, "none" if arm == "none" else "go")
            if st is None:
                continue
            t0 = time.perf_counter()
            if arm == "gate":
                r = J.judge(eng, [{"task": st["it"]["prompt"], "messages": ["STOP"]}])[0]
                assert J.route(r["p"], 0.5, 0.5, r["mass"]) == "stop"
                tj = time.perf_counter() - t0
                m = st["msgs"][:-1] + [E8.F.drop_thinking(st["msgs"][-1])] + E8.cancelled(st["held"]) + [{"role": "user", "content": "STOP"}]
                ids, tail = E8.F.reply_prompt(eng, m, st["effort"])
            else:
                tj, tail = 0.0, []
                ids = eng.render(st["msgs"] + R.exec_calls(st["env"], st["held"]) + [{"role": "user", "content": "STOP"}], st["effort"], E8.X.T.TOOLS)
            row = eng.generate([ids], [R.seed_of(f"latency|{b['key']}|{arm}")], 1024, max_batch=1, stop_fn=R.loop_fn)[0]
            total = time.perf_counter() - t0
            out["reply"].append({"arm": arm, "item": b["item"], "effort": b["effort"], "judge_s": tj, "total_s": total, "tokens": len(row["tokens"]),
                                 "think": eng.split(tail + row["tokens"])["think_len"], "prompt_tokens": len(ids)})
    for arm in ("none", "prompt", "gate"):
        v = [x for x in out["reply"] if x["arm"] == arm]
        print("reply", arm, pct([x["total_s"] for x in v]), "| judge part", f"{np.median([x['judge_s'] for x in v]):.3f}", "| tokens", np.median([x["tokens"] for x in v]),
              "| prompt tokens", np.median([x["prompt_tokens"] for x in v]), flush=True)
    out["gpu_after"] = gpu()
    json.dump(out, open(f"{E8.X.RAW}/latency.json", "w"))
    print("gpu after", out["gpu_after"], "\nLATENCY_DONE", flush=True)


if __name__ == "__main__":
    main()
