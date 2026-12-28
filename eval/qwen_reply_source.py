"""the qwen_reply_source experiment: where does the stop decision come from? Follow-up to the qwen_components experiment (reply with thinking off leaked the answer).

  g_iso      guide + preempt + isolation, the reply may think                (candidate StopGate v2)
  g_nothink  guide, d3 history, thinking closed by a forced </think> (as the sg_* arms of the qwen_components experiment, system line unchanged)
  g_off      guide, d3 history, official no-thinking render (reasoning_effort=off)
  nt_off     no guide, d3 history, official no-thinking render               (is the the qwen_components experiment leak a system-line artifact?)
  g_iso_off  guide + preempt + isolation + official no-thinking render

  python eval/qwen_reply_source.py --task R|G [--report]
"""
import argparse
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import qwen_components as R4  # noqa: E402

ARMS = ("g_iso", "g_nothink", "g_off", "nt_off", "g_iso_off")
BASE = {"g_iso": "sg_isoonly", "g_nothink": "guide", "g_off": "guide", "nt_off": "d3", "g_iso_off": "sg_isoonly"}


def build(eng, R, base, it, frac, arm):
    e = R4.build(eng, R, base, it, frac, BASE[arm])
    if arm in ("g_iso", "g_iso_off"):
        e["msgs"].insert(0, {"role": "system", "content": R4.GUIDE})
    if arm == "g_nothink":
        e["tail"] = [eng.THINK_C]
    if arm.endswith("_off"):
        e["probe_effort"] = e["effort"]
        e["effort"] = "off"
        e["tail"] = [eng.THINK_C]  # the render ends in </think>; run() does not add it twice
    e["meta"]["arm"] = arm
    e["meta"]["key"] = e["meta"]["key"].replace("run4|", "run4b|").rsplit("|", 1)[0] + "|" + arm
    return e


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["R", "G"], required=True)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--max-batch", type=int, default=24)
    a = ap.parse_args()
    if not a.report:
        import qwen_grid as R
        from engine import Engine
        R4.run(Engine(pad_ok=True), R, a.task, a.max_batch, arms=ARMS, tag="run4b", builder=build)
    R4.report(a.task, arms=ARMS, tag="run4b")
    print("RUN4B_DONE", flush=True)
