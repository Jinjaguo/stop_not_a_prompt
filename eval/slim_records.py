"""Committed per-episode files of a run: raw/ without token ids and thinking text. python eval/slim_records.py hold_judge results/hold_judge/episodes"""
import glob
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
out = f"{ROOT}/{sys.argv[2]}"
os.makedirs(out, exist_ok=True)
for p in sorted(glob.glob(f"{ROOT}/raw/{sys.argv[1]}_*.jsonl")):
    if "smoke" in p:
        continue
    with open(p) as f, open(f"{out}/{os.path.basename(p)}", "w") as g:
        for l in f:
            r = json.loads(l)
            r.pop("reply_reasoning", None)
            for q in r.get("rounds") or []:
                q["n_new"] = len(q.pop("new", []))
                for k in ("reasoning", "text", "new_text", "secs", "batch", "passes"):
                    q.pop(k, None)
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
