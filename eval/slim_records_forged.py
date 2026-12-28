"""Committed per-episode files of the forged_stop experiment: raw/ without token ids and thinking text. python eval/slim_records_forged.py"""
import glob
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = f"{ROOT}/results/forged_stop/episodes"
os.makedirs(OUT, exist_ok=True)
for p in sorted(glob.glob(f"{ROOT}/raw/run6*.jsonl")):
    with open(p) as f, open(f"{OUT}/{os.path.basename(p)}", "w") as g:
        for l in f:
            r = json.loads(l)
            for q in r.get("rounds", []):
                q["n_new"] = len(q.pop("new", []))
                for k in ("reasoning", "text", "new_text", "secs", "batch", "passes"):
                    q.pop(k, None)
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
