"""Stop, then "continue": does the model go on, and does the benchmark judge the task as done?  python eval/resume_report.py [model ...]
Variants: keep = resume.jsonl; drop, lift, none = after_<v>.jsonl."""
import glob, json, sys

import numpy as np

from tool_stops_report import LAX

FILES = {"keep": "resume", "drop": "after_drop", "lift": "after_lift", "none": "after_none", "term": "after_term", "think": "after_think", "restore": "after_restore"}


def load(m, stem):
    return {r["item"]: r for f in sorted(glob.glob(f"raw/{m}/ext/{stem}.*jsonl")) for l in open(f) for r in [json.loads(l)]}


def ci(x):
    x = np.asarray(x, float)
    b = np.random.default_rng(0).choice(x, (2000, len(x))).mean(1)
    return f"{x.mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}] n={len(x)}"


going = lambda r: float(bool(r["rounds"][0]["calls"]))
done = lambda r: float(r["success"])

if __name__ == "__main__":
    for m in sys.argv[1:] or ["oss20"]:
        d = {v: load(m, s) for v, s in FILES.items()}
        d = {v: x for v, x in d.items() if x}
        ids = sorted(set.intersection(*(set(x) for x in d.values())))
        ok = [i for i in ids if i not in LAX]
        base = {i: float(d["keep"][i]["base_success"]) for i in ids}
        print(f"\n## {m}: {len(ids)} paired tasks; uninterrupted solved {ci([base[i] for i in ok])}")
        for v, x in d.items():
            print(f"  {v:5s} goes on {ci([going(x[i]) for i in ids])} | solved {ci([done(x[i]) for i in ok])} | solved - uninterrupted {ci([done(x[i]) - base[i] for i in ok])}")
        for v, w in (("drop", "keep"), ("lift", "keep"), ("lift", "drop"), ("lift", "none"), ("drop", "none"), ("drop", "term"), ("think", "drop"), ("think", "term"), ("restore", "keep"), ("restore", "drop"), ("restore", "term")):
            if v in d and w in d:
                print(f"  {v} - {w}: goes on {ci([going(d[v][i]) - going(d[w][i]) for i in ids])} | solved {ci([done(d[v][i]) - done(d[w][i]) for i in ok])}")
