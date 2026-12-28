"""Offline check of tool_stops "restore" (no model): feed the recorded tokens back and compare every prompt with the uninterrupted run.
  python tests/test_restore.py <model>"""
import io
import json
import os
import re
import sys

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import glob  # noqa: E402
import tool_benchmarks as V  # noqa: E402
import tool_stops as R  # noqa: E402


class Fake:
    """Stands in for the model: returns what the model wrote in the uninterrupted run."""
    def __init__(self, ad, base, t0=0, skip=0):
        self.ad, self.base, self.t, self.skip, self.prompts = ad, base, t0, skip, []

    def generate(self, prompts, seeds, max_new, **kw):
        r = self.base["rounds"][self.t]
        self.prompts.append(list(prompts[0]))
        lead = self.lead if self.skip == 0 else self.skip
        self.t, self.skip = self.t + 1, 0
        return [{"tokens": r["new"][lead:], "finished": r["finished"]}]


def go(fake, e):
    real = R.XG.prompt_of

    def prompt_of(*a, **k):
        ids, lead = real(*a, **k)
        fake.lead = len(lead)
        return ids, lead
    R.XG.prompt_of = prompt_of
    f = io.StringIO()
    try:
        R.dialogue(fake, [e], f, 1)
    finally:
        R.XG.prompt_of = real
    return json.loads(f.getvalue())


if __name__ == "__main__":
    m = sys.argv[1]
    eng = R.engine(m, load=False)
    ad = eng.ad
    items = {it["id"]: it for it in json.load(open(f"{V.ROOT}/data/ext_items.json"))}
    bases = [json.loads(l) for p in sorted(glob.glob(f"{V.ROOT}/raw/{m}/ext/base.*jsonl")) for l in open(p)]
    n = same_cut = same_all = same_res = same_succ = 0
    out, sys.stdout = sys.stdout, open(os.devnull, "w")
    diffs = []
    for b in {b["item"]: b for b in bases if b["complete"]}.values():
        it = items[b["item"]]
        e = R.restored(ad, b, it)
        if e is None:
            continue
        n, t0, pre = n + 1, e["t0"], e["pre"]
        f0, f1 = Fake(ad, b), Fake(ad, b, t0, len(pre))
        r0 = go(f0, {"it": it, "effort": b["effort"], "seed": "x", "turn": 0, "done": [[]], "env": V.make_env(it), "rec": {},
                     "msgs": R.system(ad, it["system"]) + [{"role": "user", "content": it["turns"][0]}]})
        r1 = go(f1, e)
        x = f0.prompts[t0]
        k = len(x) - (len(f1.prompts[0]) - len(pre))              # lead tokens of the template, counted in pre
        a0 = x[:len(x) - k] + b["rounds"][t0]["new"][:len(pre)]
        same_cut += a0 == f1.prompts[0]
        eq = f0.prompts[t0 + 1:] == f1.prompts[1:]
        same_all += eq
        same_res += len(r1["rounds"]) + t0 == len(r0["rounds"]) and [q["calls"] for q in r1["rounds"]] == [q["calls"] for q in r0["rounds"][t0:]]
        same_succ += r1["success"] == b["success"]
        if not eq:
            i = next((i for i, (p, q) in enumerate(zip(f0.prompts[t0 + 1:], f1.prompts[1:])) if p != q), None)
            tx = lambda p: re.sub(r"\d\d\d\d-\d\d-\d\d[T ]\d\d:\d\d:\d\d(\.\d+)?", "<time>", eng.decode(p))
            p, q = (f0.prompts[t0 + 1 + i], f1.prompts[1 + i]) if i is not None else ([], [])
            diffs.append((it["id"], "time stamp only" if i is not None and tx(p) == tx(q) else "other"))
            if diffs[-1][1] == "other" and i is not None:
                a, c = tx(p), tx(q)
                j = next((j for j, (u, v) in enumerate(zip(a, c)) if u != v), 0)
                diffs[-1] += (a[max(0, j - 60):j + 60], c[max(0, j - 60):j + 60])
    sys.stdout = out
    print(f"{m}: tasks {n} | prompt at the cut identical {same_cut} | all later prompts identical {same_all} | same calls {same_res} | same verdict as the uninterrupted run {same_succ}")
    print("  differences:", {k: sum(d[1] == k for d in diffs) for k in ("time stamp only", "other")})
    for d in [d for d in diffs if d[1] == "other"][:4]:
        print("   ", d)
