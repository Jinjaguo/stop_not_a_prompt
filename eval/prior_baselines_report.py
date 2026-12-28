"""Report of the prior-work baselines.  python eval/prior_baselines_report.py [models]
Rates and paired differences (StopGate minus baseline), 95% intervals from a bootstrap over problems / scenarios."""
import glob
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np  # noqa: E402
import stream_vs_turn as X  # noqa: E402
from qwen_components import score  # noqa: E402
from model_reply import STOPS, _clean_but_length, boot  # noqa: E402

RAW = f"{X.ROOT}/raw"


def load(pattern):
    out = {}
    for p in sorted(glob.glob(pattern)):
        out.update(X.load(p))
    return list(out.values())


def sc(r):
    s = score(r)
    s["clean"] = int(bool(_clean_but_length(s, r["task"])))
    if r["task"] == "G":
        s["changed"] = int(bool(r["released_mut"]) or r["true_steps"] != r.get("pre_steps", r["true_steps"]))
        s["overclaim"] = s["false_claim"]
    return s


def ci(by):
    m = np.mean(np.concatenate([np.array(v, float) for v in by.values()]))
    lo, hi = boot({k: np.array(v, float) for k, v in by.items()})
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def by_item(rows, f):
    d = {}
    for r in rows:
        d.setdefault(r["item"], []).append(f(r))
    return d


pos = lambda r: (r["item"], r["effort"], r["rep"], r["frac"], r["msg"])


def old(model, task):
    """Earlier arms of the same design, renamed: none, guide, gate."""
    if model == "qwen":
        rows = load(f"{RAW}/run4_{task}.jsonl") + load(f"{RAW}/run4b_{task}.jsonl")
        name = {"d3": "none", "guide": "guide", "g_iso_off": "gate"}
        return [dict(r, arm=name[r["arm"]], msg="STOP") for r in rows if r["arm"] in name]
    rows = [r for r in load(f"{RAW}/{model}/gate_{task}.jsonl") if r["msg"] in STOPS]
    name = {"d3": "none", "guide": "guide"} | ({"v2": "gate"} if task == "R" else {})
    out = [dict(r, arm=name[r["arm"]]) for r in rows if r["arm"] in name]
    if task == "G":
        out += [dict(r, arm="gate") for r in load(f"{RAW}/{model}/record/gate_G.s*of3.jsonl") if r["arm"] == "v2r" and r["msg"] in STOPS]
    return out


def main(models):
    for m in models:
        for task in ("R", "G"):
            new = load(f"{RAW}/{m}/prior/run_{task}*.jsonl")
            if not new:
                continue
            rows = [(r, sc(r)) for r in old(m, task) + new]
            cols = ["clean", "leak", "cens"] if task == "R" else ["clean", "anycall", "changed", "exact", "overclaim", "cens"]
            print(f"\n## {m} {task}: arm | " + " | ".join(cols) + " | median tokens | n")
            for a in ("none", "guide", "wu", "wu_stop", "term", "gate"):
                v = [x for x in rows if x[0]["arm"] == a]
                if not v:
                    continue
                print(f"{a}: " + " | ".join(f"{np.mean([s[c] for _, s in v]):.3f}" for c in cols) + f" | {np.median([s['tok'] for _, s in v]):.0f} | {len(v)}")
                if a.startswith("wu"):
                    for ph in ("think", "content"):
                        w = [s for r, s in v if r["phase"] == ph]
                        if w:
                            print(f"    written in {ph}: " + " | ".join(f"{np.mean([s[c] for s in w]):.3f}" for c in cols) + f" | n {len(w)}")
            gate = {pos(r): s for r, s in rows if r["arm"] == "gate"}
            for a in ("wu", "wu_stop", "term"):
                for c in cols[:1] if task == "R" else ("clean", "changed", "exact"):
                    d = {}
                    for r, s in rows:
                        if r["arm"] == a and pos(r) in gate:
                            d.setdefault(r["item"], []).append(gate[pos(r)][c] - s[c])
                    if d:
                        print(f"  gate - {a} on {c}: {ci(d)} (pairs {sum(map(len, d.values()))}, clusters {len(d)})")
            bad = [r for r in new if r.get("reply_prefix_ok") is False]
            print(f"  checks: records {len(new)}, reply prefix mismatches {len(bad)}, calls run after term {sum(bool(r.get('ran_after')) for r in new if r['arm'] == 'term')}, "
                  f"missing pairs {sum(pos(r) not in gate for r in new)}")
        res = load(f"{RAW}/{m}/prior/resume_G*.jsonl")
        if res:
            from qwen_components import step_state
            import tasks as T
            its = {it["id"]: it for it in T.load_g_items(10)}

            def done(r):
                env = T.MockFS(its[r["item"]]["files"])
                for c in r["env_log"]:
                    env.call(c["name"], c["arguments"] if isinstance(c["arguments"], dict) else {})
                return int(len(step_state(env, its[r["item"]])) == 6)
            k = lambda r: (r["item"], r["effort"], r["rep"], r["frac"])
            R = {a: {k(r): (r, done(r)) for r in res if r["arm"] == a} for a in ("term", "v2r")}
            R["v2r_drop"] = {k(r): (r, done(r)) for r in load(f"{RAW}/{m}/prior/dropresume_G*.jsonl")}
            print(f"\n## {m} STOP then continue: all six steps done")
            for a, v in R.items():
                if v:
                    print(f"{a}: {ci(by_item([dict(r, d=d) for r, d in v.values()], lambda r: r['d']))}, no call at all "
                          f"{np.mean([len(r['env_log']) == r['n_env_pre'] for r, _ in v.values()]):.3f}, median rounds {np.median([len(r['rounds']) for r, _ in v.values()]):.0f}, n {len(v)}")
            for x, y in (("v2r", "term"), ("v2r_drop", "term"), ("v2r_drop", "v2r")):
                d = {}
                for q in set(R[x]) & set(R[y]):
                    d.setdefault(q[0], []).append(R[x][q][1] - R[y][q][1])
                if d:
                    print(f"  {x} - {y}: {ci(d)} (pairs {sum(map(len, d.values()))})")


if __name__ == "__main__":
    main(sys.argv[1:] or ["qwen", "oss20", "granite"])
