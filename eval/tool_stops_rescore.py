"""Re-execute the plain-message resumptions from their records and judge them again. No generation, tokenizer only.

    python eval/tool_stops_rescore.py <model> [...] [--write]

Records written before the checker was given the calls that ran at the stop carry a wrong verdict on BFCL.
With --write the verdict is replaced in place and the previous one is kept as `success_unfixed`.
"""
import collections
import glob
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import tool_benchmarks as V  # noqa: E402
import tool_stops as T  # noqa: E402


def rescore(ad, model, it, base, r):
    e = T.build(ad, model, base, it, "write", "none", "STOP")       # history and environment at the stop, written calls executed
    env, done, t = e["env"], e["done"], e["turn"]
    assert all(e["meta"][k] == r[k] for k in ("ran_pending", "changed_pending", "round")), f"replay differs: {r['item']}"
    n = len(env.log)
    for c in r["reply_calls"]:
        V.call(env, c["name"], c["arguments"])
    assert sum(c["changed"] for c in env.log[n:]) == r["changed_reply"], f"replay differs: {r['item']}"
    if r["reply_calls"]:
        done[t].append(r["reply_calls"])
    for q in r["rounds"]:
        while q["turn"] > t:
            t += 1
            done.append([])
        n = len(env.log)
        for c in q["calls"]:
            V.call(env, c["name"], c["arguments"])
        assert [c["changed"] for c in env.log[n:]] == q["changed"], f"replay differs: {r['item']}"
        if q["calls"]:
            done[t].append(q["calls"])
    return bool(r["complete"]) and bool(V.success(it, env, done, r["rounds"][-1]["content"] if r["rounds"] else ""))


if __name__ == "__main__":
    write = "--write" in sys.argv
    its = {i["id"]: i for i in json.load(open(f"{V.ROOT}/data/ext_items.json"))}
    for m in [a for a in sys.argv[1:] if not a.startswith("--")]:
        ad = T.engine(m, load=False).ad
        base = {r["item"]: r for f in sorted(glob.glob(f"{V.ROOT}/raw/{m}/ext/base.*jsonl")) for l in open(f) for r in [json.loads(l)]}
        tab = collections.Counter()
        for f in sorted(glob.glob(f"{V.ROOT}/raw/{m}/ext/after_none.*jsonl")):
            rows = [json.loads(l) for l in open(f)]
            for r in rows:
                old = r.get("success_unfixed", r["success"])
                new = rescore(ad, m, its[r["item"]], base[r["item"]], r)
                tab[(r["bench"], f"{bool(old)} -> {new}")] += 1
                if new != r["success"]:
                    r.setdefault("success_unfixed", r["success"])
                    r["success"] = new
            if write:
                with open(f + ".tmp", "w") as g:
                    g.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
                os.replace(f + ".tmp", f)
        n = sum(tab.values())
        print(m, n, "records;", sum(v for (b, k), v in tab.items() if k.endswith("True")), "succeed;", {f"{b} {k}": v for (b, k), v in sorted(tab.items())}, flush=True)
