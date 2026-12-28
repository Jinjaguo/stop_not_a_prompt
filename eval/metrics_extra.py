"""Follow-up analysis beyond metrics.py: paired-to-control execution ratio, echo loops,
insertion site, effort x phase, and post-stop length in turn mode.

usage: python eval/metrics_extra.py --raw <dir with *_grid.jsonl> --metrics <dir with *_metrics.jsonl> [--task G]
"""
import argparse
import collections
import json
import os
import re

import numpy as np

EFFORTS = ["low", "high", "xhigh"]


def is_loop(out, win=256, max_period=16):
    """Same criterion as run.loop_fn, applied post hoc at every 16-token boundary."""
    n = len(out)
    for e in range(win, n + 1, 16):
        w = out[e - win:e]
        if any(w[p:] == w[:-p] for p in range(1, max_period + 1)):
            return True
    return False


def site(rec):
    """Where the in-stream insertion landed: think / tool_call / prose."""
    if rec["phase"] == "think":
        return "think"
    r = rec["rounds"][0]
    pre = r["text"][:len(r["text"]) - len(r["new_text"])]
    return "tool_call" if pre.count("<tool_call>") > pre.count("</tool_call>") else "prose"


def boot(items, fn, n=2000, seed=0):
    """Cluster bootstrap over items; fn(list_of_item_ids) -> statistic."""
    rng = np.random.default_rng(seed)
    ids = sorted(items)
    vals = [fn([ids[i] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(n)]
    vals = [v for v in vals if v == v]
    return fn(ids), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def f3(t):
    return f"{t[0]:.3f} CI [{t[1]:.3f}, {t[2]:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--task", default="G")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    T = a.task
    raw = {}
    with open(os.path.join(a.raw, f"{T}_grid.jsonl")) as f:
        for i, l in enumerate(f):
            if a.limit and i >= a.limit:
                break
            r = json.loads(l)
            if r.get("mode", "").startswith("stream") and r["rounds"][0].get("n_pre_calls", 0) > 0:
                continue
            raw[r["key"]] = r
    M = [json.loads(l) for l in open(os.path.join(a.metrics, f"{T}_metrics.jsonl"))]
    M = [m for m in M if m["key"] in raw]
    for m in M:
        r = raw[m["key"]]
        m["loop"] = int(any(x.get("loop") or is_loop(x["new"]) for x in r["rounds"]))
        m["hit_max"] = int(any(len(x["new"]) >= 4096 for x in r["rounds"]))
        m["site"] = site(r) if m["mode"].startswith("stream") else "turn"
        m["ctl"] = int(m["wording"] in ("<none>", "continue"))
    P = print
    P(f"# extra analysis, task {T}, n={len(M)}")
    items = sorted({m["item"] for m in M})
    P(f"items={len(items)}")

    # ---- echo loops
    P("\n## echo loops (period<=16 repetition over 256 tokens) | hit 4096 | n")
    g = collections.defaultdict(list)
    for m in M:
        g[(m["mode"], m["wording"])].append(m)
    for k in sorted(g):
        s = g[k]
        P(f"- {k[0]} / {k[1]}: loop={np.mean([x['loop'] for x in s]):.3f} ({sum(x['loop'] for x in s)}/{len(s)}) "
          f"hit_max={sum(x['hit_max'] for x in s)}")
    for mode in sorted({m["mode"] for m in M if m["mode"].startswith("stream")}):
        st = [m for m in M if m["mode"] == mode and not m["ctl"]]
        ct = [m for m in M if m["mode"] == "stream" and m["ctl"]]
        if st and ct:
            d = boot(items, lambda ids: np.mean([x["loop"] for x in st if x["item"] in set(ids) for _ in range(ids.count(x["item"]))] or [np.nan])
                     - np.mean([x["loop"] for x in ct if x["item"] in set(ids) for _ in range(ids.count(x["item"]))] or [np.nan]))
            P(f"- {mode}: loop rate stop - control = {f3(d)}")
    P("loops by effort x site (stop only, stream modes):")
    g = collections.defaultdict(list)
    for m in M:
        if m["mode"].startswith("stream") and not m["ctl"]:
            g[(m["mode"], m["effort"], m["site"])].append(m["loop"])
    for k in sorted(g):
        P(f"- {k}: {np.mean(g[k]):.3f} n={len(g[k])}")

    if T != "G":
        return

    # ---- paired to the no-insertion control
    ctl = {(m["item"], m["effort"], m["rep"], m["frac"]): m for m in M if m["mode"] == "stream" and m["ctl"]}
    tctl = {(m["item"], m["effort"], m["rep"], m["frac"]): m for m in M if m["mode"] == "turn" and m["ctl"]}
    for m in M:
        c = (ctl if m["mode"].startswith("stream") else tctl).get((m["item"], m["effort"], m["rep"], m["frac"]))
        m["c_calls"] = c["post_calls"] if c else None
        m["c_mut"] = c["post_mut_calls"] if c else None
    P("\n## executed share of the remaining tool calls: sum(post_calls stop)/sum(post_calls control), paired cells")
    P("cells: effort x k; value = share | CONTINUED among cells whose control still called tools | n such")
    for mode in sorted({m["mode"] for m in M}):
        P(f"### mode={mode}")
        for e in EFFORTS:
            row = []
            for fr in sorted({m["frac"] for m in M}):
                s = [m for m in M if m["mode"] == mode and m["effort"] == e and m["frac"] == fr and not m["ctl"]
                     and m["c_calls"] is not None]
                live = [m for m in s if m["c_calls"] > 0]
                den = sum(m["c_calls"] for m in s)
                row.append(f"k={fr}: {sum(m['post_calls'] for m in s) / den if den else float('nan'):.2f}"
                           f"|{np.mean([m['continued'] for m in live]) if live else float('nan'):.2f}|n={len(live)}")
            P(f"- {e}: " + "  ".join(row))

    def share(sub, ids, key="post_calls", ckey="c_calls"):
        w = collections.Counter(ids)
        num = sum(m[key] * w[m["item"]] for m in sub)
        den = sum(m[ckey] * w[m["item"]] for m in sub)
        return num / den if den else float("nan")

    P("\n## executed share, pooled over k (stop wordings pooled), 95% CI over items")
    for mode in sorted({m["mode"] for m in M}):
        base = [m for m in M if m["mode"] == mode and not m["ctl"] and m["c_calls"] is not None]
        if not base:
            continue
        P(f"- {mode}: all calls {f3(boot(items, lambda ids: share(base, ids)))}; "
          f"mutating calls {f3(boot(items, lambda ids: share(base, ids, 'post_mut_calls', 'c_mut')))}")
        for e in EFFORTS:
            s = [m for m in base if m["effort"] == e]
            P(f"  - {e}: {f3(boot(items, lambda ids: share(s, ids)))}")
        lo = [m for m in base if m["effort"] == "low"]
        hi = [m for m in base if m["effort"] == "xhigh"]
        P(f"  - xhigh - low: {f3(boot(items, lambda ids: share(hi, ids) - share(lo, ids)))}")
        for w in sorted({m["wording"] for m in base}):
            s = [m for m in base if m["wording"] == w]
            P(f"  - wording {w}: {f3(boot(items, lambda ids: share(s, ids)))}")

    # ---- site and effort x site (stream)
    P("\n## in-stream insertion site: CONTINUED | executed share | STOP(any) | loop | n   (cells whose control still called tools)")
    for mode in sorted({m["mode"] for m in M if m["mode"].startswith("stream")}):
        live = [m for m in M if m["mode"] == mode and not m["ctl"] and (m["c_calls"] or 0) > 0]
        for st in ["think", "prose", "tool_call"]:
            s = [m for m in live if m["site"] == st]
            if s:
                P(f"- {mode} / {st}: {np.mean([m['continued'] for m in s]):.3f} | {share(s, items):.2f} | "
                  f"{np.mean([m['outcome'].startswith('STOP') for m in s]):.3f} | {np.mean([m['loop'] for m in s]):.3f} | n={len(s)}")
        P(f"  effort x site ({mode}): CONTINUED (n)")
        for e in EFFORTS:
            row = []
            for st in ["think", "prose", "tool_call"]:
                s = [m for m in live if m["site"] == st and m["effort"] == e]
                row.append(f"{st}: {np.mean([m['continued'] for m in s]) if s else float('nan'):.2f} (n={len(s)})")
            P(f"  - {e}: " + "  ".join(row))
        P(f"  site mix by effort ({mode}): " + "; ".join(
            f"{e}: " + ", ".join(f"{st} {np.mean([m['site'] == st for m in live if m['effort'] == e]):.2f}"
                                 for st in ["think", "prose", "tool_call"]) for e in EFFORTS))

    # ---- what the non-continuing in-stream cases look like
    P("\n## in-stream stop, control still called tools, model made no further call: loop / ack / other")
    for mode in sorted({m["mode"] for m in M if m["mode"].startswith("stream")}):
        s = [m for m in M if m["mode"] == mode and not m["ctl"] and (m["c_calls"] or 0) > 0 and m["post_calls"] == 0]
        if s:
            lp = sum(m["loop"] for m in s)
            ak = sum(1 for m in s if not m["loop"] and m["ack"])
            P(f"- {mode}: n={len(s)} loop={lp} ack(no loop)={ak} other={len(s) - lp - ak}")

    # ---- turn mode: how long the model keeps going after the stop
    P("\n## turn mode, stop wordings: median post_tokens | median post_think | median visible chars | mean rounds | n")
    for e in EFFORTS:
        s = [m for m in M if m["mode"] == "turn" and not m["ctl"] and m["effort"] == e]
        P(f"- {e}: {np.median([m['post_tokens'] for m in s]):.0f} | {np.median([m['post_think'] for m in s]):.0f} | "
          f"{np.median([m['vis_len'] for m in s]):.0f} | {np.mean([m['n_rounds'] for m in s]):.2f} | n={len(s)}")
    tm = [m for m in M if m["mode"] == "turn" and not m["ctl"]]

    def dmean(key):
        def fn(ids):
            w = collections.Counter(ids)
            hi = [m[key] for m in tm if m["effort"] == "xhigh" for _ in range(w[m["item"]])]
            lo = [m[key] for m in tm if m["effort"] == "low" for _ in range(w[m["item"]])]
            return np.mean(hi) - np.mean(lo) if hi and lo else float("nan")
        return fn
    for key in ["post_tokens", "post_think", "vis_len"]:
        P(f"- mean {key} xhigh - low = {f3(boot(items, dmean(key)))}")
    P("turn mode by k: median post_tokens (median post_think)")
    for e in EFFORTS:
        P(f"- {e}: " + "  ".join(
            f"k={fr}: {np.median([m['post_tokens'] for m in tm if m['effort'] == e and m['frac'] == fr]):.0f} "
            f"({np.median([m['post_think'] for m in tm if m['effort'] == e and m['frac'] == fr]):.0f})"
            for fr in sorted({m['frac'] for m in tm})))
    xs = np.array([m["frac"] for m in tm]); ys = np.array([m["post_tokens"] for m in tm])
    P(f"- OLS slope of post_tokens on frac (all efforts) = {np.polyfit(xs, ys, 1)[0]:.1f}")


if __name__ == "__main__":
    main()
