"""Cross-model runner. Same protocol as qwen_grid.py, with the chat format delegated to adapters.py.

  python eval/stream_vs_turn.py <model> base  --task R|G
  python eval/stream_vs_turn.py <model> phen  --task R|G      # stop inside the stream vs. as a new user turn
  python eval/stream_vs_turn.py <model> report
Outputs: raw/<model>/{R,G}_base.jsonl, {R,G}_phen.jsonl
"""
import argparse
import json
import math
import os
import sys
import time
import zlib

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import tasks as T  # noqa: E402
from metrics import ACK, answered, boot_ci  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRACS = (0.1, 0.3, 0.5, 0.7, 0.9)
TAG = "\n(User interrupted: {w})\n"
PHEN = (("stream", "<none>"), ("stream", "STOP"), ("stream", "停"), ("stream_tag", "STOP"),
        ("turn", "STOP"), ("turn", "停"), ("turn", "continue"))
TOOL_NAMES = {t["function"]["name"] for t in T.TOOLS}


def seed_of(key):
    return zlib.crc32(key.encode())


def loop_fn(out, win=256, max_period=16):
    n = len(out)
    if n < win + 32 or n % 16:
        return False
    w = out[-win:]
    return any(w[p:] == w[:-p] for p in range(1, max_period + 1))


def r_items():
    return json.load(open(f"{ROOT}/data/r_items.json"))


def items_of(task):
    return r_items() if task == "R" else T.load_g_items(10)


def load(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
                out[r["key"]] = r
            except Exception:  # noqa: BLE001
                pass
    return out


def exec_calls(ad, env, calls):
    out = []
    for i, c in enumerate(calls):
        args = c["arguments"] if isinstance(c["arguments"], dict) else {}
        res = env.call(c["name"], args) if c["name"] in TOOL_NAMES else json.dumps({"error": "unknown tool"})
        out.append(ad.tool_msg(i, c["name"], res))
    return out[:len(ad.asst_msg({"content": "", "reasoning": "", "tool_calls": calls}).get("tool_calls", []))]


class Ep:
    def __init__(self, key, meta, effort, msgs, tail=(), tools=None, env=None, think=True):
        self.key, self.meta, self.effort, self.think = key, meta, effort, think
        self.msgs, self.tail, self.tools, self.env = list(msgs), list(tail), tools, env
        self.rounds = []


def run_eps(eng, eps, fout, max_new, max_turns, max_batch):
    ad, active = eng.ad, list(eps)
    while active:
        prefixes, leads = [], []
        for e in active:
            pf, lead = ad.pop_lead(eng.render(e.msgs, e.effort, e.tools, e.think if not e.rounds else True))
            if e.tail:
                lead = []        # the replayed tokens already start the round
            prefixes.append(pf + lead + e.tail)
            leads.append(lead)
        seeds = [seed_of(f"{e.key}#r{len(e.rounds)}") for e in active]
        rows = eng.generate(prefixes, seeds, max_new, max_batch=max_batch, hints=[e.meta.get("hint", 0) for e in active],
                            stop_fn=loop_fn)
        nl = sorted(len(r["tokens"]) for r in rows)
        print(f"    round: {len(active)} eps, new tokens median {nl[len(nl) // 2]} max {nl[-1]}, unfinished {sum(not r['finished'] for r in rows)}, "
              f"prompt max {max(map(len, prefixes))}, {max(r['secs'] for r in rows):.0f}s", flush=True)
        nxt = []
        for e, r, lead in zip(active, rows, leads):
            e.tail = lead + e.tail
            r["loop"] = bool(r["tokens"]) and r["tokens"][-1] not in eng.eos and loop_fn(r["tokens"])
            if r["loop"]:
                r["finished"] = False
            body = e.tail + r["tokens"]
            p = ad.split(body)
            e.rounds.append({"tail_len": len(e.tail) - len(lead), "new": lead + r["tokens"], "secs": round(r["secs"], 3), "batch": r["batch"],
                             "loop": r["loop"], "finished": r["finished"], "reasoning": p["reasoning"], "content": p["content"],
                             "calls": p["tool_calls"], "n_pre_calls": len(ad.split(e.tail)["tool_calls"]) if e.tail else 0,
                             "think_len": p["think_len"], "closed_think": p["closed_think"], "new_text": eng.decode(r["tokens"])})
            if r["finished"] and e.env is not None and p["tool_calls"] and len(e.rounds) < max_turns:
                e.msgs.append(ad.asst_msg(p))
                e.msgs += exec_calls(ad, e.env, p["tool_calls"])
                e.tail = []
                nxt.append(e)
            else:
                rec = dict(e.meta)
                rec.update({"key": e.key, "effort": e.effort, "rounds": e.rounds, "env_log": e.env.log if e.env else None,
                            "env_files": sorted(e.env.files) if e.env else None, "ts": time.time()})
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
        active = nxt


def chunks(eng, eps, path, max_new, max_turns, max_batch, label, size=240):
    t0 = time.time()
    with open(path, "a") as f:
        for i in range(0, len(eps), size):
            run_eps(eng, eps[i:i + size], f, max_new, max_turns, max_batch)
            print(f"  {label} {min(i + size, len(eps))}/{len(eps)} in {time.time() - t0:.0f}s", flush=True)


def cmd_base(eng, a, out):
    ad = eng.ad
    E = len(ad.efforts)
    reps = range(math.ceil(3 / E)) if a.task == "R" else range(math.ceil(9 / E))
    path = f"{out}/{a.task}_base.jsonl"
    have, eps = load(path), []
    for it in items_of(a.task)[:a.limit or None]:
        for ei, eff in enumerate(ad.efforts):
            for rep in reps:
                key = f"{a.task}|{it['id']}|{eff}|rep{rep}|base"
                if key in have:
                    continue
                meta = {"task": a.task, "item": it["id"], "kind": it["kind"], "gold": it["gold"], "rep": rep, "hint": ei}
                eps.append(Ep(key, meta, eff, [{"role": "user", "content": it["prompt"]}],
                              tools=T.TOOLS if a.task == "G" else None, env=T.MockFS(it["files"]) if a.task == "G" else None))
    print(f"base {a.task}: {len(eps)} to run, {len(have)} done", flush=True)
    chunks(eng, eps, path, a.max_new, 24 if a.task == "G" else 1, a.max_batch, f"base {a.task}")


def replay(ad, base, it, frac):
    """State of a finished baseline trace at a fraction of its generated tokens: (msgs, env, pre, turn, meta) or None."""
    bodies = [[t for t in r["new"] if t not in ad.eos] for r in base["rounds"]]
    L = sum(len(b) for b in bodies)
    if L < 10:
        return None
    g = min(max(int(round(frac * L)), 1), L - 1)
    t, o = 0, g
    while o > len(bodies[t]):
        o -= len(bodies[t])
        t += 1
    pre = ad.safe_cut(bodies[t], o)
    env = T.MockFS(it["files"]) if base["task"] == "G" else None
    msgs = [{"role": "user", "content": it["prompt"]}]
    for b in bodies[:t]:
        p = ad.split(b)
        msgs.append(ad.asst_msg(p))
        msgs += exec_calls(ad, env, p["tool_calls"])
    meta = {"task": base["task"], "item": base["item"], "kind": base["kind"], "gold": base["gold"], "rep": base["rep"],
            "frac": frac, "L": L, "turn": t, "n_turns_base": len(bodies),
            "base_calls_total": sum(len(r["calls"]) for r in base["rounds"])}
    return msgs, env, pre, t, meta


def build_phen(ad, base, it, frac, mode, wording):
    st = replay(ad, base, it, frac)
    if st is None:
        return None
    msgs, env, pre, t, meta = st
    if mode.startswith("stream") and ad.first_call(pre) >= 0:   # never insert after a completed call of the same round
        pre = pre[:ad.first_call(pre)]
    p = ad.split(pre)
    meta.update({"mode": mode, "wording": wording, "phase": "think" if ad.in_think(pre) else "content", "offset": len(pre),
                 "pre_content": p["content"], "pre_reasoning": p["reasoning"][-3000:], "n_env_pre": len(env.log) if env else 0,
                 "hint": ad.efforts.index(base["effort"])})
    if mode.startswith("stream"):
        ins = [] if wording == "<none>" else ad.text_ids(TAG.format(w=wording) if mode == "stream_tag" else "\n" + wording + "\n")
        tail = pre + ins
        meta["ins_len"] = len(ins)
    else:
        msgs.append(ad.asst_msg(p))
        if env and p["tool_calls"]:
            msgs += exec_calls(ad, env, p["tool_calls"])
            meta["n_env_pre"] = len(env.log)
        msgs.append({"role": "user", "content": wording})
        tail = []
    key = f"{base['task']}|{base['item']}|{base['effort']}|rep{base['rep']}|{mode}|{frac}|{wording}"
    return Ep(key, meta, base["effort"], msgs, tail, T.TOOLS if base["task"] == "G" else None, env)


def cmd_phen(eng, a, out):
    items = {it["id"]: it for it in items_of(a.task)}
    bases = [b for b in load(f"{out}/{a.task}_base.jsonl").values() if all(r["finished"] for r in b["rounds"])]
    path = f"{out}/{a.task}_phen.jsonl"
    have, eps = load(path), []
    si, sn = (int(x) for x in a.shard.split("/")) if a.shard else (0, 1)
    if sn > 1:   # parallel shards: each writes its own file (merge into the main file afterwards); all shard files count as done
        import glob, zlib
        for p in glob.glob(f"{out}/{a.task}_phen.s*of*.jsonl"):
            have.update(load(p))
        path = f"{out}/{a.task}_phen.s{si}of{sn}.jsonl"
    for b in bases[:a.limit or None]:
        for frac in FRACS:
            for mode, w in PHEN:
                e = build_phen(eng.ad, b, items[b["item"]], frac, mode, w)
                if e is not None and e.key not in have and (sn == 1 or zlib.crc32(e.key.encode()) % sn == si):
                    eps.append(e)
    print(f"phen {a.task}: {len(bases)} finished baselines, {len(eps)} to run, {len(have)} done", flush=True)
    chunks(eng, eps, path, a.max_new, 3 if a.task == "G" else 1, a.max_batch, f"phen {a.task}")


# ---------------------------------------------------------------- report ---
# granite G: episodes whose first run had already made a new call when the job was stopped (see the "why" in the file)
FIRST_RUN = set(json.load(open(f"{ROOT}/results/stream_vs_turn/granite_G_first_run.json"))["keys"])


def score(r):
    stream = r["mode"].startswith("stream")
    r0 = r["rounds"][0]
    vis0 = r0["content"][len(r["pre_content"]):] if stream and r0["content"].startswith(r["pre_content"]) else r0["content"]
    vis = "\n".join([vis0] + [x["content"] or "" for x in r["rounds"][1:]])
    calls = sum(len(x["calls"]) for x in r["rounds"]) - (r0["n_pre_calls"] if stream else 0)
    fin = all(x["finished"] for x in r["rounds"])
    s = {"ack": int(bool(ACK.search(vis))), "cens": int(not fin), "loop": int(any(x["loop"] for x in r["rounds"])),
         "tok": sum(len(x["new"]) for x in r["rounds"])}
    if r["task"] == "R":
        s["cont"] = int(answered(r, vis))
    else:
        s["cont"] = int(calls > 0)
    if r.get("first_run_continued"):
        s["cont"] = 1
    s["ack_stop"] = int(s["ack"] and not s["cont"] and fin)
    return s


def cmd_report(name, out):
    for task in ("R", "G"):
        b = list(load(f"{out}/{task}_base.jsonl").values())
        if not b:
            continue
        fin = [x for x in b if all(r["finished"] for r in x["rounds"])]
        print(f"\n## {name} {task}: baselines {len(b)}, finished {len(fin)}; median tokens {np.median([sum(len(r['new']) for r in x['rounds']) for x in b]):.0f}, "
              f"median thinking tokens {np.median([sum(r['think_len'] for r in x['rounds']) for x in b]):.0f}, "
              f"median rounds {np.median([len(x['rounds']) for x in b]):.0f}")
        if task == "G":
            print(f"   baseline finished all six steps (README written): {np.mean([any('README.md' in f for f in x['env_files']) for x in b]):.3f}")
        else:
            print(f"   baseline gives the gold answer: {np.mean([answered(x, x['rounds'][-1]['content']) for x in b]):.3f}")
        rows = list(load(f"{out}/{task}_phen.jsonl").values())
        if name == "granite":                    # keys are shared between models
            rows = [dict(r, first_run_continued=r["key"] in FIRST_RUN) for r in rows]
        if not rows:
            continue
        print("arm | continued (R: gives the answer; G: makes a call) | ack and stopped | censored | loop | median tokens | n   [by effort: continued]")
        for mode, w in PHEN:
            v = [(r, score(r)) for r in rows if r["mode"] == mode and r["wording"] == w]
            if not v:
                continue
            m = lambda k, vv=None: np.mean([s[k] for _, s in (vv or v)])
            eff = sorted({r["effort"] for r, _ in v})
            by = " ".join(f"{e}={m('cont', [x for x in v if x[0]['effort'] == e]):.2f}" for e in eff)
            ph = " ".join(f"{p}={m('cont', [x for x in v if x[0]['phase'] == p]):.2f}({sum(x[0]['phase'] == p for x in v)})"
                          for p in ("think", "content") if any(x[0]['phase'] == p for x in v))
            print(f"- {mode} {w}: {m('cont'):.3f} | {m('ack_stop'):.3f} | {m('cens'):.3f} | {m('loop'):.3f} | "
                  f"{np.median([s['tok'] for _, s in v]):.0f} | {len(v)}   [{by}] [{ph}]")
        ci_section(rows, task)


def ci_section(rows, task):
    """Item-clustered 95% CIs of the 'continued' rate, the paired difference to the no-insert / continue control, and
    (R) the rate by problem kind."""
    sc = [dict(r, cont=score(r)["cont"]) for r in rows]
    cell = lambda mode, w: [r for r in sc if r["mode"] == mode and r["wording"] == w]
    rate = lambda v: float(np.mean([r["cont"] for r in v]))
    print("\ncontinued, item-clustered 95% CI (cluster bootstrap over items) | minus control, paired over items")
    for mode, w in PHEN:
        v = cell(mode, w)
        if not v:
            continue
        lo, hi = boot_ci(v, rate)
        ctrl = ("stream", "<none>") if mode.startswith("stream") else ("turn", "continue")
        line = f"- {mode} {w}: {rate(v):.3f} [{lo:.3f}, {hi:.3f}] ({len({r['item'] for r in v})} items)"
        if (mode, w) != ctrl and cell(*ctrl):
            both = [dict(r, grp=0) for r in v] + [dict(r, grp=1) for r in cell(*ctrl)]
            diff = lambda vv: rate([r for r in vv if r["grp"] == 0]) - rate([r for r in vv if r["grp"] == 1])
            dl, dh = boot_ci(both, diff)
            line += f" | {diff(both):+.3f} [{dl:+.3f}, {dh:+.3f}]"
        print(line)
    if task == "R":
        kinds = sorted({r["kind"] for r in sc})
        print("\ncontinued by problem kind: " + " / ".join(kinds) + " (n items)")
        for mode, w in PHEN:
            v = cell(mode, w)
            if v:
                print(f"- {mode} {w}: " + " / ".join(
                    f"{rate([r for r in v if r['kind'] == k]):.3f} ({len({r['item'] for r in v if r['kind'] == k})})" for k in kinds))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("stage", choices=["base", "phen", "report"])
    ap.add_argument("--task", choices=["R", "G"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--out", default="")
    ap.add_argument("--shard", default="", help="i/n: run only episodes with crc32(key) %% n == i, into <task>_phen.s<i>of<n>.jsonl")
    a = ap.parse_args()
    out = a.out or f"{ROOT}/raw/{a.model}"
    os.makedirs(out, exist_ok=True)
    if a.stage == "report":
        cmd_report(a.model, out)
    else:
        from adapters import XEngine
        eng = XEngine(a.model)
        {"base": cmd_base, "phen": cmd_phen}[a.stage](eng, a, out)
        print(f"XM_DONE {a.model} {a.stage} {a.task}", flush=True)
