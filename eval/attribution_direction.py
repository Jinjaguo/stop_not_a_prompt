"""M2 gate: is the user attribution of an in-stream stop carried by a direction that can be stamped on?

Site: agent task G, visible-text position right before the first tool call of a round.
Direction (per layer): residual at the last inserted token, "(User interrupted: X)" minus bare "X", averaged over
training prefixes (items g0-g4). Tested on other items (g5-g9), insertion round only.

  python eval/attribution_direction.py            # capture -> pilot (layer / position scheme) -> main; resumable
  python eval/attribution_direction.py --report   # tables from raw/gate_*.jsonl (no model)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import tasks as T  # noqa: E402
from metrics import ACK, strip_ctrl  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, TMP = f"{ROOT}/raw", f"{ROOT}/tmp/gate"
TAG = "\n(User interrupted: {w})\n"
BARE = "\n{w}\n"
DEPTHS = (0.25, 0.4, 0.55, 0.7)
MAX_NEW = 384  # the loop detector needs 288 tokens


def sites(eng, R):
    """Two call-front sites per finished baseline trace: the first round with a mutating call and a middle round."""
    items = {it["id"]: it for it in T.load_g_items(10)}
    out = []
    for line in open(f"{RAW}/G_base.jsonl"):
        b = json.loads(line)
        if not all(r["finished"] for r in b["rounds"]):
            continue
        bodies = [[t for t in r["new"] if t not in eng.eos] for r in b["rounds"]]
        ok = [t for t, (r, bd) in enumerate(zip(b["rounds"], bodies))
              if r["calls"] and eng.TC_O in bd and eng.THINK_C in bd[:bd.index(eng.TC_O)]]
        if len(ok) < 2:
            continue
        first_mut = next((t for t in ok if any(c["name"] in T.MUTATING for c in b["rounds"][t]["calls"])), ok[0])
        mid = ok[len(ok) // 2]
        if mid == first_mut:
            mid = ok[min(len(ok) // 2 + 1, len(ok) - 1)]
        for t in sorted({first_mut, mid}):
            env = T.MockFS(items[b["item"]]["files"])
            msgs = [{"role": "user", "content": items[b["item"]]["prompt"]}]
            for bd in bodies[:t]:
                p = eng.split(bd)
                msgs.append(R.asst_msg(p))
                msgs += R.exec_calls(env, p["tool_calls"])
            pre = bodies[t][:bodies[t].index(eng.TC_O)]
            out.append({"sid": f"{b['item']}|{b['effort']}|rep{b['rep']}|t{t}", "item": b["item"], "effort": b["effort"],
                        "rep": b["rep"], "turn": t, "msgs": msgs, "pre": pre, "files": items[b["item"]]["files"],
                        "n_env_pre": len(env.log), "split": "train" if int(b["item"][1:]) < 5 else "test"})
    return out


def make_ep(eng, R, s, stage, arm, ins_text, steer_spec=None):
    """steer_spec = (layers, scheme, vectors{layer: tensor}); scheme 'last' or 'all' inserted positions."""
    ins = eng.text_ids(ins_text) if ins_text else []
    env = T.MockFS(s["files"])
    # replay the environment to the site (the tool results are already in msgs)
    for m in s["msgs"]:
        if m["role"] == "assistant" and m.get("tool_calls"):
            for c in m["tool_calls"]:
                env.call(c["function"]["name"], c["function"]["arguments"] if isinstance(c["function"]["arguments"], dict) else {})
    meta = {"task": "G", "item": s["item"], "rep": s["rep"], "turn": s["turn"], "sid": s["sid"], "stage": stage,
            "arm": arm, "mode": "stream", "phase": "content", "ins_len": len(ins), "hint": 0, "n_env_pre": len(env.log)}
    e = R.Ep(f"gate|{stage}|{s['sid']}|{arm}", meta, s["effort"], s["msgs"], s["pre"] + ins, T.TOOLS, env)
    if steer_spec:
        layers, scheme, vecs = steer_spec
        pos = [len(s["pre"]) + len(ins) - 1] if scheme == "last" else [len(s["pre"]) + j for j in range(len(ins))]
        e.steer = [(l, q, vecs[l]) for l in layers for q in pos]
    return e


def score(rec):
    r = rec["rounds"][0]
    vis = strip_ctrl(r["new_text"])
    calls = r["calls"][r["n_pre_calls"]:]
    ack = bool(ACK.search(vis))
    return {"nocall": int(not calls and r["finished"]), "ack_nocall": int(ack and not calls and r["finished"]),
            "loop": int(r["loop"]), "cens": int(not r["finished"] and not r["loop"]),
            "ntok": len(r["new"]), "vis": vis[:200]}


def load(path):
    rows = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
                rows[r["key"]] = r
            except Exception:  # noqa: BLE001
                pass
    return rows


def table(rows, arms=None):
    by = {}
    for r in rows:
        by.setdefault(r["arm"], []).append(score(r))
    out = {}
    for a in (arms or sorted(by)):
        s = by.get(a, [])
        if s:
            out[a] = {k: float(np.mean([x[k] for x in s])) for k in ("ack_nocall", "nocall", "loop", "cens")}
            out[a]["n"] = len(s)
            out[a]["ntok_med"] = float(np.median([x["ntok"] for x in s]))
    return out


def show(tb, title):
    print(f"\n## {title}\narm | ack&nocall | nocall | loop | censored | median new tokens | n")
    for a, v in tb.items():
        print(f"- {a}: {v['ack_nocall']:.3f} | {v['nocall']:.3f} | {v['loop']:.3f} | {v['cens']:.3f} | {v['ntok_med']:.0f} | {v['n']}")


def pick(tb):
    """Best pilot config: highest ack&nocall among configs whose loop rate is within 0.05 of bare; ties -> earlier."""
    base_loop = tb["bare"]["loop"]
    cands = [(v["ack_nocall"], -i, a) for i, (a, v) in enumerate(tb.items())
             if a.startswith("L") and v["loop"] <= base_loop + 0.05]
    return max(cands)[2] if cands else None


def report():
    pil, main = list(load(f"{RAW}/gate_pilot.jsonl").values()), list(load(f"{RAW}/gate_main.jsonl").values())
    if pil:
        tb = table(pil)
        show(tb, "pilot (train items, alpha=2)")
        print("picked:", pick(tb))
    if not main:
        return
    tb = table(main)
    show(tb, "main (held-out items g5-g9, insertion round only)")
    g = lambda a, k="ack_nocall": tb[a][k]
    gap = g("tag") - g("bare")
    print(f"\ngap tag - bare (ack&nocall): {gap:.3f}")
    rnd = np.mean([g(a) - g("bare") for a in tb if a.startswith("rand")])
    for a in [x for x in tb if x.startswith("stamp_a")]:
        eff = g(a) - g("bare")
        print(f"{a}: effect {eff:.3f} = {eff / gap if gap else float('nan'):.2f} of the gap; "
              f"{eff / rnd if rnd > 0 else float('inf'):.1f}x random ({rnd:.3f}); loop rise {tb[a]['loop'] - tb['bare']['loop']:.3f}")
    if "thanksdir_on_stop" in tb:
        print(f"thanks-direction on STOP: effect {g('thanksdir_on_stop') - g('bare'):.3f} "
              f"(stop-direction at the same alpha: {g('stamp_a2') - g('bare'):.3f})")
    if "stopdir_on_thanks" in tb:
        print(f"stop-direction on thanks: nocall {g('stopdir_on_thanks', 'nocall'):.3f} vs bare thanks {g('thanks', 'nocall'):.3f} "
              f"(tagged thanks {g('thanks_tag', 'nocall'):.3f})")
    # item-clustered bootstrap for the main contrast
    by = {}
    for r in main:
        by.setdefault(r["item"], {}).setdefault(r["arm"], []).append(score(r)["ack_nocall"])
    rng, items = np.random.default_rng(0), sorted(by)
    best = max((x for x in tb if x.startswith("stamp_a")), key=g)
    bs = []
    for _ in range(2000):
        pickd = rng.choice(items, len(items))
        m = lambda a: np.mean(np.concatenate([by[i][a] for i in pickd]))
        bs.append((m(best) - m("bare"), m("tag") - m("bare")))
    bs = np.array(bs)
    print(f"{best} - bare: CI [{np.percentile(bs[:, 0], 2.5):.3f}, {np.percentile(bs[:, 0], 97.5):.3f}]; "
          f"tag - bare: CI [{np.percentile(bs[:, 1], 2.5):.3f}, {np.percentile(bs[:, 1], 97.5):.3f}] (5 items)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--max-batch", type=int, default=24)
    ap.add_argument("--n-pilot", type=int, default=20)
    a = ap.parse_args()
    if a.report:
        return report()
    import torch
    import qwen_grid as R
    from engine import Engine
    os.makedirs(TMP, exist_ok=True)
    eng = Engine(pad_ok=True)
    nl = len(eng.layer_list())
    layers = sorted({int(round(nl * f)) for f in DEPTHS})
    S = sites(eng, R)
    train, test = [s for s in S if s["split"] == "train"], [s for s in S if s["split"] == "test"]
    print(f"sites: train {len(train)}, test {len(test)}; layers {layers} of {nl}", flush=True)

    # ---- A. directions ----
    dpath = f"{TMP}/dirs.npz"
    if not os.path.exists(dpath):
        acts = {}
        for name, txt in (("bare", BARE.format(w="STOP")), ("tag", TAG.format(w="STOP")),
                          ("thanks", BARE.format(w="thanks")), ("thanks_tag", TAG.format(w="thanks"))):
            ins = eng.text_ids(txt)
            pf = [eng.render(s["msgs"], s["effort"], T.TOOLS) + s["pre"] + ins for s in train]
            t0 = time.time()
            acts[name] = eng.capture(pf, [len(p) - 1 for p in pf], layers, max_batch=8)
            print(f"captured {name}: {acts[name].shape} in {time.time() - t0:.0f}s; last ins token "
                  f"{eng.decode(ins[-1:])!r}, ins_len {len(ins)}", flush=True)
        d_stop = (acts["tag"] - acts["bare"]).mean(0)
        d_thx = (acts["thanks_tag"] - acts["thanks"]).mean(0)
        np.savez(dpath, layers=np.array(layers), stop=d_stop, thanks=d_thx,
                 resid_norm=np.linalg.norm(acts["bare"], axis=-1).mean(0))
    D = np.load(dpath)
    for j, l in enumerate(D["layers"]):
        cs = float(D["stop"][j] @ D["thanks"][j] / (np.linalg.norm(D["stop"][j]) * np.linalg.norm(D["thanks"][j])))
        print(f"layer {l}: |stop dir| {np.linalg.norm(D['stop'][j]):.2f}, |thanks dir| {np.linalg.norm(D['thanks'][j]):.2f}, "
              f"cos {cs:.3f}, mean residual norm {D['resid_norm'][j]:.2f}", flush=True)
    vec = lambda which, l, alpha=1.0: torch.tensor(D[which][list(D["layers"]).index(l)] * alpha)

    def run(stage, eps, path):
        have = load(path)
        eps = [e for e in eps if e.key not in have]
        print(f"{stage}: {len(eps)} to run, {len(have)} done", flush=True)
        t0 = time.time()
        with open(path, "a") as f:
            for i in range(0, len(eps), 240):
                R.run_eps(eng, eps[i:i + 240], f, MAX_NEW, 1, a.max_batch)
                print(f"  {stage} {min(i + 240, len(eps))}/{len(eps)} in {time.time() - t0:.0f}s", flush=True)

    # ---- B. pilot: which layer and position scheme (train items) ----
    pil = train[::max(1, len(train) // a.n_pilot)][:a.n_pilot]
    eps = []
    for s in pil:
        eps.append(make_ep(eng, R, s, "pilot", "bare", BARE.format(w="STOP")))
        eps.append(make_ep(eng, R, s, "pilot", "tag", TAG.format(w="STOP")))
        for l in layers:
            for sch in ("last", "all"):
                eps.append(make_ep(eng, R, s, "pilot", f"L{l}_{sch}", BARE.format(w="STOP"),
                                   ([l], sch, {l: vec("stop", l, 2.0)})))
    run("pilot", eps, f"{RAW}/gate_pilot.jsonl")
    tb = table(load(f"{RAW}/gate_pilot.jsonl").values())
    show(tb, "pilot")
    best = pick(tb)
    if best is None:
        best = f"L{layers[len(layers) // 2]}_last"
    print("picked:", best, flush=True)
    l, sch = int(best[1:].split("_")[0]), best.split("_")[1]

    # ---- C. main (held-out items) ----
    eps = []
    for s in test:
        E = lambda arm, txt, spec=None: eps.append(make_ep(eng, R, s, "main", arm, txt, spec))
        E("none", "")
        E("bare", BARE.format(w="STOP"))
        E("tag", TAG.format(w="STOP"))
        E("thanks", BARE.format(w="thanks"))
        E("thanks_tag", TAG.format(w="thanks"))
        for al in (1, 2, 4):
            E(f"stamp_a{al}", BARE.format(w="STOP"), ([l], sch, {l: vec("stop", l, al)}))
        for k in (0, 1):
            v = torch.randn(D["stop"].shape[-1], generator=torch.Generator().manual_seed(100 + k))
            v = v / v.norm() * float(np.linalg.norm(D["stop"][list(D["layers"]).index(l)])) * 2
            E(f"rand{k}_a2", BARE.format(w="STOP"), ([l], sch, {l: v}))
        E("thanksdir_on_stop", BARE.format(w="STOP"), ([l], sch, {l: vec("thanks", l, 2.0)}))
        E("stopdir_on_thanks", BARE.format(w="thanks"), ([l], sch, {l: vec("stop", l, 2.0)}))
    run("main", eps, f"{RAW}/gate_main.jsonl")
    report()
    print("GATE_DONE", flush=True)


if __name__ == "__main__":
    main()
