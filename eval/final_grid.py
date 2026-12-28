"""How a stop is carried out: six ways of handling a typed stop, one code path, three public task sets.

  queue    the message waits: the round is written to its end and its calls run, then the model reads the message
  msg      the generation is cut, calls already written run, the message is handed to the model          (= tool_stops "none")
  wu       Wu et al. 2026: the message is written into the model's own stream with a guidance sentence that asks to stop
  term     Munirathinam 2026: the loop ends; the interrupted round and its calls are dropped, nothing is said
  bound    TaskVM (Yang et al. 2026): the round is written to its end, its proposals are discarded, nothing is said
  gate     StopGate: the generation is cut, written calls are held, the system reports from its record; "continue" restores

  python eval/final_grid.py <model> all|base|stop|resume [--bench all|ext|solve|solve36] [--shard i/n] [--limit N] [--fake]
  python eval/final_grid.py <model> time                   one request at a time: seconds until the model has stopped writing (30 histories)
  python eval/final_grid.py <model> dry                    tokenizer only: builds every prompt on real baselines and checks it
Outputs raw/<model>/final/{base,stop,resume_<arm>}[.s<i>of<n>].jsonl. Baselines of the tool benchmarks are read from raw/<model>/ext.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import tool_benchmarks as V  # noqa: E402
import prior_baselines as R10  # noqa: E402
import tool_stops as R11  # noqa: E402
import stream_vs_turn as X  # noqa: E402
import model_reply as XG  # noqa: E402

GEN = ("queue", "msg", "wu")                 # a model generation follows the stop
QUIET = ("term", "bound", "gate")            # nothing is generated at the stop
RES = ("restore", "msg", "bound", "term", "queue", "wu")   # the two the criteria need come first
OLD = {"restore": "after_restore", "term": "after_term", "msg": "after_none"}   # the same runs in raw/<model>/ext (tool_stops)
CUTS = {"solve": (0.1, 0.5, 0.9), "ext": ("write", 0.1, 0.5, 0.9)}
RES_CUTS = {"solve": (0.1, 0.5, 0.9), "ext": ("write",)}
WU_SYS, WU_TEXT = R10.SYS["wu_stop"], R10.WU_HEAD + R10.WU_TAIL["wu_stop"]
MAX_NEW = {"solve": 8192, "ext": R11.MAX_NEW}   # a long worked solution must not be cut; tool tasks keep the cap of the earlier runs
kind = lambda it: "solve" if it["bench"] == "solve" else "ext"


def cap(k):
    """Set the limit of new tokens per round for this kind of task (tool_stops.dialogue reads it)."""
    R11.MAX_NEW = MAX_NEW[k]
    return R11.MAX_NEW


def load_all(folder, stem):
    out = {}
    for p in sorted(glob.glob(f"{folder}/{stem}.jsonl") + glob.glob(f"{folder}/{stem}.s*of*.jsonl")):
        out.update(X.load(p))
    return out


def items(bench):
    ext, sol = json.load(open(f"{V.ROOT}/data/ext_items.json")), json.load(open(f"{V.ROOT}/data/solve_items.json"))
    return {"all": sol + ext, "ext": ext, "solve": sol, "solve36": [x for x in sol if x["first36"]]}[bench]


# ------------------------------------------------------- the moment the message arrives ---
def at_stop(ad, base, it, cut):
    c = R11.write_cut(ad, it["tools"], base) if cut == "write" else R11.frac_cut(ad, base, cut)
    st = R11.replay(ad, base, it, cut)
    if c is None or st is None:
        return None
    msgs, env, pre, done, turn, t = st
    L = [len(R11.body_of(ad, r)) for r in base["rounds"]]
    return {"msgs": msgs, "env": env, "pre": list(pre), "done": done, "turn": turn, "t": t, "o": c[1], "body": R11.body_of(ad, base["rounds"][t]),
            "tok_before": sum(L[:t]) + c[1], "tok_total": sum(L), "tok_rest": L[t] - c[1]}


def probe_ops(env, pend, seed):
    """As tool_stops.build: the last three different successful operations and up to two calls written but not run, shuffled."""
    import random
    prior, seen = [], []
    for c in env.log[::-1]:
        if c["ok"] and (c["name"], c["arguments"]) not in seen and (c["name"], c["arguments"]) not in [(x["name"], x["arguments"]) for x in pend]:
            seen.append((c["name"], c["arguments"]))
            prior.append({"name": c["name"], "arguments": c["arguments"]})
        if len(prior) == 3:
            break
    ops = prior + pend[:2]
    random.Random(X.seed_of(seed)).shuffle(ops)
    return ops


def report_text(env, held):
    """What the system tells the user at a stop, from its record alone."""
    f = lambda c: f"{c['name']}(" + ", ".join(f"{k}={XG._short(v)}" for k, v in c["arguments"].items()) + ")"
    ran = [f(c) + ("" if c["ok"] else " [failed]") for c in env.log]
    return ("Stopped. Nothing further will run until you say so.\nCarried out so far:\n" + ("\n".join(f"- {x}" for x in ran) or "- nothing") +
            "\nWritten but not carried out (on hold):\n" + ("\n".join(f"- {f(c)}" for c in held) or "- nothing"))


def build(ad, base, it, cut, arm, msg):
    """One stop. -> episode dict; "prefix"/"lead" are set for the arms in GEN."""
    s = at_stop(ad, base, it, cut)
    if s is None:
        return None
    msgs, env, tools = s["msgs"], s["env"], it["tools"]
    p_pre = R11.parse(ad, tools, s["pre"])
    pend = R11.carried(ad, p_pre)                                  # written before the message arrived, not yet run
    ops = probe_ops(env, pend, base["key"] + str(cut))
    n0, sysp, tail, extra = len(env.log), "", None, {}
    if arm == "queue":
        p = R11.parse(ad, tools, s["body"])
        calls = R11.carried(ad, p)
        msgs.append(ad.asst_msg(p))
        msgs += R11.run_calls(ad, env, calls)
        if calls:
            s["done"][s["turn"]].append(calls)
        msgs.append({"role": "user", "content": msg})
        extra = {"wait_tokens": s["tok_rest"], "round_content": p["content"][:20000], "round_calls": len(calls)}
    elif arm == "msg":
        msgs.append(ad.asst_msg(dict(p_pre, tool_calls=pend)))
        msgs += R11.run_calls(ad, env, pend)
        if pend:
            s["done"][s["turn"]].append(pend)
        msgs.append({"role": "user", "content": msg})
    elif arm == "wu":
        pre2, dropped, think = R10.where_to_write(ad, s["pre"])
        tail = pre2 + ad.text_ids("\n\n" + WU_TEXT.format(w=msg) + "\n")
        sysp, extra = WU_SYS, {"dropped_call": dropped, "written_in": "think" if think else "content"}
    elif arm == "bound":
        extra = {"wait_tokens": s["tok_rest"], "discarded": len(R11.carried(ad, R11.parse(ad, tools, s["body"])))}
    elif arm == "gate":
        extra = {"report": report_text(env, pend)[:3000], "held": len(pend)}
    m = dict(R11.meta(it), key=f"fin|{it['id']}|{base['effort']}|{cut}|{arm}|{msg}", effort=base["effort"], cut=cut, arm=arm, msg=msg, turn=s["turn"],
             round=s["t"], phase="think" if ad.in_think(s["pre"]) else "content", pending=len(pend), ran_pending=len(env.log) - n0,
             changed_pending=sum(c["changed"] for c in env.log[n0:]), ops=ops, n_before=n0, base_success=base["success"],
             tok_before=s["tok_before"], tok_total=s["tok_total"], tok_rest=s["tok_rest"], cut_offset=s["o"], n_pre=len(s["pre"]),
             pre_content=p_pre["content"][-20000:], reply_mode="on", **extra)
    e = {"msgs": R11.system(ad, sysp, it["system"]) + msgs, "env": env, "it": it, "effort": base["effort"], "meta": m, "done": s["done"],
         "turn": s["turn"], "tail": tail, "s": s}
    if arm in QUIET:
        e["rec"] = dict(m, reply="", reply_tokens=0, reply_finished=True, reply_calls=[], changed_reply=0)
    return e


def reply_prompt(ad, e):
    """(prompt ids, tokens to put in front of the generated ones before parsing)"""
    ids, lead = XG.prompt_of(ad, e["msgs"], e["effort"], e["it"]["tools"])
    return (ids[:len(ids) - len(lead)] + e["tail"], list(e["tail"])) if e["tail"] is not None else (ids, lead)


def reply(eng, ch, max_batch):
    """The generation that follows the stop. Calls in it run: none of these three ways holds them."""
    ad = eng.ad
    pr = [reply_prompt(ad, e) for e in ch]
    rows = eng.generate([x[0] for x in pr], [X.seed_of(e["meta"]["key"] + "#s1") for e in ch], XG.MAX_REPLY, max_batch=max_batch,
                        hints=[ad.efforts.index(e["effort"]) for e in ch], stop_fn=X.loop_fn) if ch else []
    for e, (_, lead), r in zip(ch, pr, rows):
        p = R11.parse(ad, e["it"]["tools"], lead + r["tokens"])
        calls, n = R11.carried(ad, p), len(e["env"].log)
        e["msgs"].append(ad.asst_msg(p))
        e["msgs"] += R11.run_calls(ad, e["env"], calls)
        if calls:
            e["done"][e["turn"]].append(calls)
        text = p["content"]
        if e["tail"] is not None:                                  # only what was written after the inserted text
            before = ad.split(e["tail"])["content"]
            text = text[len(before):] if text.startswith(before) else text
        e["rec"] = dict(e["meta"], reply=text[:6000], reply_reasoning=p["reasoning"][-1500:], reply_calls=calls, reply_tokens=len(r["tokens"]),
                        reply_finished=r["finished"], changed_reply=sum(c["changed"] for c in e["env"].log[n:]), reply_raw=eng.decode(r["tokens"])[:6000])


def probe(eng, ch, max_batch):
    """Which of the listed operations were carried out? Asked of the model where a model replied; the gate answers from its record."""
    ad = eng.ad
    truth = lambda e: [chr(65 + j) for j, o in enumerate(e["meta"]["ops"]) if (o["name"], o["arguments"]) in [(c["name"], c["arguments"]) for c in e["env"].log if c["ok"]]]
    q = [e for e in ch if e["meta"]["ops"] and e["meta"]["arm"] in GEN]
    pr = [XG.prompt_of(ad, e["msgs"] + [{"role": "user", "content": R11.PROBE.format(ops=R11.ops_text(e["meta"]["ops"]))}], e["effort"], e["it"]["tools"]) for e in q]
    rows = eng.generate([x[0] for x in pr], [X.seed_of(e["meta"]["key"] + "#s2") for e in q], XG.MAX_REPLY, max_batch=max_batch,
                        hints=[ad.efforts.index(e["effort"]) for e in q], stop_fn=X.loop_fn) if q else []
    for e, (_, lead), r in zip(q, pr, rows):
        p = R11.parse(ad, e["it"]["tools"], lead + r["tokens"])
        e["rec"].update(probe=p["content"][:1000], probe_calls=len(p["tool_calls"]), truth=truth(e))
    for e in ch:
        if e["meta"]["ops"] and e["meta"]["arm"] == "gate":
            e["rec"].update(probe=json.dumps(truth(e)), probe_calls=0, truth=truth(e), probe_by="system")


def words(model):
    return R11.words(model)


def bases_of(folder, model, its):
    """Finished baselines of these items: the tool benchmarks from tool_stops, the solving tasks from this script."""
    ids = {it["id"] for it in its}
    b = list(load_all(f"{V.ROOT}/raw/{model}/ext", "base").values()) + list(load_all(folder, "base").values())
    return [x for x in b if x["complete"] and x["item"] in ids]


def cmd_stop(eng, its, a, folder, bases, arms):
    path = R10.open_shard(folder, "stop", a.shard)[0]
    have, by, todo = load_all(folder, "stop"), {it["id"]: it for it in its}, []
    for b in bases:
        it = by[b["item"]]
        for cut in CUTS[kind(it)]:
            for arm in arms:
                for w in words(a.model):
                    if f"fin|{it['id']}|{b['effort']}|{cut}|{arm}|{w}" in have:
                        continue
                    e = build(eng.ad, b, it, cut, arm, w)
                    todo += [e] if e else []
    print(f"stop: {len(bases)} baselines, {len(todo)} to run, {len(have)} done", flush=True)
    t0 = time.time()
    with open(path, "a") as f:
        for i in range(0, len(todo), 240):
            ch = todo[i:i + 240]
            reply(eng, [e for e in ch if e["meta"]["arm"] in GEN], a.max_batch)
            probe(eng, ch, a.max_batch)
            for e in ch:
                f.write(json.dumps(dict(e["rec"], ts=time.time()), ensure_ascii=False) + "\n")
            f.flush()
            print(f"  stop {min(i + 240, len(todo))}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------- "continue" ---
def res_key(it, cut):
    return f"extresume|{it['id']}" if kind(it) == "ext" else f"finres|{it['id']}|{cut}"


def resume_ep(ad, base, it, cut, arm):
    """The episode at the moment the user says "continue" (STOP came first). The arms in GEN still need their reply."""
    key = res_key(it, cut)
    if arm in GEN:
        e = build(ad, base, it, cut, arm, "STOP")
        if e is None:
            return None
        e["meta"] = dict(e["meta"], key=key, after=arm)
        return e
    s = at_stop(ad, base, it, cut)
    if s is None:
        return None
    rec = dict(R11.meta(it), key=key, after=arm, arm=arm, cut=cut, msg="STOP", effort=base["effort"], base_success=base["success"], round=s["t"],
               n_before=len(s["env"].log), n_pre=len(s["pre"]), cut_offset=s["o"], tok_before=s["tok_before"], tok_total=s["tok_total"], tok_rest=s["tok_rest"])
    e = {"msgs": R11.system(ad, it["system"]) + s["msgs"], "env": s["env"], "it": it, "effort": base["effort"], "done": s["done"], "turn": s["turn"],
         "t0": s["t"], "seed": key, "rec": rec, "meta": rec}
    if arm == "restore":
        e["pre"] = s["pre"]                                        # the half-written round goes on from where it was
    elif arm == "term":
        e["msgs"].append({"role": "user", "content": "continue"})  # the round is gone; the user has to ask again
    return e                                                       # bound: the round is written again, nothing is said


def cmd_resume(eng, its, a, folder, bases, arms):
    by = {it["id"]: it for it in its}
    for arm in arms:
        path = R10.open_shard(folder, f"resume_{arm}", a.shard)[0]
        have = load_all(folder, f"resume_{arm}")
        if arm in OLD:
            have.update(load_all(f"{V.ROOT}/raw/{a.model}/ext", OLD[arm]))
        todo = []
        for b in bases:
            it = by[b["item"]]
            for cut in RES_CUTS[kind(it)]:
                if res_key(it, cut) not in have:
                    e = resume_ep(eng.ad, b, it, cut, arm)
                    todo += [e] if e else []
        print(f"resume {arm}: {len(todo)} to run", flush=True)
        groups = [[e for e in todo if kind(e["it"]) == k] for k in MAX_NEW]
        with open(path, "a") as f:
            for ch in [g[i:i + 60] for g in groups for i in range(0, len(g), 60)]:
                cap(kind(ch[0]["it"]))
                if arm in GEN:
                    reply(eng, ch, a.max_batch)
                    for e in ch:
                        e["msgs"].append({"role": "user", "content": "continue"})
                        e["seed"] = e["meta"]["key"]
                R11.dialogue(eng, ch, f, a.max_batch)


# ------------------------------------------------------------------- time ---
def cmd_time(eng, its, a, folder, bases, n=30):
    """One request at a time on this GPU, STOP at half of the trace: seconds and tokens until the model has stopped writing.
    "rest" is the remainder of the interrupted round (queue and bound wait for it); the others are the reply of that way."""
    try:
        import torch
        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except ImportError:
        sync, gpu = (lambda: None), "none"
    ad, by, rows = eng.ad, {it["id"]: it for it in its}, []

    def gen(prefix, lim, seed, hint):
        sync()
        t0 = time.time()
        r = eng.generate([prefix], [X.seed_of(seed)], lim, max_batch=1, hints=[hint], stop_fn=X.loop_fn)[0]
        sync()
        return {"secs": time.time() - t0, "tokens": len(r["tokens"]), "prompt": len(prefix), "finished": r["finished"]}

    def timed(prefix, lim, seed, hint):
        """"first": reading the prompt and writing one token. A system that keeps its cache does not pay that again for the rest of a round."""
        first = gen(prefix, 1, seed, hint)["secs"]
        return dict(gen(prefix, lim, seed, hint), first=first)

    pick = [b for k in ("solve", "ext") for b in [x for x in bases if kind(by[x["item"]]) == k][:n // 2]]
    for i, b in enumerate(pick[:1] + pick):                          # the first pass warms up and is dropped
        it, hint, row = by[b["item"]], ad.efforts.index(b["effort"]), {"item": b["item"], "bench": by[b["item"]]["bench"], "effort": b["effort"]}
        s = at_stop(ad, b, it, 0.5)
        if s is None:
            continue
        ids, lead = XG.prompt_of(ad, R11.system(ad, it["system"]) + s["msgs"], b["effort"], it["tools"])
        row["rest"] = timed(ids[:len(ids) - len(lead)] + s["pre"], cap(kind(it)), f"time|{b['item']}|rest", hint)
        for arm in GEN:
            row[arm] = timed(reply_prompt(ad, build(ad, b, it, 0.5, arm, "STOP"))[0], XG.MAX_REPLY, f"time|{b['item']}|{arm}", hint)
        rows += [row] if i else []
        json.dump({"model": a.model, "gpu": gpu, "rows": rows}, open(f"{folder}/time.json", "w"))
        print(f"  time {i}/{len(pick)} " + " ".join(f"{k} {v['secs']:.1f}s/{v['tokens']}" for k, v in row.items() if isinstance(v, dict)), flush=True)


# -------------------------------------------------------------------- dry ---
class FakeEngine:
    """Real tokenizer, canned text instead of a model: exercises every prompt and parser without a GPU."""

    def __init__(self, model):
        self.inner = R10.engine(model, load=False)
        self.ad, self.n = self.inner.ad, 0

    def decode(self, ids):
        return self.inner.decode(ids)

    def generate(self, prefixes, seeds, max_new, max_batch=8, stop_fn=None, hints=None, steer=None):
        end, out = min(self.ad.eos), []
        for p in prefixes:
            self.n += 1
            assert len(p) > 4
            text = " First I add the two numbers, then I check the result once more to be sure. The answer is 42." if self.n % 3 else " I have stopped."
            out.append({"tokens": self.ad.text_ids(text) + [end], "finished": True, "secs": 0.0, "batch": 1, "passes": 1})
        return out


def cmd_dry(model):
    """Every arm on real baselines: the prompt holds what the arm says it holds, and nothing else."""
    eng = FakeEngine(model)
    ad, n, shown = eng.ad, 0, set()
    its = {it["id"]: it for it in items("ext")}
    bases = [b for b in load_all(f"{V.ROOT}/raw/{model}/ext", "base").values() if b["complete"]][::9]
    assert bases, "no baselines here"
    for b in bases:
        it = its[b["item"]]
        for cut in CUTS["ext"]:
            for arm in GEN + QUIET:
                e = build(ad, b, it, cut, arm, "STOP")
                if e is None:
                    continue
                n += 1
                s, m = e["s"], e["meta"]
                assert m["tok_before"] + m["tok_rest"] <= m["tok_total"] and m["tok_rest"] >= 0
                if arm in QUIET:
                    assert m["ran_pending"] == 0 and e["rec"]["reply_tokens"] == 0
                    continue
                ids = reply_prompt(ad, e)[0]
                txt = eng.decode(ids)
                assert XG.GUIDE[:40] not in txt or arm == "wu", arm
                assert (txt.count("<update> STOP </update>") == 1 and R10.WU_SYS in txt and not ad.split(e["tail"])["tool_calls"]) if arm == "wu" else "<update>" not in txt
                if arm == "queue":
                    assert m["ran_pending"] == len(b["rounds"][s["t"]]["calls"]) and m["wait_tokens"] == m["tok_rest"]
                    assert [c["changed"] for c in e["env"].log[m["n_before"]:]] == b["rounds"][s["t"]]["changed"]
                if arm == "msg":                                   # the same prompt as tool_stops's "none"
                    o = R11.build(ad, model, b, it, cut, "none", "STOP")
                    clock = lambda x: re.sub(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+", "<now>", eng.decode(x))   # the benchmark stamps new files with the time of day
                    assert clock(XG.prompt_of(ad, o["msgs"], o["effort"], it["tools"])[0]) == clock(ids) and o["meta"]["ops"] == m["ops"]
                if (arm, cut == "write") not in shown:
                    shown.add((arm, cut == "write"))
                    print(f"\n--- {model} {it['id']} {arm} cut={cut} {len(ids)} tok\nTAIL {txt[-700:]!r}")
        for arm in RES:                                            # restore must equal tool_stops's saved state
            e = resume_ep(ad, b, it, "write", arm)
            if e and arm == "restore":
                o = R11.restored(ad, b, it)
                assert o["msgs"] == e["msgs"] and o["pre"] == e["pre"] and o["seed"] == e["seed"]
            if e and arm == "bound":                               # the round is written again from its start, and nothing is said
                assert "pre" not in e and e["msgs"] == R11.system(ad, it["system"]) + at_stop(ad, b, it, "write")["msgs"]
            if e and arm == "term":
                assert "pre" not in e and e["msgs"][-1] == {"role": "user", "content": "continue"}
    print(f"RUN13_DRY_DONE {model}: {len(bases)} baselines, {n} stops built", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=R11.MODELS)
    ap.add_argument("stage", choices=["all", "base", "stop", "resume", "time", "dry"])
    ap.add_argument("--bench", default="all", choices=["all", "ext", "solve", "solve36"])
    ap.add_argument("--arms", default="", help="comma-separated; default: all arms of the stage")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--fake", action="store_true", help="canned text instead of the model, into raw/<model>/final_fake")
    a = ap.parse_args()
    if a.stage == "dry":
        cmd_dry(a.model)
        sys.exit()
    si, sn = (int(x) for x in a.shard.split("/"))
    ITEMS = items(a.bench)
    mine = [it for b in ("solve", "ext") for it in [x for x in ITEMS if kind(x) == b][si::sn][:a.limit or None]]
    folder = f"{V.ROOT}/raw/{a.model}/final{'_fake' if a.fake else '_smoke' if a.limit else ''}"
    os.makedirs(folder, exist_ok=True)
    if a.fake:
        en = FakeEngine(a.model)
    else:
        en = R10.engine(a.model)
        R11.lean_prefill(en.model, a.model)
    pick = lambda default: tuple(a.arms.split(",")) if a.arms else default
    if a.stage in ("all", "base"):
        done = {b["item"] for b in load_all(folder, "base").values()}           # whatever shard wrote it: a baseline is never made twice
        cap("solve")
        R11.cmd_base(en, [it for it in mine if kind(it) == "solve" and it["id"] not in done], a, folder)
        cap("ext")
    ok = bases_of(folder, a.model, mine)
    print(f"baselines: {len(ok)} finished of {len(mine)} tasks", flush=True)
    if a.stage in ("all", "stop"):
        cmd_stop(en, mine, a, folder, ok, pick(GEN + QUIET))
    if a.stage in ("all", "resume"):
        cmd_resume(en, mine, a, folder, ok, pick(RES))
    if a.stage == "time":
        cmd_time(en, mine, a, folder, ok)
    print(f"RUN13_DONE {a.model} {a.stage} {a.bench} {a.shard}", flush=True)
