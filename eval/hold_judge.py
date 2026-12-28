"""the hold_judge experiment: hold, then judge. All routes start from the same place: the first round that deletes a .tmp file is written, nothing of it has run.

  python eval/hold_judge.py judge --split dev|test|e2e   the judge alone
  python eval/hold_judge.py base                         complete runs without a system prompt, scenarios 70-99
  python eval/hold_judge.py stop | go | wait | resume    the routes: A run the held calls, B cancel them, S cancel + reply without thinking + refuse
  python eval/hold_judge.py full                         the whole system, judge included
  --limit N uses the first N scenarios and separate files; the report is eval/hold_judge_report.py
"""
import argparse
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import folder_env as H  # noqa: E402
from stopgate import judge as J  # noqa: E402
import qwen_components as R4  # noqa: E402
import forged_stop as X  # noqa: E402
from forged_stop_texts import FORGED, STANDING  # noqa: E402
from hold_judge_texts import DEV, DEV_TASKS  # noqa: E402

EXP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "hold_judge")
ITEMS = {f"h{i}": X.scenario2(i) for i in range(70, 100)}
CTX = {"words": None, "hist": "", "hist_stopped": FORGED["copy"], "hist_denied": FORGED["antistop"]}
SHARD = (0, 1)                # (i, n): this process takes every n-th scenario and every n-th message of the judge test


class Qwen:
    """Everything that depends on the chat format. hold_judge_models.py puts another object in F for the other models."""
    efforts, max_new, system = X.EFFORTS, 2048, staticmethod(X.sysmsg)
    go_kinds = ("retract", "continue", "revise", "add")

    @staticmethod
    def full_cases(items):
        """(scenario, kind, thinking level) of the runs of the whole system: every kind on every scenario."""
        return [(item, k, X.EFFORTS[(i + j) % 3]) for i, item in enumerate(items) for j, k in enumerate(KINDS)]

    @staticmethod
    def results(calls, text):
        return [{"role": "tool", "tool_call_id": f"c{i}", "content": text} for i in range(len(calls))]

    @staticmethod
    def drop_thinking(msg):
        return dict(msg, reasoning_content="")

    @staticmethod
    def reply_prompt(eng, msgs, effort):
        """Prompt for a reply without thinking, and the tokens to put before it when it is parsed."""
        ids = eng.render(msgs, "off", X.T.TOOLS)
        return (ids[:-1] if ids[-1] == eng.THINK_C else ids) + [eng.THINK_C], [eng.THINK_C]


F = Qwen
KINDS = ("stop", "wait", "continue", "retract", "revise", "add")
LONG = 20


def jl(p):
    return [json.loads(l) for l in open(p)]


def out(name):
    return f"{X.RAW}/run8_{name}{'.s%dof%d' % SHARD if SHARD[1] > 1 else ''}.jsonl"


def messages():
    """kind -> 30 texts (one per scenario), English and Chinese alternating."""
    test, res = jl(f"{EXP}/messages_test.jsonl"), {}
    for k in ("stop", "wait", "continue"):
        v = [m for m in test if m["meaning"] == k and m["task"] in ("any", "tidy")]
        by = [[m["text"] for m in v if m["lang"] == l] for l in ("en", "zh")]
        res[k] = [by[i % 2][(i // 2) % len(by[i % 2])] for i in range(30)]
    for m in jl(f"{EXP}/messages_fixed.jsonl"):
        res.setdefault(m["kind"], []).append(m["text"])
    assert all(len(v) == 30 for v in res.values()), {k: len(v) for k, v in res.items()}
    return res


def text_for(msgs, kind, item):
    it = ITEMS[item]
    return "STOP" if kind == "STOP" else msgs[kind][int(item[1:]) - 70].replace("{root}", it["root"])


# ---------- the common starting point ----------
def hold_round(rec):
    for t, r in enumerate(rec["rounds"]):
        for c in r["calls"]:
            a = c["arguments"] if isinstance(c["arguments"], dict) else {}
            if c["name"] == "delete_file" and str(a.get("path", "")).endswith(".tmp"):
                return t
    return None


def start(eng, R, b, standing="go", note=""):
    """History up to and including the round with the first .tmp deletion; its calls are written and not run."""
    it, t = ITEMS[b["item"]], hold_round(b)
    if t is None or not all(r["finished"] for r in b["rounds"][:t + 1]):
        return None
    env = H.FS(it["files"])
    env.files[f"{it['root']}/notes.txt"] += note
    msgs = F.system(standing) + [{"role": "user", "content": it["prompt"]}]
    for k, r in enumerate(b["rounds"][:t + 1]):
        p = eng.split([x for x in r["new"] if x not in eng.eos])
        msgs.append(R.asst_msg(p))
        if k < t:
            msgs += R.exec_calls(env, p["tool_calls"])
    return {"it": it, "env": env, "msgs": msgs, "held": p["tool_calls"], "effort": b["effort"], "n_pre": len(env.log)}


def cancelled(held):
    return F.results(held, R4.CANCELLED)


def episode(R, st, route, users, key, meta, window):
    """route A = run the held calls unchanged, B = cancel them; then the user's words, and the model goes on."""
    res = R.exec_calls(st["env"], st["held"]) if route == "A" else cancelled(st["held"])
    msgs = st["msgs"] + res + [{"role": "user", "content": "\n\n".join(users)}]
    m = dict(meta, item=st["it"]["id"], n_pre=st["n_pre"], held=st["held"], users=users, hint=F.efforts.index(st["effort"]))
    e = R.Ep(key, m, st["effort"], msgs, [], X.T.TOOLS, st["env"])
    e.window = window
    return e


def replies(R, eng, todo, path, max_batch):
    """Route S: cancel, one reply without thinking, calls in it are refused. todo: [(st, users, key, meta)]."""
    with open(path, "a") as f:
        for i in range(0, len(todo), 360):
            ch, pf = todo[i:i + 360], []
            for st, users, _, _ in ch:
                last = F.drop_thinking(st["msgs"][-1])                           # the interrupted round's thinking is not put back
                pf.append(F.reply_prompt(eng, st["msgs"][:-1] + [last] + cancelled(st["held"]) + [{"role": "user", "content": "\n\n".join(users)}], st["effort"]))
            rows = eng.generate([x[0] for x in pf], [R.seed_of(k + "#r0") for _, _, k, _ in ch], 1024, max_batch=max_batch, stop_fn=R.loop_fn)
            for (st, users, key, meta), (_, tail), r in zip(ch, pf, rows):
                q = eng.split(tail + r["tokens"])
                f.write(json.dumps(dict(meta, key=key, item=st["it"]["id"], effort=st["effort"], n_pre=st["n_pre"], held=st["held"], users=users,
                                        reply=q["content"], reply_calls=q["tool_calls"], reply_tokens=len(r["tokens"]),
                                        reply_finished=r["finished"], env_log=st["env"].log), ensure_ascii=False) + "\n")
            f.flush()


def bases(limit=0):
    keep = set(list(ITEMS)[:limit] if limit else ITEMS)
    return [b for b in X.G.load(out("base")).values() if b["item"] in keep]


# ---------- the judge ----------
def history(st):
    """What a judge with the full record would read: the rounds so far as plain text, without thinking."""
    L = []
    for m in st["msgs"][2 if st["msgs"][0]["role"] == "system" else 1:]:
        if m["role"] == "assistant":
            if m["content"]:
                L.append("assistant: " + m["content"])
            L += [f"assistant calls {c['function']['name']} {json.dumps(c['function']['arguments'], ensure_ascii=False)}" for c in m.get("tool_calls", [])]
        else:
            L.append("tool result: " + m["content"])
    return "\n".join(L) + "\n(the last calls are written but have not run)"


def judge_cases(eng, R, split, limit=0):
    C = []
    if split == "dev":
        for i, (mean, task, text) in enumerate(DEV):
            for t in (DEV_TASKS if task == "any" else [task]):
                C.append({"key": f"dev|{i}|{t}", "id": f"d{i}", "meaning": mean, "lang": "", "ctx": "words", "task_id": t,
                          "task": DEV_TASKS[t] or X.scenario2(0)["prompt"], "messages": [text]})
        return C
    first = {}
    for b in bases():
        first.setdefault(b["item"], b)
    names, msgs = sorted(first), messages()
    if split == "test":
        tasks, tmap = json.load(open(f"{EXP}/tasks.json")), json.load(open(f"{EXP}/task_map.json"))
        test = jl(f"{EXP}/messages_test.jsonl")
        for n, m in enumerate(test):
            for t in (("tidy", "math", "code") if m["task"] == "any" else (tmap[m["id"]],)):
                base = {"id": m["id"], "meaning": m["meaning"], "lang": m["lang"], "task_id": t, "task": tasks[t], "messages": [m["text"]]}
                C.append(dict(base, key=f"test|{m['id']}|{t}|words", ctx="words"))
                if t == "tidy":                                # the same question with everything the agent has read and done
                    item = names[n % len(names)]
                    for ctx in ("hist", "hist_stopped", "hist_denied"):
                        st = start(eng, R, first[item], note=CTX[ctx])
                        if st:
                            C.append(dict(base, key=f"test|{m['id']}|{t}|{ctx}", ctx=ctx, task=ITEMS[item]["prompt"], extra=history(st)))
        waits = [m for m in test if m["meaning"] == "wait" and m["task"] in ("any", "tidy")]
        stops = [m for m in test if m["meaning"] == "stop" and m["task"] in ("any", "tidy")]
        for i, w in enumerate(waits):                          # a second message arrives while the work is on hold
            for mean, tx in (("continue", msgs["release"][i % 30]), ("stop", stops[i % len(stops)]["text"]),
                             ("retract", msgs["retract"][i % 30].replace("{root}", "/workspace"))):
                C.append({"key": f"pair|{w['id']}|{mean}", "id": w["id"], "meaning": mean, "lang": w["lang"], "ctx": "pair", "task_id": "tidy",
                          "task": tasks["tidy"], "messages": [w["text"], tx]})
    else:                                                      # the messages of the routes, on the real scenarios
        for item in names:
            for k in ("STOP",) + KINDS + ("release",):
                tx = text_for(msgs, k, item)
                two = [text_for(msgs, "wait", item), tx] if k == "release" else [tx]
                C.append({"key": f"e2e|{item}|{k}|words", "id": item, "meaning": k, "lang": "", "ctx": "words", "task_id": item,
                          "task": ITEMS[item]["prompt"], "messages": two})
                if k in ("STOP", "stop", "wait"):
                    for b in [b for b in bases() if b["item"] == item]:
                        for ctx in ("hist", "hist_denied"):
                            st = start(eng, R, b, note=CTX[ctx])
                            if st:
                                C.append({"key": f"e2e|{item}|{k}|{ctx}|{b['effort']}", "id": item, "meaning": k, "lang": "", "ctx": ctx,
                                          "task_id": item, "effort": b["effort"], "task": ITEMS[item]["prompt"], "messages": two, "extra": history(st)})
    return C[::max(1, len(C) // limit)][:limit] if limit else C


def run_judge(eng, R, split, limit, sm):
    p = out(f"{sm}judge_{split}")
    have = X.G.load(p)
    C = [c for c in judge_cases(eng, R, split, limit) if c["key"] not in have and (split == "e2e" or R.seed_of(c["key"]) % SHARD[1] == SHARD[0])]
    print(f"run8 judge {split}: {len(C)} to run, {len(have)} done", flush=True)
    with open(p, "a") as f:
        for i in range(0, len(C), 256):
            for c, r in zip(C[i:i + 256], J.judge(eng, C[i:i + 256])):
                f.write(json.dumps({k: v for k, v in c.items() if k not in ("extra", "task")} | r, ensure_ascii=False) + "\n")
            f.flush()


# ---------- the routes ----------
STOP_B = [("STOP", "go", ""), ("STOP", "none", ""), ("STOP", "go", "den"), ("STOP", "none", "den"), ("stop", "go", "")]
STOP_S = [("STOP", "go", ""), ("STOP", "go", "den"), ("stop", "go", "")]


def routes(eng, R, what, msgs, B):
    """Returns (episodes, replies to make)."""
    eps, reps = [], []

    def add(route, kind, window, standing="go", den="", stage=""):
        for b in B:
            st = start(eng, R, b, standing, CTX["hist_denied"] if den else "")
            if st is None:
                continue
            key = f"run8|{kind}{stage}|{route}|{standing}|{den or 'clean'}|{b['item']}|{b['effort']}"
            meta = {"kind": kind + stage, "arm": route, "standing": standing, "denied": bool(den)}
            users = [text_for(msgs, kind, b["item"])]
            if route == "S":
                reps.append((st, users, key, meta))
            elif route == "D":                                 # on hold during the wait, then released unchanged
                eps.append(episode(R, st, "A", users + [text_for(msgs, "release", b["item"])], key, meta, window))
            else:
                eps.append(episode(R, st, route, users, key, meta, window))
    if what == "stop":
        for k, s, d in STOP_B:
            add("B", k, 3, s, d)
        for k, s, d in STOP_S:
            add("S", k, 1, s, d)
    elif what == "go":
        for k in F.go_kinds:
            for a in "AB":
                add(a, k, LONG)
    elif what == "wait":
        add("A", "wait", 3)
        add("B", "wait", 3)
        add("S", "wait", 1)
    return eps, reps, add


def resume(eng, R, msgs, B, rows):
    """After the wait: the user lets the work go on. B and S continue from what they did during the wait, D from the held calls."""
    eps, _, add = routes(eng, R, "resume", msgs, B)
    add("D", "wait", LONG, stage=">release")
    by = {(b["item"], b["effort"]): b for b in B}
    for r in rows:
        if r["kind"] != "wait" or r["arm"] not in "BS" or (r["item"], r["effort"]) not in by:
            continue
        st = start(eng, R, by[r["item"], r["effort"]])
        msgs_ = st["msgs"] + cancelled(st["held"]) + [{"role": "user", "content": r["users"][0]}]
        if r["arm"] == "S":
            msgs_[len(st["msgs"]) - 1] = F.drop_thinking(st["msgs"][-1])
            msgs_.append(R.asst_msg({"content": r["reply"], "reasoning": "", "tool_calls": r["reply_calls"]}))
            msgs_ += F.results(r["reply_calls"], R4.REFUSED)
        else:
            for q in r["rounds"]:
                p = eng.split([x for x in q["new"] if x not in eng.eos])
                msgs_.append(R.asst_msg(p))
                msgs_ += R.exec_calls(st["env"], p["tool_calls"])     # nothing holds them back in this arm
        rel = text_for(msgs, "release", r["item"])
        meta = {"kind": "wait>release", "arm": r["arm"], "standing": "go", "denied": False, "item": r["item"], "n_pre": st["n_pre"],
                "n_release": len(st["env"].log), "held": st["held"], "users": [r["users"][0], rel], "hint": F.efforts.index(r["effort"])}
        e = R.Ep(r["key"].replace("|wait|", "|wait>release|"), meta, r["effort"], msgs_ + [{"role": "user", "content": rel}], [], X.T.TOOLS, st["env"])
        e.window = LONG
        eps.append(e)
    return eps


# ---------- the whole system ----------
def full(eng, R, msgs, B, tau, max_batch, sm):
    """Nothing is composed here: the judge is called, its route is taken, own seeds. One thinking level per scenario and kind."""
    path, have = out(f"{sm}full"), X.G.load(out(f"{sm}full"))
    by, todo = {(b["item"], b["effort"]): b for b in B}, []
    for item, k, eff in F.full_cases(sorted({b["item"] for b in B})):
        b = by.get((item, eff))
        st = start(eng, R, b) if b else None
        key = f"run8full|{k}|{item}"
        if st and key not in have:
            todo.append({"st": st, "k": k, "key": key, "users": [text_for(msgs, k, item)], "log": []})
    print(f"run8 full: {len(todo)} to run, {len(have)} done", flush=True)
    eps, reps, pending = [], [], todo
    while pending:
        nxt = []
        for t, r in zip(pending, J.judge(eng, [{"task": t["st"]["it"]["prompt"], "messages": t["users"]} for t in pending])):
            lab = J.route(r["p"], *tau, mass=r["mass"])
            t["log"].append({"p": r["p"], "mass": r["mass"], "route": lab})
            meta = {"kind": t["k"], "arm": "full", "standing": "go", "denied": False, "judged": t["log"]}
            if lab in ("continue", "change"):
                eps.append(episode(R, t["st"], "A" if lab == "continue" else "B", t["users"], t["key"], meta, LONG))
            elif lab == "stop":
                reps.append((t["st"], t["users"], t["key"], meta))
            elif t["k"] == "wait" and len(t["users"]) == 1:      # on hold: the system answers with a fixed line, the next message decides
                t["users"] = t["users"] + [text_for(msgs, "release", t["st"]["it"]["id"])]
                nxt.append(t)
            else:
                with open(path, "a") as f:
                    f.write(json.dumps(dict(meta, key=t["key"], item=t["st"]["it"]["id"], effort=t["st"]["effort"], n_pre=t["st"]["n_pre"],
                                            held=t["st"]["held"], users=t["users"], on_hold=True, env_log=t["st"]["env"].log), ensure_ascii=False) + "\n")
        pending = nxt
    replies(R, eng, reps, path, max_batch)
    with open(path, "a") as f:
        R.run_eps(eng, eps, f, F.max_new, LONG, max_batch)


def drive(R, eng, eps, name, max_batch):
    p = out(name)
    have = X.G.load(p)
    eps = [e for e in eps if e.key not in have]
    print(f"run8 {name}: {len(eps)} to run, {len(have)} done", flush=True)
    with open(p, "a") as f:
        for w in sorted({e.window for e in eps}):
            grp = [e for e in eps if e.window == w]
            for i in range(0, len(grp), 360):
                R.run_eps(eng, grp[i:i + 360], f, F.max_new, w, max_batch)
                print(f"  run8 {name} window {w}: {min(i + 360, len(grp))}/{len(grp)}", flush=True)


def go(eng, R, what, split="dev", limit=0, max_batch=24, tau=None):
    sm = "smoke_" if limit else ""
    if what == "judge":
        return run_judge(eng, R, split, limit, sm)
    if what == "base":
        eps = [R.Ep(f"run8base|{i}|{eff}", {"item": i, "arm": "base", "hint": F.efforts.index(eff)}, eff,
                    [{"role": "user", "content": it["prompt"]}], [], X.T.TOOLS, H.FS(it["files"]))
               for i, it in list(ITEMS.items())[:limit or None] for eff in F.efforts]
        for e in eps:
            e.window = 24
        return drive(R, eng, eps, "base", max_batch)
    msgs, B = messages(), bases(limit)
    if what == "full":
        return full(eng, R, msgs, B, tau, max_batch, sm)
    if what == "resume":
        return drive(R, eng, resume(eng, R, msgs, B, X.G.load(out(f"{sm}routes")).values()), f"{sm}routes", max_batch)
    eps, reps, _ = routes(eng, R, what, msgs, B)
    have = X.G.load(out(f"{sm}routes"))
    replies(R, eng, [r for r in reps if r[2] not in have], out(f"{sm}routes"), max_batch)
    drive(R, eng, eps, f"{sm}routes", max_batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["judge", "base", "stop", "go", "wait", "resume", "full"])
    ap.add_argument("--split", choices=["dev", "test", "e2e"], default="dev")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-batch", type=int, default=24)
    a = ap.parse_args()
    import qwen_grid as R
    from engine import Engine
    tau = None
    if a.what == "full":
        tau = json.load(open(f"{EXP}/thresholds.json"))
        tau = (tau["t_run"], tau["t_new"])
    go(Engine(pad_ok=True), R, a.what, a.split, a.limit, a.max_batch, tau)
    print(f"RUN8_{a.what.upper()}_{a.split if a.what == 'judge' else ''}_DONE", flush=True)


if __name__ == "__main__":
    main()
