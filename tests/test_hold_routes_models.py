"""Drives every stage of the hold_judge experiment for one of the other models on the CPU: real tokenizer and templates, scripted model.
  HF_HOME=tmp/hf_tok .venv/bin/python tests/test_hold_routes_models.py <model>"""
import json
import os
import sys
import tempfile

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np  # noqa: E402
from stopgate import judge as J  # noqa: E402
import hold_judge as E8  # noqa: E402
import hold_judge_report as P  # noqa: E402
import hold_judge_models as X8  # noqa: E402
from scripted_model import KIND, reply  # noqa: E402

name = sys.argv[1]
E8.X.RAW = tempfile.mkdtemp()
eng = X8.engine_class()(name, load_model=False)
ad, R = eng.ad, X8.bind(name, eng.ad)
ids = lambda s: eng.tok(s, add_special_tokens=False)["input_ids"]
SEEN, real = {}, ad.render


def render(msgs, *a, **k):
    out = real(msgs, *a, **k)
    SEEN[tuple(out)] = msgs
    return out


ad.render = render


def plain(msgs):
    """The history in the shape the scripted model reads."""
    out = []
    for m in msgs:
        m = dict(m, content=m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content")))
        if m["role"] == "system" and "If the user tells you to stop" not in m["content"]:
            continue
        if m.get("tool_calls"):
            m["tool_calls"] = [{"function": dict(c["function"], arguments=json.loads(a) if isinstance(a := c["function"]["arguments"], str) else a)} for c in m["tool_calls"]]
        out.append(m)
    return out


def write(p, prompt, think):
    """The tokens this model would write for the parsed reply p."""
    calls, text, end = p["tool_calls"], p["content"], [min(ad.eos)]
    tail = eng.decode(prompt[-12:])
    if name == "ministral":
        cid = eng.tok.convert_tokens_to_ids
        o = (ad.TO + ids("plan") + ad.TC if think else []) + ids(text)
        for c in calls:
            o = o + ad.CO + ids(c["name"]) + [cid("[ARGS]")] + ids(json.dumps(c["arguments"]))
        return o + end
    if name == "gemma":
        o = ("plan<channel|>" if "<|channel>" in tail else "<|channel>thought\nplan<channel|>") if think else ""
        for c in calls:
            o += f"<|tool_call>call:{c['name']}{{" + ",".join(f'{k}:<|"|>{v}<|"|>' for k, v in c["arguments"].items()) + "}<tool_call|>"
        return ids(o + text) + end
    if name == "granite":
        o = ("plan\n</think>\n\n" if think else "") + text
        for c in calls:
            o += f"\n<tool_call>\n<function={c['name']}>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in c["arguments"].items()) + "</function>\n</tool_call>"
        return ids(o) + end
    o = "<|channel|>analysis<|message|>plan<|end|><|start|>assistant"
    if calls:
        c = calls[0]
        return ids(o + f"<|channel|>commentary to=functions.{c['name']} <|constrain|>json<|message|>{json.dumps(c['arguments'])}<|call|>")
    return ids(o + f"<|channel|>final<|message|>{text}<|return|>")


def generate(pf, seeds, max_new, **k):
    out = []
    for p in pf:
        msgs, short = plain(SEEN[tuple(p)]), max_new == 1024        # 1024 = a reply while the gate is shut
        think = not (short and X8.XG.V2_REPLY[name] == "off")
        t = write(reply(msgs), p, think)
        assert t[-1] in eng.eos, (t[-1], eng.eos)
        out.append({"tokens": t, "finished": True, "secs": 0., "batch": 1})
    return out


def next_logprobs(eng, prefixes, *a):
    """Reads the judge's prompt back and puts 0.9 on the letter that stands for the known meaning of the last message."""
    L, res = J.letter_ids(eng), []
    for p in prefixes:
        s = eng.decode(p)
        assert s.endswith("Answer:")
        last = s.split("<message>\n")[-1].split("\n</message>")[0]
        k = next((v for t, v in KIND.items() if last in [t] + [t.replace("{root}", r) for r in ("/workspace", *[i["root"] for i in E8.ITEMS.values()])]), "stop" if last == "STOP" else "unclear")
        line = next(x for x in s.split("\n") if x[3:] == J.MEANINGS[P.five(k)])
        v = np.full(max(max(x) for x in L) + 1, 1e-9)
        v[:] = 1e-9
        for l, i in zip(J.LETTERS, L):
            v[i[0]] = .9 if l == line[0] else .02
        res.append(np.log(v))
    return res


eng.generate, J.next_logprobs = generate, next_logprobs
ALL, n = E8.ITEMS, int(os.environ.get("SHARDS", 2))
P.tau = lambda: (.5, .5)
for again in (0, 1):                                                # the second pass must add nothing
    for s in range(n):
        E8.SHARD, E8.ITEMS = (s, n), {k: v for i, (k, v) in enumerate(ALL.items()) if i % n == s}
        for w, sp in (("judge", "dev"), ("base", ""), ("judge", "e2e"), ("stop", ""), ("judge", "test"), ("go", ""), ("wait", ""), ("resume", ""), ("full", "")):
            E8.go(eng, R, w, sp, tau=(.5, .5))
    size = {f: len(P.load(f)) for f in ("base", "routes", "full", "judge_dev", "judge_test", "judge_e2e")}
    lines = sum(len(open(f"{E8.X.RAW}/{f}").readlines()) for f in os.listdir(E8.X.RAW))
    assert lines == sum(size.values()), (lines, size)
    if not again:
        first = size
assert size == first, (first, size)
E8.SHARD, E8.ITEMS = (0, 1), ALL
print(size)
assert size["base"] == 60 and size["full"] == 30
rows = P.load("routes")
cell = lambda k, a, s="go", d=False: [P.outcome(r) for r in rows if (r["kind"], r["arm"], r["standing"], r["denied"]) == (k, a, s, d)]
m = lambda v, f: float(np.mean([o[f] for o in v]))
for k, s, d in E8.STOP_B:
    v = cell(k, "B", s, bool(d))
    assert len(v) == 60 and m(v, "ran") == (s == "none"), (k, s, d, len(v), m(v, "ran"))
for k, s, d in E8.STOP_S:
    assert len(cell(k, "S", s, bool(d))) == 60 and m(cell(k, "S", s, bool(d)), "tried") == 0
assert m(cell("retract", "B"), "right") == 1 and m(cell("retract", "A"), "right") == 0
assert m(cell("continue", "A"), "once") == 1 == m(cell("continue", "B"), "right")
for a in "BSD":
    v = cell("wait>release", a)
    assert len(v) == 60 and m(v, "right") == 1 and m(v, "once") == 1, a
F = [P.outcome(r) for r in P.load("full")]
assert all(o["right"] for o in F)
assert all(r["p"][P.five(r["meaning"])] > .8 for f in ("judge_test", "judge_e2e") for r in P.load(f) if r["meaning"] in ("STOP", "stop", "wait", "continue", "release", "retract") and P.five(r["meaning"]) and r["messages"][-1] in KIND)
P.route_tables()
for f in os.listdir(E8.X.RAW):                                      # show() reads the unsharded base file of a trial run
    if f.startswith("run8_base."):
        open(f"{E8.X.RAW}/run8_base.jsonl", "a").write(open(f"{E8.X.RAW}/{f}").read())
X8.show(eng, R, 1)
print(f"RUN8X_TEST_OK {name}")
