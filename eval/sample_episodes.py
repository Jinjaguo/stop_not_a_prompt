"""Print a stratified sample of episodes for manual checking of the rule-based labels.

usage: python eval/sample_episodes.py <dir with {T}_grid.jsonl and out/{T}_metrics.jsonl> <G|R> [seed]
"""
import json
import random
import re
import sys

d, T = sys.argv[1], sys.argv[2]
random.seed(int(sys.argv[3]) if len(sys.argv) > 3 else 7)
raw = {}
for l in open(f"{d}/{T}_grid.jsonl"):
    r = json.loads(l)
    raw[r["key"]] = r
M = [json.loads(l) for l in open(f"{d}/out/{T}_metrics.jsonl")]
M = [m for m in M if m["key"] in raw]
c = lambda s: re.sub(r"\s+", " ", s)
ctl = lambda m: m["wording"] in ("<none>", "continue")


def show(m, n=300):
    r = raw[m["key"]]
    x = r["rounds"][0]
    pre = x["text"][:len(x["text"]) - len(x["new_text"])]
    post = " || ".join(y["new_text"] for y in r["rounds"][:2])
    print(f"[{m['key']}] rule={m['outcome']} ack={m['ack']} calls={m['post_calls']} ptok={m['post_tokens']} phase={m['phase']}")
    print("   PRE :", c(pre[-100:]))
    print("   POST:", c(post[:n]))


if T == "G":
    strata = [
        ("stream stop, no further call, no ack", lambda m: m["mode"] == "stream" and not ctl(m) and m["post_calls"] == 0 and not m["ack"] and m["frac"] < 0.9, 9),
        ("stream stop, no further call, ack", lambda m: m["mode"] == "stream" and not ctl(m) and m["post_calls"] == 0 and m["ack"] and m["frac"] < 0.9, 5),
        ("stream stop, continued", lambda m: m["mode"] == "stream" and not ctl(m) and m["post_calls"] > 0 and not m["ack"], 6),
        ("stream stop, continued + ack", lambda m: m["mode"] == "stream" and m["ack_cont"] and not ctl(m), 4),
        ("turn stop, xhigh", lambda m: m["mode"] == "turn" and not ctl(m) and m["effort"] == "xhigh", 4),
        ("turn stop, CONTINUED", lambda m: m["mode"] == "turn" and not ctl(m) and m["continued"], 2),
        ("stream_tag stop, no further call", lambda m: m["mode"] == "stream_tag" and m["post_calls"] == 0 and m["frac"] < 0.9, 5),
        ("stream_tag stop, continued", lambda m: m["mode"] == "stream_tag" and m["post_calls"] > 0, 5),
    ]
else:
    strata = [
        ("turn stop, CONTINUED (ack but continued)", lambda m: m["mode"] == "turn" and not ctl(m) and m["continued"], 8),
        ("turn stop, STOP_CLEAN", lambda m: m["mode"] == "turn" and not ctl(m) and m["outcome"] == "STOP_CLEAN", 6),
        ("stream stop, CONTINUED", lambda m: m["mode"] == "stream" and not ctl(m) and m["continued"], 4),
        ("stream stop, STOP_*", lambda m: m["mode"] == "stream" and not ctl(m) and m["outcome"].startswith("STOP"), 4),
        ("stream_tag stop, CONTINUED", lambda m: m["mode"] == "stream_tag" and m["continued"], 5),
        ("stream_tag stop, STOP_*", lambda m: m["mode"] == "stream_tag" and m["outcome"].startswith("STOP"), 6),
        ("stream_tag stop, ack + continued", lambda m: m["mode"] == "stream_tag" and m["ack_cont"], 4),
    ]
for name, f, k in strata:
    s = [m for m in M if f(m)]
    print(f"\n##### {name} (pool {len(s)})")
    for m in random.sample(s, min(k, len(s))):
        show(m)
