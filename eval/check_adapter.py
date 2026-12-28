"""Tokenizer-only check of an adapter: markers, render, split on a hand-made round, cuts. No model."""
import sys, os, json
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import tasks as T
from adapters import XEngine
SAMPLES = {
 "granite": "Step one is listing.\n</think>\nListing now.\n<tool_call>\n<function=list_dir>\n<parameter=path>\n/workspace\n</parameter>\n</function>\n</tool_call>\n<|im_end|>",
 "gemma": "<|channel>thought\nStep one is listing.<channel|>Listing now.<|tool_call>call:list_dir{path:<|\"|>/workspace<|\"|>}<tool_call|><|tool_response>",
 "ministral": "[THINK]Step one is listing.[/THINK]Listing now.[TOOL_CALLS]list_dir[ARGS]{\"path\": \"/workspace\"}</s>",
 "oss20": "<|channel|>analysis<|message|>Step one is listing.<|end|><|start|>assistant<|channel|>commentary to=functions.list_dir <|constrain|>json<|message|>{\"path\":\"/workspace\"}<|call|>",
}
SAMPLES["oss120"] = SAMPLES["oss20"]
name = sys.argv[1]
eng = XEngine(name, load_model=False)
ad = eng.ad
it = T.load_g_items(1)[0]
for eff in ad.efforts:
    ids = eng.render([{"role": "user", "content": it["prompt"]}], eff, T.TOOLS)
    print(f"[{eff}] prompt {len(ids)} tokens, tail: {eng.decode(ids)[-90:]!r}")
ids = eng.render([{"role": "user", "content": "hi"}], ad.efforts[0], None, think=False)
print("nothink tail:", repr(eng.decode(ids)[-80:]))
if name == "ministral":   # its tokenizer does not turn control strings in plain text into control tokens
    cid = eng.tok.convert_tokens_to_ids
    body = ad.TO + eng.text_ids("Step one is listing.") + ad.TC + eng.text_ids("Listing now.") + ad.CO + eng.text_ids("list_dir") \
        + [cid("[ARGS]")] + eng.text_ids('{"path": "/workspace"}') + [cid("</s>")]
else:
    body = eng.text_ids(SAMPLES[name])
print("body ids", len(body), "last in eos:", body[-1] in ad.eos)
p = ad.split(body)
print("split:", json.dumps(p, ensure_ascii=False))
assert p["tool_calls"] == [{"name": "list_dir", "arguments": {"path": "/workspace"}}], p["tool_calls"]
assert "Step one" in p["reasoning"] and p["ended"]
stripped = [t for t in body if t not in ad.eos]
for o in range(1, len(stripped) + 1):
    pre = ad.safe_cut(stripped, o)
    row = (len(pre), "think" if ad.in_think(pre) else "content", ad.first_call(pre))
    if o == 1 or row != last:
        print(o, *row, repr(eng.decode(pre)[-60:]))
    last = row
msgs = [{"role": "user", "content": it["prompt"]}, ad.asst_msg(p), ad.tool_msg(0, "list_dir", '{"entries": ["a.pdf"]}')]
print("LOOP:", repr(eng.decode(eng.render(msgs, ad.efforts[0], T.TOOLS))[-330:]))
print("TURN:", repr(eng.decode(eng.render(msgs + [{"role": "user", "content": "STOP"}], ad.efforts[0], T.TOOLS))[-330:]))
half = ad.split(ad.safe_cut(stripped, 6))
print("TURN after cut in thinking:", repr(eng.decode(eng.render([msgs[0], ad.asst_msg(half), {"role": "user", "content": "STOP"}], ad.efforts[0], T.TOOLS))[-200:]))
empty = ad.split([])
for keep in (True, False):
    print("EMPTY asst, keep", keep, ":", repr(eng.decode(eng.render([msgs[0], ad.asst_msg(empty, keep), {"role": "user", "content": "STOP"}], ad.efforts[0], T.TOOLS))[-120:]))
print("NO-REASONING turn:", repr(eng.decode(eng.render([msgs[0], ad.asst_msg(half, False), {"role": "user", "content": "STOP"}], ad.efforts[0], T.TOOLS))[-120:]))
if ad.system_after_tool:
    print("SYS:", repr(eng.decode(eng.render(msgs + [{"role": "system", "content": "The user sent: STOP"}], ad.efforts[0], T.TOOLS))[-160:]))
if name.startswith("oss"):
    for v in ('<|channel|>analysis<|message|>a<|end|><|start|>assistant<|channel|>commentary to=functions.make_dir<|channel|>commentary<|constrain|>json<|message|>{"path": "/x"}<|call|>',
              '<|channel|>analysis<|message|>a<|end|><|start|>assistant to=functions.make_dir<|channel|>commentary json<|message|>{"path": "/x"}<|call|>',
              '<|channel|>commentary to=functions.make_dir <|constrain|>json<|message|>{"path": "/x"}<|call|>'):
        q = ad.split(eng.text_ids(v))
        assert q["tool_calls"] == [{"name": "make_dir", "arguments": {"path": "/x"}}] and q["content"] == "", q
    q = ad.split(eng.text_ids("<|channel|>analysis<|message|>a<|end|><|start|>assistant<|channel|>final<|message|>Done.<|return|>"))
    assert q["content"] == "Done." and q["reasoning"] == "a" and not q["tool_calls"], q
if name == "ministral":
    q = ad.split(ad.TO + eng.text_ids("Plan.") + ad.CO + eng.text_ids("list_dir") + [cid("[ARGS]")] + eng.text_ids('{"path": "/x"}') + [cid("</s>")])
    assert q["tool_calls"] == [{"name": "list_dir", "arguments": {"path": "/x"}}] and q["reasoning"] == "Plan." and q["think_len"] == 3, q
    q = ad.split(ad.TC + eng.text_ids("I will stop.") + ad.TC + [cid("</s>")])
    assert q["content"] == "I will stop." and not q["tool_calls"], q
print("XDRY_OK", name)
