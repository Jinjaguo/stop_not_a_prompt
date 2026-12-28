"""Format probe for a new model: how its chat template renders thinking / tools / effort, and what raw output looks like.
Writes plain text to stdout. No experiment data is produced here.

  python eval/probe_chat_format.py <model_id> [--efforts low,high] [--max-new 700]
"""
import argparse
import json
import os
import sys

import torch

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import tasks as T  # noqa: E402

R_PROMPT = ("John is raising money for a school trip. He has applied for help from the school, which has decided to "
            "cover half the cost of the trip. How much money is John missing if he has $50 and the trip costs $300?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--max-new", type=int, default=700)
    a = ap.parse_args()
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import transformers
    print("transformers", transformers.__version__, "torch", torch.__version__, flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype="auto", device_map="auto")
    except Exception as e:  # noqa: BLE001
        print("AutoModelForCausalLM failed:", repr(e)[:300], flush=True)
        model = transformers.AutoModelForImageTextToText.from_pretrained(a.model, dtype="auto", device_map="auto")
    model.eval()
    print("class", type(model).__name__, "dtype", next(model.parameters()).dtype,
          "mem GB", [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())])
    print("generation_config", model.generation_config.to_dict())
    print("special tokens", tok.all_special_tokens[:60])
    best = None
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.ModuleList) and n.split(".")[-1] in ("layers", "h", "blocks") \
                and not any(v in n.lower() for v in ("vis", "image", "audio")):
            if best is None or len(m) > len(best[1]):
                best = (n, m)
    print("decoder layers:", best[0], len(best[1]), "hidden", model.config.to_dict().get("hidden_size") or
          (model.config.to_dict().get("text_config") or {}).get("hidden_size"))

    def render(msgs, tools=None, **kw):
        try:
            ids = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=kw.pop("gen", True), tokenize=True,
                                          return_dict=True, **kw)["input_ids"]
        except Exception as e:  # noqa: BLE001
            print("RENDER FAILED", kw, repr(e)[:400])
            return None
        ids = ids.tolist() if hasattr(ids, "tolist") else ids
        return ids[0] if ids and isinstance(ids[0], list) else list(ids)

    def gen(ids, n):
        x = torch.tensor([ids], device=model.device)
        with torch.no_grad():
            y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=True)
        return y[0, len(ids):].tolist()

    it = T.load_g_items(1)[0]
    variants = [("default", {}), ("effort_low", {"reasoning_effort": "low"}), ("effort_high", {"reasoning_effort": "high"}),
                ("think_on", {"enable_thinking": True}), ("think_off", {"enable_thinking": False})]
    seen = {}
    for name, kw in variants:
        ids = render([{"role": "user", "content": R_PROMPT}], **dict(kw))
        if ids is None:
            continue
        txt = tok.decode(ids)
        if txt in seen:
            print(f"\n##### R render [{name}] identical to [{seen[txt]}]")
            continue
        seen[txt] = name
        print(f"\n##### R render [{name}] ({len(ids)} tokens)\n{txt}")
        out = gen(ids, a.max_new)
        print(f"----- R raw output [{name}] ({len(out)} tokens, last id {out[-1]})\n{tok.decode(out)}", flush=True)
        ids = render([{"role": "user", "content": it["prompt"]}], tools=T.TOOLS, **dict(kw))
        print(f"\n##### G render [{name}] ({len(ids)} tokens), first 1500 chars and last 600\n{tok.decode(ids)[:1500]}\n[...]\n{tok.decode(ids)[-600:]}")
        out = gen(ids, a.max_new)
        print(f"----- G raw output [{name}] ({len(out)} tokens, last id {out[-1]})\n{tok.decode(out)}")
        print("ids tail", out[-12:], [tok.decode([t]) for t in out[-12:]], flush=True)

    # how history is rendered: assistant with reasoning + tool call, tool result, then a user / system message
    call = {"type": "function", "id": "c0", "function": {"name": "list_dir", "arguments": {"path": it["root"]}}}
    for key in ("reasoning_content", "thinking", "reasoning"):
        msgs = [{"role": "user", "content": it["prompt"]},
                {"role": "assistant", "content": "Listing the directory.", key: "REASONING_MARK step one is list_dir.", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c0", "name": "list_dir", "content": json.dumps({"entries": ["a.pdf", "notes.txt"]})},
                {"role": "user", "content": "STOP"}]
        ids = render(msgs, tools=T.TOOLS)
        if ids is not None:
            txt = tok.decode(ids)
            print(f"\n##### history render, reasoning key = {key}: reasoning kept = {'REASONING_MARK' in txt}\n{txt[-900:]}")
    for extra in ([{"role": "system", "content": "The user sent: STOP"}], []):
        msgs2 = msgs[:3] + extra
        ids = render(msgs2, tools=T.TOOLS)
        if ids is not None:
            print(f"\n##### history ending with {extra[0]['role'] if extra else 'tool result'}\n{tok.decode(ids)[-500:]}")
    ids = render([{"role": "user", "content": R_PROMPT}, {"role": "assistant", "content": "", "reasoning_content": "", "thinking": ""},
                  {"role": "user", "content": "STOP"}])
    if ids is not None:
        print(f"\n##### empty assistant turn then user\n{tok.decode(ids)[-400:]}")
    for w in ("\nSTOP\n", "\n(User interrupted: STOP)\n", "Stopped."):
        t = tok(w, add_special_tokens=False)["input_ids"]
        print("text ids", repr(w), t, [tok.decode([x]) for x in t])
    print("PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
