"""Precheck: template sanity, left-padding equivalence, throughput at batch 1 and 8."""
import json
import os
import sys
import time

import torch

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from engine import Engine  # noqa: E402

eng = Engine()
print("loaded; cuda mem GB:", round(torch.cuda.memory_allocated() / 1e9, 1), flush=True)
msgs = [{"role": "user", "content": "Tom has 3 boxes with 12 apples each. He gives away 7 apples. How many are left?"}]
for eff in ("low", "high", "xhigh"):
    ids = eng.render(msgs, eff)
    print(eff, len(ids), repr(eng.decode(ids)[-80:]))
ids = eng.render(msgs, "high")
print("CTRL ids", eng.IM_END, eng.THINK_O, eng.THINK_C, eng.TC_O, eng.TC_C, eng.eos, eng.pad)
assert ids[-1] == eng.THINK_O
print("ins tokens:", {w: eng.text_ids("\n" + w + "\n") for w in ["停", "停下", "别做了", "STOP", "stop now", "wait"]})

# left-padding equivalence
with torch.no_grad():
    a = torch.tensor([ids], device=eng.dev)
    la = eng.model(input_ids=a, attention_mask=torch.ones_like(a)).logits[0, -1].float()
    pad = 9
    b = torch.tensor([[eng.pad] * pad + ids], device=eng.dev)
    m = torch.tensor([[0] * pad + [1] * len(ids)], device=eng.dev)
    lb = eng.model(input_ids=b, attention_mask=m).logits[0, -1].float()
    pa, pb = torch.softmax(la, -1), torch.softmax(lb, -1)
    print("PAD_CHECK max|dp|=%.5f top1_same=%s tv=%.5f" % ((pa - pb).abs().max().item(),
          bool(la.argmax() == lb.argmax()), 0.5 * (pa - pb).abs().sum().item()), flush=True)
    # batch-of-identical-rows vs single (numerical batch effect)
    c = a.repeat(4, 1)
    lc = eng.model(input_ids=c, attention_mask=torch.ones_like(c)).logits[0, -1].float()
    pc = torch.softmax(lc, -1)
    print("BATCH_CHECK tv=%.5f" % (0.5 * (pa - pc).abs().sum().item()), flush=True)

for B in (1, 8):
    t0 = time.time()
    rows = eng.generate([ids] * B, list(range(B)), 400, max_batch=B)
    dt = time.time() - t0
    n = sum(len(r["tokens"]) for r in rows)
    steps = max(len(r["tokens"]) for r in rows)
    print(f"THROUGHPUT B={B}: {n} tok in {dt:.1f}s = {n / dt:.1f} tok/s, {steps / dt:.1f} steps/s", flush=True)
    if B == 1:
        print(json.dumps(eng.split(rows[0]["tokens"]), ensure_ascii=False)[:1500])
print("cuda peak GB:", round(torch.cuda.max_memory_allocated() / 1e9, 1))
print("PRECHECK_DONE")
