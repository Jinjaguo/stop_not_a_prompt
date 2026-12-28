"""Shrunken random-weight copies of the five architectures on the CPU: the judge's batched, left-padded forward pass and one
greedy step of the sampling loop must agree with an unpadded pass.   HF_HOME=tmp/hf_tok .venv/bin/python tests/test_padded_forward.py <model>"""
import json
import os
import sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers.utils import cached_file  # noqa: E402
from stopgate import judge as J  # noqa: E402
import hold_judge_models as X8  # noqa: E402

name = sys.argv[1]
torch.manual_seed(0)
eng = X8.engine_class()(name, load_model=False)
X8.bind(name, eng.ad)
small = dict(num_hidden_layers=2, hidden_size=64, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=2,
             head_dim=16, global_head_dim=32, num_local_experts=4)
raw = json.load(open(cached_file(eng.ad.model_id, "config.json")))      # shrunk as a dict: Gemma's config refuses changes to per-layer values
for k in ("quantization_config", "audio_config"):
    raw.pop(k, None)
for part, sizes in ((raw.get("text_config", raw), small), (raw.get("vision_config") or {}, dict(small, num_hidden_layers=1, num_key_value_heads=4))):
    part.update({k: v for k, v in sizes.items() if part.get(k) is not None})
    if part.get("layer_types"):
        part["layer_types"] = ["sliding_attention", "full_attention"]
raw.get("text_config", raw)["dtype"] = "float32"
cfg = transformers.AutoConfig.for_model(**raw)
try:
    eng.model = transformers.AutoModelForCausalLM.from_config(cfg)
except ValueError:
    eng.model = transformers.AutoModelForImageTextToText.from_config(cfg)
eng.model = eng.model.float().eval()
eng.dev, eng.pad = torch.device("cpu"), eng.tok.pad_token_id if eng.tok.pad_token_id is not None else min(eng.eos)
eng.temp, eng.top_p, eng.top_k = 1.0, 1.0, 1
print(name, type(eng.model).__name__, "pad", eng.pad)
pf = [eng.render(J.prompt("T" * n, ["m " * n], J.ORDERS[0]), "off") + eng.text_ids(J.PREFILL) for n in (3, 40, 90)]
a, b = J.next_logprobs(eng, pf), [J.next_logprobs(eng, [p])[0] for p in pf]
d = max(float(np.abs(x - y).max()) for x, y in zip(a, b))
print("largest difference, padded batch against single:", d)
assert d < 1e-3
g = eng.generate(pf, [1, 2, 3], 4, max_batch=3)
for p, r, x in zip(pf, g, b):
    with torch.no_grad():
        full = eng.model(input_ids=torch.tensor([p + r["tokens"]])).logits[0].float()
    want = full[len(p) - 1:-1].argmax(-1).tolist()
    assert r["tokens"] == want, (r["tokens"], want)
out = J.judge(eng, [{"task": "x", "messages": ["STOP"]}])
assert abs(sum(out[0]["p"].values()) - 1) < 1e-6
print("XM_FORWARD_OK", name)
