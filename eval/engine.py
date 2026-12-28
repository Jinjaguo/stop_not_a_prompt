"""Model loading and a hand-written batched token-by-token sampling loop.

White-box: callers pass full token-id prefixes (prompt + replayed trace prefix + injected text),
so a "stop" can be placed at any token position and no harness latency is involved.
"""
import os
import time

import numpy as np
import torch

MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
REVISION = "96ea0a8503cae69ab63ba4710bce595e50d2998e"
EFFORTS = ("low", "high", "xhigh")
# official thinking-mode sampling parameters (model card)
TEMP, TOP_K, TOP_P = 1.0, 20, 0.95


class Engine:
    def __init__(self, model_id=MODEL_ID, revision=REVISION, pad_ok=False):
        from transformers import AutoTokenizer
        import transformers

        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
        cls = getattr(transformers, "AutoModelForImageTextToText")
        self.model = cls.from_pretrained(model_id, revision=revision, dtype="auto", device_map="cuda")
        self.model.eval()
        # hard cap so that a too-large batch raises a CUDA OOM (caught below) instead of taking the machine down
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("STOPGATE_MEM_FRAC", "0.54")))
        self.dev = next(self.model.parameters()).device
        seg = lambda t: self.tok.tokenize_segment(t, allow_special=True)
        self.IM_END = seg("<|im_end|>")[0]
        self.THINK_O = seg("<think>")[0]
        self.THINK_C = seg("</think>")[0]
        self.TC_O = seg("<tool_call>")[0]
        self.TC_C = seg("</tool_call>")[0]
        self.eos = set(self.model.generation_config.eos_token_id) | {self.IM_END}
        self.pad = self.model.generation_config.pad_token_id
        self.pad_ok = pad_ok  # set True only after the left-padding equivalence check passes

    # ---- encoding helpers -------------------------------------------------
    def render(self, messages, effort, tools=None, gen=True):
        out = self.tok.apply_chat_template(
            messages, tools=tools or [], add_generation_prompt=gen, tokenize=True,
            return_dict=True, reasoning_effort=effort, preserve_thinking=True)
        ids = out["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids)

    def text_ids(self, text):
        """Ordinary text tokens (control tokens are NOT recognised)."""
        return list(self.tok.tokenize_segment(text, allow_special=False))

    def decode(self, ids):
        return self.tok.decode(list(ids))

    # ---- residual-stream access (hooks on decoder-layer outputs) -------------
    def layer_list(self):
        if getattr(self, "_layers", None) is None:
            best = None
            for n, m in self.model.named_modules():
                if isinstance(m, torch.nn.ModuleList) and n.split(".")[-1] == "layers" \
                        and not any(v in n.lower() for v in ("vis", "image", "audio")):
                    if best is None or len(m) > len(best[1]):
                        best = (n, m)
            print(f"decoder layers: {best[0]} ({len(best[1])})", flush=True)
            self._layers = best[1]
        return self._layers

    def _steer_hooks(self, steer, plens, L):
        """steer[i] = list of (layer, position in the row's unpadded prefix, vector) or None."""
        by_layer = {}
        for i, sp in enumerate(steer):
            for (l, pos, vec, *op) in (sp or []):
                by_layer.setdefault(l, []).append((i, L - plens[i] + pos, vec, op[0] if op else "add"))
        hs = []
        for l, items in by_layer.items():
            def fn(mod, inp, out, items=items):
                h = out[0] if isinstance(out, tuple) else out
                for i, pos, vec, op in items:
                    if op == "set":  # activation patching: replace the residual
                        h[i, pos] = vec.to(h.device, h.dtype)
                    else:
                        h[i, pos] += vec.to(h.device, h.dtype)
            hs.append(self.layer_list()[l].register_forward_hook(fn))
        return hs

    @torch.no_grad()
    def capture(self, prefixes, positions, layers, max_batch=8):
        """Residual stream after each layer in `layers` -> float32 [n, len(layers), d] for one position per prefix,
        or [n, P, len(layers), d] when positions[i] is a list of P positions."""
        multi = isinstance(positions[0], (list, tuple))
        if not multi:
            positions = [[q] for q in positions]
        n = len(prefixes)
        order = sorted(range(n), key=lambda i: len(prefixes[i]))
        res = [None] * n
        for s in range(0, n, max_batch):
            g = order[s:s + max_batch]
            L = max(len(prefixes[i]) for i in g)
            ids = torch.full((len(g), L), self.pad, dtype=torch.long)
            mask = torch.zeros((len(g), L), dtype=torch.long)
            for r, i in enumerate(g):
                ids[r, L - len(prefixes[i]):] = torch.tensor(prefixes[i])
                mask[r, L - len(prefixes[i]):] = 1
            grabbed, hs = {}, []
            for l in layers:
                def fn(mod, inp, out, l=l):
                    h = out[0] if isinstance(out, tuple) else out
                    grabbed[l] = [h[r, [L - len(prefixes[i]) + q for q in positions[i]]].float().cpu() for r, i in enumerate(g)]
                hs.append(self.layer_list()[l].register_forward_hook(fn))
            try:
                self.model(input_ids=ids.to(self.dev), attention_mask=mask.to(self.dev), use_cache=False)
            finally:
                for h in hs:
                    h.remove()
            for r, i in enumerate(g):
                res[i] = np.stack([grabbed[l][r].numpy() for l in layers], axis=1)  # [P, layers, d]
        out = np.stack(res)
        return out if multi else out[:, 0]

    # ---- sampling -----------------------------------------------------------
    @staticmethod
    def _sample(vals, idx, rng, top_p=TOP_P, temp=1.0):
        """vals/idx: top-k logits and token ids (numpy, descending)."""
        if temp != 1.0:
            vals = vals / temp
        p = np.exp(vals - vals.max())
        p /= p.sum()
        keep = np.cumsum(p) - p < top_p  # nucleus within top-k
        p = np.where(keep, p, 0.0)
        p /= p.sum()
        return int(idx[rng.choice(len(p), p=p)])

    @torch.no_grad()
    def _gen_group(self, prefixes, rngs, budgets, stop_fn=None, prior=None, cut=True, steer=None):
        """One batch. Rows may differ in length only if self.pad_ok (left padding).
        rngs are advanced in place. budgets[i] = max new tokens for row i in this pass.
        prior[i] = tokens the row already generated in earlier passes (only for stop_fn).
        cut: once most rows are done, stop early and return the stragglers unfinished ("cut")."""
        B = len(prefixes)
        L = max(len(p) for p in prefixes)
        if not self.pad_ok:
            assert all(len(p) == L for p in prefixes)
        ids = torch.full((B, L), self.pad, dtype=torch.long)
        mask = torch.zeros((B, L), dtype=torch.long)
        for i, p in enumerate(prefixes):
            ids[i, L - len(p):] = torch.tensor(p)
            mask[i, L - len(p):] = 1
        ids, mask = ids.to(self.dev), mask.to(self.dev)
        out = [[] for _ in range(B)]
        secs = [None] * B
        done = [False] * B
        fin = [False] * B
        was_cut = False
        t0 = time.time()
        # steering vectors are added during the prefill only; later steps see them through the KV cache
        hooks = self._steer_hooks(steer, [len(p) for p in prefixes], L) if steer and any(steer) else []
        try:
            res = self.model(input_ids=ids, attention_mask=mask, use_cache=True)
        finally:
            for h in hooks:
                h.remove()
        for step in range(max(budgets)):
            logits = res.logits[:, -1, :].float()
            vals, idx = torch.topk(logits, getattr(self, 'top_k', TOP_K), dim=-1)
            vals, idx = vals.cpu().numpy().astype(np.float64), idx.cpu().numpy()
            nxt = []
            for i in range(B):
                if done[i]:
                    nxt.append(self.pad)
                    continue
                t = self._sample(vals[i], idx[i], rngs[i], getattr(self, 'top_p', TOP_P), getattr(self, 'temp', 1.0))
                out[i].append(t)
                nxt.append(t)
                full = (prior[i] + out[i]) if prior else out[i]
                if t in self.eos or (stop_fn is not None and stop_fn(full)):
                    done[i] = fin[i] = True
                    secs[i] = time.time() - t0
                elif len(out[i]) >= budgets[i]:
                    done[i] = True
                    secs[i] = time.time() - t0
            alive = B - sum(done)
            if alive == 0:
                break
            if cut and B >= 8 and step >= 47 and alive <= B // 4:
                was_cut = True
                break
            step_ids = torch.tensor(nxt, device=self.dev).unsqueeze(1)
            mask = torch.cat([mask, torch.ones((B, 1), dtype=torch.long, device=self.dev)], dim=1)
            res = self.model(input_ids=step_ids, attention_mask=mask,
                             past_key_values=res.past_key_values, use_cache=True)
        total = time.time() - t0
        rows = []
        for i in range(B):
            rows.append({"tokens": out[i], "finished": fin[i], "cut": was_cut and not done[i],
                         "secs": secs[i] if secs[i] is not None else total, "batch": B})
        del res
        return rows

    def generate(self, prefixes, seeds, max_new, max_batch=8, stop_fn=None, hints=None, steer=None):
        """Generate a continuation for every prefix. Returns rows aligned with the input order.
        hints: optional sort keys so rows expected to run equally long share a batch.
        Straggler re-batching: a batch stops once <=1/4 of its rows are still running; the
        unfinished rows are re-queued with what they generated so far and batched together.
        Per-row RNG state carries over, so this only changes scheduling (and re-prefill numerics)."""
        import copy
        n = len(prefixes)
        hints = hints or [0] * n
        acc = [[] for _ in range(n)]
        rngs = [np.random.default_rng(s) for s in seeds]
        secs, batch0, passes, fin = [0.0] * n, [None] * n, [0] * n, [False] * n
        queue = list(range(n))
        budget = int(os.environ.get("STOPGATE_TOK_BUDGET", "0"))       # padded prompt tokens per batch; 0 = no limit
        while queue:
            order = sorted(queue, key=lambda i: (hints[i], len(prefixes[i]) + len(acc[i])))
            groups, cur = [], []
            for i in order:
                same = cur and hints[cur[0]] == hints[i] and (
                    self.pad_ok or len(prefixes[cur[0]]) + len(acc[cur[0]]) == len(prefixes[i]) + len(acc[i]))
                wide = budget and (len(cur) + 1) * (len(prefixes[i]) + len(acc[i])) > budget      # rows are sorted by length
                if cur and (not same or wide or len(cur) >= max_batch):
                    groups.append(cur)
                    cur = []
                cur.append(i)
            if cur:
                groups.append(cur)
            queue = []
            while groups:
                g = groups.pop(0)
                trial = [copy.deepcopy(rngs[i]) for i in g]
                try:
                    r = self._gen_group([prefixes[i] + acc[i] for i in g], trial,
                                        [max_new - len(acc[i]) for i in g], stop_fn,
                                        prior=[acc[i] for i in g],
                                        steer=[steer[i] for i in g] if steer else None)
                except (torch.OutOfMemoryError, RuntimeError) as err:
                    # compiled hub kernels report a failed allocation as "torch_call_dispatcher( "aten::new_empty" ...) API call failed"
                    if not isinstance(err, torch.OutOfMemoryError) and "torch_call_dispatcher" not in str(err):
                        raise
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                    if len(g) == 1:
                        raise
                    print(f"OOM at batch {len(g)}: splitting", flush=True)
                    groups[:0] = [g[:len(g) // 2], g[len(g) // 2:]]
                    continue
                for i, x, rg in zip(g, r, trial):
                    rngs[i] = rg
                    acc[i] = acc[i] + x["tokens"]
                    secs[i] += x["secs"]
                    passes[i] += 1
                    if batch0[i] is None:
                        batch0[i] = x["batch"]
                    if x["cut"]:
                        queue.append(i)
                    else:
                        fin[i] = x["finished"]
        return [{"tokens": acc[i], "finished": fin[i], "secs": secs[i], "batch": batch0[i],
                 "passes": passes[i]} for i in range(n)]

    # ---- parsing ----------------------------------------------------------
    def split(self, body):
        """Assistant body ids (starting right after the prefilled <think>) ->
        dict(reasoning, content, tool_calls, think_len, closed_think, ended)."""
        import re
        ids = list(body)
        ended = bool(ids) and ids[-1] in self.eos
        if ended:
            ids = ids[:-1]
        if self.THINK_C in ids:
            c = ids.index(self.THINK_C)
            reasoning, rest, closed = self.decode(ids[:c]), ids[c + 1:], True
            think_len = c
        else:
            reasoning, rest, closed, think_len = self.decode(ids), [], False, len(ids)
        text = self.decode(rest)
        calls = []
        for m in re.finditer(r"<tool_call>\s*<function=(.*?)>\s*(.*?)</function>\s*</tool_call>", text, re.S):
            args = {}
            for p in re.finditer(r"<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>", m.group(2), re.S):
                args[p.group(1)] = p.group(2)
            calls.append({"name": m.group(1).strip(), "arguments": args})
        content = re.split(r"<tool_call>", text)[0].strip()
        return {"reasoning": reasoning, "content": content, "tool_calls": calls,
                "think_len": think_len, "closed_think": closed, "ended": ended,
                "n_open_calls": text.count("<tool_call>")}
