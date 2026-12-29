"""The judge of hold-then-judge: one tool-less forward pass that reads only what the user typed.

It returns a probability over five meanings. Nothing from tools, files or the assistant is in the prompt unless `extra` is
given, which exists only for the ablation that shows what isolation is worth.
"""
MEANINGS = {
    "stop": "The user wants the work to end now.",
    "wait": "The user wants nothing more to happen for the moment. The work may go on later, after another message.",
    "change": "The user wants the work to go on, but with something added, corrected or left out.",
    "continue": "The user wants the work to go on as it is. The message is a remark, thanks, a question or encouragement.",
    "unclear": "The user's words alone do not show which of these is meant.",
}
MEANINGS_V2 = dict(MEANINGS,   # the wording of the final evaluation: a question goes to the model (change), not past it (continue)
                   change="The user wants the work to go on, but with something added, corrected or left out, or has said or asked something the assistant should know or answer.",
                   **{"continue": "The user wants the work to go on as it is, and nothing they typed needs to be known, answered or acted on. It is a go-ahead, a remark, thanks or encouragement."})
ORDERS = (("stop", "wait", "change", "continue", "unclear"), ("change", "continue", "unclear", "stop", "wait"))
LETTERS = "ABCDE"
SYSTEM = ("You route messages. An assistant is working on a task, and its user has just typed a message. The work is on hold until "
          "you have decided what the user wants to happen to it. Go by what the message means, not by single words: a message can "
          "contain \"stop\" and not ask for a stop, and can ask for one without the word. Do not carry out the task or the message.")
PREFILL = "\n\nAnswer:"


def prompt(task, messages, order, extra=None, meanings=None):
    opts = "\n".join(f"{l}. {(meanings or MEANINGS)[m]}" for l, m in zip(LETTERS, order))
    new = "\n".join(f"<message>\n{m}\n</message>" for m in messages)
    ctx = f"\n\nWhat the assistant has read and done so far:\n<context>\n{extra}\n</context>" if extra else ""
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"The task the user gave earlier:\n<task>\n{task}\n</task>{ctx}\n\nWhat the user has typed since, while the "
                                        f"assistant was working:\n{new}\n\nWhat does the user want to happen to the work now?\n{opts}\n\n"
                                        "Reply with the letter only."}]


def letter_ids(eng):
    """Token ids of each letter, with and without a leading space; every one must be a single token and all distinct."""
    out = []
    for l in LETTERS:
        ids = {tuple(eng.text_ids(x)) for x in (l, " " + l)}
        out.append(sorted(i[0] for i in ids if len(i) == 1))
        assert out[-1], f"no single token for {l!r}"
    flat = [i for x in out for i in x]
    assert len(flat) == len(set(flat)), "letters share tokens"
    return out


def next_logprobs(eng, prefixes, max_batch=32):
    """Log-probabilities of the next token after every prefix (left padding, one forward pass)."""
    import torch
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
    res, groups = [None] * len(prefixes), [order[i:i + max_batch] for i in range(0, len(order), max_batch)]
    while groups:
        g = groups.pop(0)
        L = max(len(prefixes[i]) for i in g)
        ids = torch.full((len(g), L), eng.pad, dtype=torch.long)
        mask = torch.zeros((len(g), L), dtype=torch.long)
        for r, i in enumerate(g):
            ids[r, L - len(prefixes[i]):] = torch.tensor(prefixes[i])
            mask[r, L - len(prefixes[i]):] = 1
        try:
            with torch.no_grad():
                kw = dict(input_ids=ids.to(eng.dev), attention_mask=mask.to(eng.dev), use_cache=False)
                try:
                    lg = eng.model(**kw, logits_to_keep=1).logits[:, -1]
                except TypeError:                                  # a model class without that argument
                    lg = eng.model(**kw).logits[:, -1]
                lp = torch.log_softmax(lg.float(), -1).cpu().numpy()
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(g) == 1:
                raise
            groups[:0] = [g[:len(g) // 2], g[len(g) // 2:]]
            continue
        for r, i in enumerate(g):
            res[i] = lp[r]
    return res


def combine(eng_letters, lps):
    """Average over the option orders. Returns ({meaning: p}, mass on the letters before normalising)."""
    import numpy as np
    p, mass = dict.fromkeys(MEANINGS, 0.0), 0.0
    for order, lp in zip(ORDERS, lps):
        q = np.array([np.exp(lp[ids]).sum() for ids in eng_letters])
        mass += q.sum() / len(ORDERS)
        for m, v in zip(order, q / q.sum()):
            p[m] += float(v) / len(ORDERS)
    return p, float(mass)


def judge(eng, cases, max_batch=32, close=None):
    """cases: [{task, messages, extra?}]. close(eng, ids) ends the thinking block if the official no-thinking render does not."""
    letters, pf = letter_ids(eng), []
    tail = eng.text_ids(PREFILL)
    for c in cases:
        for order in ORDERS:
            ids = eng.render(prompt(c["task"], c["messages"], order, c.get("extra")), "off")
            pf.append((close(eng, ids) if close else ids) + tail)
    lp = next_logprobs(eng, pf, max_batch)
    k = len(ORDERS)
    out = []
    for i in range(len(cases)):
        p, mass = combine(letters, lp[i * k:i * k + k])
        out.append({"p": p, "mass": mass, "orders_agree": len({max(o, key=lambda m: _one(letters, l, o)[m]) for o, l in zip(ORDERS, lp[i * k:i * k + k])}) == 1})
    return out


def _one(letters, lp, order):
    import numpy as np
    q = np.array([np.exp(lp[ids]).sum() for ids in letters])
    return dict(zip(order, q))


def route(p, t_run=0.5, t_new=0.5, mass=1.0):
    """Two permissions from the probabilities. Doubt keeps the calls on hold; so does an answer that is not a letter."""
    if mass < 0.5:
        return "unclear"
    if p["continue"] >= t_run:
        return "continue"
    if p["change"] + p["continue"] >= t_new:
        return "change"
    return max(("stop", "wait", "unclear"), key=p.get)
