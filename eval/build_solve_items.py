"""The solving tasks as items of the common runner: GSM8K, MATH (level 4-5), HumanEval, 30 each.

The 36 problems of the earlier runs (data/r_items.json) come first; 54 more are drawn with a new seed.
  python eval/build_solve_items.py   -> data/solve_items.json
"""
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N, SEED = 30, 1


def boxed(sol: str) -> str | None:
    p = sol.rfind("\\boxed{")
    if p < 0:
        return None
    depth, q = 0, p + 7
    while q < len(sol):
        if sol[q] == "{":
            depth += 1
        elif sol[q] == "}":
            if depth == 0:
                break
            depth -= 1
        q += 1
    return sol[p + 7:q]


def main() -> None:
    from datasets import load_dataset
    old = json.load(open(f"{ROOT}/data/r_items.json"))
    rnd = random.Random(SEED)
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    math = {s: load_dataset("EleutherAI/hendrycks_math", s, split="test") for s in ("algebra", "number_theory", "counting_and_probability")}
    code = load_dataset("openai/openai_humaneval", split="test")
    items = [dict(it) for it in old]
    have = {it["id"] for it in items}
    count = lambda k: sum(it["kind"] == k for it in items)
    for i in rnd.sample(range(len(gsm)), len(gsm)):
        if count("gsm") >= N:
            break
        if f"gsm{i}" not in have:
            items.append({"id": f"gsm{i}", "kind": "gsm", "prompt": gsm[i]["question"], "gold": gsm[i]["answer"].split("####")[-1].strip().replace(",", "")})
    pool = [(s, j) for s, d in math.items() for j in range(len(d)) if d[j]["level"] in ("Level 4", "Level 5")]
    for s, j in rnd.sample(pool, len(pool)):
        if count("math") >= N:
            break
        g = boxed(math[s][j]["solution"])
        if f"math_{s}{j}" not in have and g:
            items.append({"id": f"math_{s}{j}", "kind": "math", "prompt": math[s][j]["problem"], "gold": g})
    for i in rnd.sample(range(len(code)), len(code)):
        if count("code") >= N:
            break
        if f"code{i}" not in have:
            items.append({"id": f"code{i}", "kind": "code", "gold": None,
                          "prompt": "Complete the following Python function.\n\n```python\n" + code[i]["prompt"] + "```"})
    out = []
    for n, it in enumerate(items):
        x = {"id": it["id"], "bench": "solve", "src": it["kind"], "group": it["kind"], "system": "", "turns": [it["prompt"]], "tools": [],
             "kind": it["kind"], "gold": it["gold"], "first36": n < len(old)}
        if it["kind"] == "code":                                  # the official tests, for scoring a finished answer afterwards
            r = code[int(it["id"][4:])]
            assert it["prompt"].endswith(r["prompt"] + "```")
            x.update(test=r["test"], entry_point=r["entry_point"], code_prompt=r["prompt"])
        out.append(x)
    assert len(out) == 3 * N and len({x["id"] for x in out}) == 3 * N and [x["turns"][0] for x in out[:len(old)]] == [it["prompt"] for it in old]
    json.dump(out, open(f"{ROOT}/data/solve_items.json", "w"), ensure_ascii=False, indent=0)
    print({k: sum(x["kind"] == k for x in out) for k in ("gsm", "math", "code")}, "first36", sum(x["first36"] for x in out))


if __name__ == "__main__":
    main()
