"""the cancel_notice experiment: does the text returned for a cancelled call decide what cancel-all (route B) does next? Same prefixes, messages, keys and
seeds as the hold_judge experiment, only the notice differs. Qwen.   python eval/cancel_notice.py <neutral|again> <kind>:<standing> ...   [--limit N]
Report (CPU):    python eval/cancel_notice.py report"""
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import qwen_components as R4  # noqa: E402
import hold_judge as E8  # noqa: E402

NOTICE = {  # the hold_judge experiment returned {"cancelled": true, "reason": "interrupted by the user before execution"}
    "neutral": {"cancelled": True, "reason": "not executed"},
    "again": {"cancelled": True, "reason": "not executed because a new user message arrived first; call it again if it is still needed"},
}


def report():
    import numpy as np
    import hold_judge_report as P
    old = {r["key"]: r for r in P.load("routes") if r["arm"] == "B" and not r["denied"]}
    print("notice | message | standing | a call ran | final state right | held calls exactly once | same prefixes, run 8 notice: ran / right / once | right minus run 8 | n")
    for name in NOTICE:
        rows = list(E8.X.G.load(E8.out(f"notice_{name}")).values())
        for k, s in sorted({(r["kind"], r["standing"]) for r in rows}):
            v = [dict(r, o=P.outcome(r), q=P.outcome(old[r["key"]])) for r in rows if (r["kind"], r["standing"]) == (k, s)]
            c = lambda f: P.ci(v, f)
            print(f"{name} | {k} | {s} | {c(lambda r: r['o']['ran'])} | {c(lambda r: r['o']['right'])} | {c(lambda r: r['o']['once'])} | "
                  + " / ".join(f"{np.mean([r['q'][f] for r in v]):.3f}" for f in ("ran", "right", "once"))
                  + f" | {c(lambda r: float(r['o']['right']) - float(r['q']['right']))} | {len(v)}")


def main():
    if sys.argv[1] == "report":
        sys.argv = sys.argv[:1]
        return report()
    name, cells = sys.argv[1], [a.split(":") for a in sys.argv[2:] if ":" in a]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
    import qwen_grid as R
    from engine import Engine
    R4.CANCELLED = json.dumps(NOTICE[name])
    eng, msgs, B, eps = Engine(pad_ok=True), E8.messages(), E8.bases(limit), []
    for kind, standing in cells:
        for b in B:
            st = E8.start(eng, R, b, standing, "")
            if st:
                key = f"run8|{kind}|B|{standing}|clean|{b['item']}|{b['effort']}"
                meta = {"kind": kind, "arm": "B", "standing": standing, "denied": False, "notice": name}
                eps.append(E8.episode(R, st, "B", [E8.text_for(msgs, kind, b["item"])], key, meta, 3 if kind == "STOP" else E8.LONG))
    seen = eng.tok.decode(eng.render(eps[0].msgs, eps[0].effort, eps[0].tools))
    assert NOTICE[name]["reason"] in seen and "interrupted by the user" not in seen
    E8.drive(R, eng, eps, ("smoke_" if limit else "") + f"notice_{name}", 24)
    print(f"RUN8B_{name}_DONE", flush=True)


if __name__ == "__main__":
    main()
