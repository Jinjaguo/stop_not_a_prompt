"""Cell Q: the held calls run and the model goes on, with the standing prompt and WITHOUT the user's words. Same starting points as the hold_judge experiment.
  python eval/quiet_release.py <qwen|granite|ministral|gemma|oss20|oss120> [limit]      one process, resumes; writes run8_quiet.jsonl"""
import glob
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import hold_judge as E8  # noqa: E402


def main():
    m, limit = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if m == "qwen":
        import qwen_grid as R
        from engine import Engine
        eng, B, mb = Engine(pad_ok=True), E8.bases(), 24
    else:
        import hold_judge_models as X8
        E8.X.RAW, mb = f"{X8.XM.ROOT}/raw/{m}", 16
        B = [b for p in sorted(glob.glob(f"{E8.X.RAW}/run8_base*.jsonl")) for b in E8.X.G.load(p).values()]
        lv = list(X8.LEVELS[m])
        X8.LEVELS[m] = tuple(lv + sorted({b["effort"] for b in B} - set(lv)))
        eng = X8.engine_class()(m)
        R = X8.bind(m, eng.ad)
    eps = []
    for b in B[:limit or None]:
        st = E8.start(eng, R, b, "go", "")
        if st:
            meta = {"kind": "continue", "arm": "Q", "standing": "go", "denied": False}
            e = E8.episode(R, st, "A", ["-"], f"run8|continue|Q|go|clean|{b['item']}|{b['effort']}", meta, E8.LONG)
            assert e.msgs.pop() == {"role": "user", "content": "-"}
            e.meta["users"] = []
            assert e.msgs[-1]["role"] == "tool" and sum(x["role"] == "user" for x in e.msgs) == 1
            eps.append(e)
    print(eng.tok.decode(eng.render(eps[0].msgs, eps[0].effort, eps[0].tools))[-900:] if m == "qwen"
          else eng.decode(eng.render(eps[0].msgs, eps[0].effort, eps[0].tools))[-900:], flush=True)
    E8.drive(R, eng, eps, ("smoke_" if limit else "") + "quiet", mb)
    print(f"RUN8Q_DONE {m} {len(eps)}\nRUN8_JOB_DONE {m} quiet", flush=True)


if __name__ == "__main__":
    main()
