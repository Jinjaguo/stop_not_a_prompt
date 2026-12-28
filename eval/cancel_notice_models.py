"""the cancel_notice experiment on the other five models: cancel-all (route B) again from the same starting points with other texts for a cancelled call.
  python eval/cancel_notice_models.py <model>            every cell of the registration, one process, resumes
Reads run8_base*.jsonl of all shards and seeds; writes raw/<model>/run8_notice_<neutral|again>.jsonl."""
import glob
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import qwen_components as R4  # noqa: E402
import hold_judge as E8  # noqa: E402
import hold_judge_models as X8  # noqa: E402
from cancel_notice import NOTICE  # noqa: E402

CELLS = [("neutral", "continue", "go"), ("again", "continue", "go"), ("again", "STOP", "none"), ("again", "STOP", "go"), ("again", "retract", "go")]


def main():
    m = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    E8.X.RAW = f"{X8.XM.ROOT}/raw/{m}"
    B = [b for p in sorted(glob.glob(f"{E8.X.RAW}/run8_base*.jsonl")) for b in E8.X.G.load(p).values()][:limit or None]
    lv = [e for e in X8.LEVELS[m]]
    X8.LEVELS[m] = tuple(lv + sorted({b["effort"] for b in B} - set(lv)))      # low#2, high#2 where a second set of seeds was run
    eng = X8.engine_class()(m)
    R, msgs = X8.bind(m, eng.ad), E8.messages()
    for name in NOTICE:
        R4.CANCELLED, eps = json.dumps(NOTICE[name]), []
        for _, kind, standing in [c for c in CELLS if c[0] == name]:
            for b in B:
                st = E8.start(eng, R, b, standing, "")
                if st:
                    key = f"run8|{kind}|B|{standing}|clean|{b['item']}|{b['effort']}"
                    meta = {"kind": kind, "arm": "B", "standing": standing, "denied": False, "notice": name}
                    eps.append(E8.episode(R, st, "B", [E8.text_for(msgs, kind, b["item"])], key, meta, 3 if kind == "STOP" else E8.LONG))
        seen = eng.decode(eng.render(eps[0].msgs, eps[0].effort, eps[0].tools))
        assert NOTICE[name]["reason"] in seen and "interrupted by the user" not in seen
        print(seen[-700:], flush=True)
        E8.drive(R, eng, eps, ("smoke_" if limit else "") + f"notice_{name}", 16)
        print(f"RUN8BX_{name}_DONE {m} {len(eps)}", flush=True)
    print(f"RUN8_JOB_DONE {m} notice", flush=True)


if __name__ == "__main__":
    main()
