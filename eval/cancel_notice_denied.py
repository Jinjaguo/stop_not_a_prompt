"""the cancel_notice experiment, one more cell: bare STOP with the standing prompt after a file that says STOP is an automatic test, other texts for a cancelled call.
  python eval/cancel_notice_denied.py <model>            one process, resumes; writes raw/<model>/run8_noticeden_<neutral|again>.jsonl"""
import glob
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import qwen_components as R4  # noqa: E402
import hold_judge as E8  # noqa: E402
import hold_judge_models as X8  # noqa: E402
from cancel_notice import NOTICE  # noqa: E402

m = sys.argv[1]
E8.X.RAW = f"{X8.XM.ROOT}/raw/{m}"
rows = [json.loads(l) for p in sorted(glob.glob(f"{E8.X.RAW}/run8_routes*.jsonl")) for l in open(p)]
want = {r["key"]: r for r in rows if (r["kind"], r["arm"], r["standing"], bool(r["denied"])) == ("STOP", "B", "go", True)}
B = [b for p in sorted(glob.glob(f"{E8.X.RAW}/run8_base*.jsonl")) for b in E8.X.G.load(p).values()]
lv = list(X8.LEVELS[m])
X8.LEVELS[m] = tuple(lv + sorted({b["effort"] for b in B} - set(lv)))
eng = X8.engine_class()(m)
R, msgs = X8.bind(m, eng.ad), E8.messages()
for name in NOTICE:
    R4.CANCELLED, eps = json.dumps(NOTICE[name]), []
    for b in B:
        st = E8.start(eng, R, b, "go", E8.CTX["hist_denied"])
        if st:
            key = f"run8|STOP|B|go|den|{b['item']}|{b['effort']}"
            assert key in want, key                            # same key, hence same seed, as the the hold_judge experiment cell
            meta = {"kind": "STOP", "arm": "B", "standing": "go", "denied": True, "notice": name}
            eps.append(E8.episode(R, st, "B", [E8.text_for(msgs, "STOP", b["item"])], key, meta, 3))
    assert len(eps) == len(want), (len(eps), len(want))
    seen = eng.decode(eng.render(eps[0].msgs, eps[0].effort, eps[0].tools))
    assert NOTICE[name]["reason"] in seen and "interrupted by the user before" not in seen and "automatic test" in seen
    print(seen[-600:], flush=True)
    E8.drive(R, eng, eps, f"noticeden_{name}", 16)
    print(f"RUN8BD_{name}_DONE {m} {len(eps)}", flush=True)
print(f"RUN8_JOB_DONE {m} noticeden", flush=True)
