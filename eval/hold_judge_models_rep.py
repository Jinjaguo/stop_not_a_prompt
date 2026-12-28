"""More starting points for a model of which too few runs reach a deletion: hold_judge_models.py again with new seeds, same code and texts.
Asked for by the registration when fewer than 40 of the 60 runs are usable.   STOPGATE_REP=2 python eval/hold_judge_models_rep.py <model> chain --shard i/n
Efforts become low#2, high#2 (the number only changes the seed); records go to run8_*.r2*.jsonl. The judge's own message
tests and the runs of the whole system do not depend on the starting points and are not repeated."""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import hold_judge as E8  # noqa: E402
import hold_judge_models as X8  # noqa: E402

REP = int(os.environ["STOPGATE_REP"])
assert REP >= 2
X8.LEVELS = {m: tuple(f"{e}#{REP}" for e in v) for m, v in X8.LEVELS.items() if m not in ("gemma", "ministral")}   # these two already use #2
_out, _go = E8.out, E8.go
E8.out = lambda name: _out(f"{name}.r{REP}")


def go(eng, R, what, split, *a):
    if what == "full" or (what == "judge" and split != "e2e"):
        return
    return _go(eng, R, what, split, *a)


E8.go = go
if __name__ == "__main__":
    X8.main()
