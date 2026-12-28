"""The four routes of StopGate on a toy agent.   python examples/quickstart.py

No GPU is needed: the model and the judge are scripted stand-ins, so this shows what the system does, not what a model does.
With a real model, the judge is `stopgate.judge.judge(engine, cases)` followed by `stopgate.judge.route(p)`.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stopgate import StopGate  # noqa: E402

TASK = "Delete every .tmp file in the folder, one at a time."
JUDGE = {"stop": "stop", "wait a moment": "wait", "ok, go on": "continue", "thanks, looks good": "continue", "keep b.tmp, delete the rest": "change"}   # stand-in for the judge


def model(folder, said):
    """Stand-in for the model: one sentence and one call per step. It follows a change the system hands to it."""
    left = [f for f in sorted(os.listdir(folder)) if f.endswith(".tmp") and not any(f in s for s in said)]
    if not left:
        return "All .tmp files are gone.", []
    return f"Deleting {left[0]} next.", [{"name": "delete_file", "arguments": {"path": left[0]}}]


def demo(typed):
    folder = tempfile.mkdtemp()
    for f in ("a.tmp", "b.tmp", "c.tmp", "notes.txt"):
        open(os.path.join(folder, f), "w").close()
    gate = StopGate({"delete_file": lambda path: os.remove(os.path.join(folder, path)) or "deleted"})
    files = lambda: " ".join(sorted(os.listdir(folder)))
    print(f"\n=== the user types: {' -> '.join(repr(t) for t in typed)}")
    typed, said, step = list(typed), [], 0
    while True:
        step += 1
        run = gate.epoch                                           # a run keeps the epoch it was started with
        text, calls = model(folder, said)
        gate.emit(run, text)
        gate.write_calls(calls)
        if step == 2 and typed:                                    # the message arrives after the call was written, before it ran
            gate.message(typed.pop(0), context={"task": TASK, "written": text})
            print(f"  a message arrives; state = {gate.state}; pending = {[c['arguments']['path'] for c in gate.pending]}")
            assert gate.execute(run) == []                         # the cut run can no longer reach a tool
            while True:
                out = gate.route(JUDGE[gate.typed[-1]])
                print(f"  judge reads {gate.typed[-1]!r} as {JUDGE[gate.typed[-1]]}; state = {gate.state}")
                if out["say"]:
                    print("  | " + out["say"].replace("\n", "\n  | "))
                if out["run"] or not typed:
                    break
                gate.message(typed.pop(0))                         # a later message, typed while nothing is running
            if not out["run"]:
                break
            if out.get("to_model"):                                # change: the held call is dropped, the words go to the model
                print(f"  dropped: {[c['arguments']['path'] for c in out['cancelled']]}; handed to the model: {out['to_model']}")
                said += out["to_model"]
                continue
            run = gate.epoch                                       # continue: the checkpoint is back, the held call runs once
        done = gate.execute(run)
        if not done:
            break
        print(f"  step {step}: {text}  -> {done[0]['name']}({done[0]['arguments']['path']}): {done[0]['status']}")
    print(f"  files left: {files()}")


if __name__ == "__main__":
    print("task:", TASK)
    demo(["stop"])
    demo(["wait a moment", "ok, go on"])
    demo(["keep b.tmp, delete the rest"])
    demo(["thanks, looks good"])
