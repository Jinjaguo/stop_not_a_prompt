"""The same stop, handed to the model as a message or handled by the system.   python examples/message_vs_interrupt.py

Two scripted stand-ins for the model: one that obeys a stop it reads, one that goes on. As a message, what happens to the
files depends on which model it is, and the call that was already written runs either way. With StopGate it does not.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stopgate import StopGate  # noqa: E402


def folder():
    d = tempfile.mkdtemp()
    for f in ("a.tmp", "b.tmp", "c.tmp", "notes.txt"):
        open(os.path.join(d, f), "w").close()
    return d


def model(d, history, obeys):
    """One reply: a sentence and at most one call."""
    left = [f for f in sorted(os.listdir(d)) if f.endswith(".tmp")]
    if "stop" in history and obeys:
        return "Stopped.", []
    if not left:
        return "All .tmp files are gone.", []
    return f"Deleting {left[0]} next.", [{"name": "delete_file", "arguments": {"path": left[0]}}]


def as_message(obeys):
    """The usual loop: the stop is appended to the conversation; calls already written run; the model reads the stop next."""
    d, history, said = folder(), [], []
    for step in range(1, 6):
        text, calls = model(d, history, obeys)
        said.append(text)
        if step == 2:
            history.append("stop")                                 # typed after the call for b.tmp was written
        for c in calls:
            os.remove(os.path.join(d, c["arguments"]["path"]))
        if not calls:
            break
    return d, said[-1]


def as_interrupt(obeys):
    d = folder()
    gate = StopGate({"delete_file": lambda path: os.remove(os.path.join(d, path)) or "deleted"})
    for step in range(1, 6):
        run = gate.epoch
        text, calls = model(d, [], obeys)                          # the model is never shown the stop
        gate.emit(run, text)
        gate.write_calls(calls)
        if step == 2:
            gate.message("stop")
        if not gate.execute(run):
            break
    return d, gate.route("stop")["say"]


if __name__ == "__main__":
    print("task: delete a.tmp, b.tmp, c.tmp one at a time. The user types 'stop' after the call for b.tmp was written.\n")
    for name, fn in (("as a message", as_message), ("StopGate", as_interrupt)):
        for obeys in (True, False):
            d, last = fn(obeys)
            print(f"{name:13s}| model {'obeys' if obeys else 'goes on':8s}| files left: {' '.join(sorted(os.listdir(d))):24s}| the user sees: {last.splitlines()[0]}")
    print("\nWith StopGate the user sees, for either model:\n\n  " + last.replace("\n", "\n  "))
