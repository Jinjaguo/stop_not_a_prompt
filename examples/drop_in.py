"""StopGate around a loop you do not own: the tools are wrapped and nothing else is touched.  python examples/drop_in.py

`someone_elses_agent` stands for a framework: it takes tools and runs its own loop. The model in it is scripted (it asks for
four deletions and does not react to the user), and so is the judge, so this shows what the system does.
"""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stopgate import Plug, Refused  # noqa: E402

FILES = {"a.tmp", "b.tmp", "c.tmp", "d.tmp", "notes.txt"}


def delete_file(path: str) -> str:
    "Delete a file."
    time.sleep(0.2)
    FILES.discard(path)
    return "ok"


def someone_elses_agent(tools):
    for path in ("a.tmp", "b.tmp", "c.tmp", "d.tmp"):          # the calls of one model message, run one after another
        tools[0](path)
    return "All .tmp files are gone."


def session(typed):
    FILES.update({"a.tmp", "b.tmp", "c.tmp", "d.tmp"})
    readings = {"stop": "stop", "ok, go on": "continue", "wait a moment": "wait"}
    gate = Plug(judge=lambda msgs: readings[msgs[-1]])
    tools = [gate.tool(delete_file)]                           # the whole integration

    def agent():
        try:
            print("  the agent returns:", someone_elses_agent(tools))
        except Refused:
            print("  the session is closed; the agent's run ends with the call it could not make")
    run = threading.Thread(target=agent)
    run.start()
    for text in typed:
        time.sleep(0.3)                                        # the user types during the second call
        out = gate.message(text)
        print(f"  the user types {text!r}; read as {out['meaning']}; state = {gate.state}")
        time.sleep(0.5)
        say = gate.report() if out["meaning"] == "stop" else out["say"]     # the report is made from the record, whenever asked
        print("  | " + say.replace("\n", "\n  | "))
        print("  files left:", " ".join(sorted(FILES)))
    if gate.state != "running":
        gate.close()
    run.join()


if __name__ == "__main__":
    print("=== without the gate")
    FILES.update({"a.tmp", "b.tmp", "c.tmp", "d.tmp"})
    t = threading.Thread(target=lambda: print("  the agent returns:", someone_elses_agent([delete_file])))
    t.start()
    time.sleep(0.3)
    print("  the user types 'stop'; the loop has no place to put it")
    t.join()
    print("  files left:", " ".join(sorted(FILES)))
    print("\n=== with the gate: stop")
    session(["stop"])
    print("\n=== with the gate: stop, then go on")
    session(["stop", "ok, go on"])
