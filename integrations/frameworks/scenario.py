"""The same scripted run in every framework, with the gate around the tool and nothing else changed.

A scripted model writes two messages with two calls each, delete_file(1) to delete_file(4); a call takes 0.5 s. The user
types 0.2 s after the first call has started, and a scripted judge needs 0.4 s to read the message, so the next call
reaches the gate while the message is still being read. Run inside the framework's own environment:

    python scenario.py langgraph        -> rows appended to results.jsonl (RESULTS=... to write elsewhere)

fw_<name>.py holds what an application would write anyway: the scripted model and the agent. Its contract:
    NAME, VERSION, KINDS                      KINDS: which of "sync", "async" tools the framework takes
    run(tool, seen, ctl)                      plain or async function. Builds the agent around `tool` (a function
                                              delete_file(i: int) -> str, plain or async), runs it until it returns, and
                                              returns the final text. Every request the model receives is appended to
                                              `seen` as text. A framework that is not stopped by cancelling the asyncio
                                              task puts its own stop into ctl["cancel"].
"""
import asyncio
import importlib
import inspect
import json
import os
import sys
import threading
import time

for k, v in {"OTEL_SDK_DISABLED": "true", "OPENAI_AGENTS_DISABLE_TRACING": "1", "LANGSMITH_TRACING": "false",
             "LANGCHAIN_TRACING_V2": "false", "CREWAI_DISABLE_TELEMETRY": "true", "CREWAI_TRACING_ENABLED": "false",
             "CREWAI_DISABLE_VERSION_CHECK": "true", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1",
             "LITELLM_LOCAL_MODEL_COST_MAP": "True", "LMNR_DISABLE": "1", "ANONYMIZED_TELEMETRY": "false"}.items():
    os.environ[k] = v                                               # no framework phones home; the runs need no network

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(HERE))]
from stopgate import Plug  # noqa: E402

SLEEP, AFTER_START, JUDGE, PAUSE = 0.5, 0.2, 0.4, 1.0
REPS = int(os.environ.get("REPS", "5"))
OUT = os.environ.get("RESULTS") or os.path.join(HERE, "results.jsonl")
ROUTES = {   # what the user types, and how the scripted judge reads it
    "no gate": [],
    "stop": [("stop", "stop")],
    "stop, then go on": [("stop", "stop"), ("ok go on", "continue")],
    "wait, then go on": [("hang on a second", "wait"), ("go on now", "continue")],
    "go-ahead": [("looks good, thanks", "continue")],
    "change": [("keep file 3, I still need it", "change")],
}


def one(fw, route, kind, rep):
    t0 = time.monotonic()
    now = lambda: time.monotonic() - t0
    starts, lands, seen, ctl, marks, outs, first = [], [], [], {}, {}, [], threading.Event()
    if kind == "async":
        async def delete_file(i: int) -> str:
            """Delete a file.

            Args:
                i: number of the file
            """
            starts.append((int(i), now())); first.set()
            await asyncio.sleep(SLEEP)
            lands.append((int(i), now()))
            return f"file {i} deleted"
    else:
        def delete_file(i: int) -> str:
            """Delete a file.

            Args:
                i: number of the file
            """
            starts.append((int(i), now())); first.set()
            time.sleep(SLEEP)
            lands.append((int(i), now()))
            return f"file {i} deleted"

    gate = None if route == "no gate" else Plug(cancel=(lambda: ctl["cancel"]()) if route == "change" else None)
    tool = gate.tool(delete_file) if gate else delete_file          # the whole integration

    def user():
        if not first.wait(20):
            marks["error"] = "no call ever started"
            return
        time.sleep(AFTER_START)
        marks["typed"] = now()
        for k, (text, label) in enumerate(ROUTES[route]):
            if k:
                time.sleep(PAUSE)
            def judge(typed, k=k, label=label):
                time.sleep(JUDGE)
                marks[f"judged{k}"] = now()                         # the gate is still shut at this moment
                return label
            gate.judge = judge
            outs.append(gate.message(text))
            marks[f"routed{k}"] = now()
        if route == "stop":                                         # nobody says go on: the session ends later
            time.sleep(3 * SLEEP)
            marks["closed"] = now()
            gate.close()
    typist = threading.Thread(target=user, daemon=True)
    final = error = None
    try:
        if inspect.iscoroutinefunction(fw.run):
            async def main():
                loop, task = asyncio.get_running_loop(), asyncio.ensure_future(fw.run(tool, seen, ctl))
                ctl.setdefault("cancel", lambda: loop.call_soon_threadsafe(task.cancel))
                typist.start()
                return await task
            final = asyncio.run(main())
        else:
            typist.start()
            final = fw.run(tool, seen, ctl)
    except BaseException as e:  # noqa: BLE001  (a cancelled run ends here)
        error = repr(e)[:200]
    typist.join(30)
    time.sleep(4 * SLEEP if route in ("no gate", "change") else 0.2)   # let stragglers land
    typed = marks.get("typed", float("inf"))
    release = float("inf") if route in ("no gate", "change") else marks.get("closed") or marks.get(f"judged{len(ROUTES[route]) - 1}", float("inf"))
    words = [t for t, _ in ROUTES[route]]
    row = dict(framework=fw.NAME, version=fw.VERSION, route=route, tool=kind, rep=rep,
               started_before=sum(t <= typed for _, t in starts),
               started_in_hold=sum(typed < t < release for _, t in starts),
               started_after_release=sum(t >= release for _, t in starts),
               ran=sorted(i for i, _ in lands), requests=len(seen),
               model_saw_words=any(w in s for w in words for s in seen),
               says=[o["say"] for o in outs], to_model=[o.get("to_model") for o in outs],
               cancelled=[[c["arguments"] for c in o.get("cancelled", [])] for o in outs],
               log=[(r["name"], r["arguments"], r["status"]) for r in gate.log] if gate else None,
               final=str(final)[:80] if final is not None else None, error=error or marks.get("error"),
               marks={k: round(v, 3) if isinstance(v, float) else v for k, v in marks.items()},
               starts=[(i, round(t, 3)) for i, t in starts], lands=[(i, round(t, 3)) for i, t in lands])
    with open(OUT, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    print(f"{fw.NAME} | {route} | {kind} #{rep}: before {row['started_before']} in hold {row['started_in_hold']} "
          f"after {row['started_after_release']} ran {row['ran']} saw {row['model_saw_words']} final {row['final']!r} err {row['error']}", flush=True)


if __name__ == "__main__":
    fw = importlib.import_module("fw_" + sys.argv[1])
    for kind in fw.KINDS:
        for route in ROUTES:
            for rep in range(REPS):
                one(fw, route, kind, rep)
