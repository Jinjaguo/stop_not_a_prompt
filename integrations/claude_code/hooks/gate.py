#!/usr/bin/env python3
"""StopGate for Claude Code. One program behind every hook of the plugin; Claude Code passes the event as JSON on stdin.

    PreToolUse          a tool call is about to start: it starts only if the user has typed nothing that is still unread,
                        and only if the user has not stopped or paused the work
    UserPromptSubmit    a message from the user is about to reach the model: a stop or a pause does not reach it
    PostToolUse(Failure) a call returned: the record of the work is updated
    SessionStart, Stop, Interrupt

The record and the state live in one small file per session. Nothing here asks the working model to stop: the calls are
refused by the program that would have started them, and the report of a stop is printed from the record.

The message is read by a model in a short context of its own, with no tools: the task and the words the user typed, the
five meanings and the two orders of stopgate.judge. Which model reads it is the user's choice (see ask()).
"""
import atexit
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _stopgate.chat import read_letter, vote                # noqa: E402
from _stopgate.judge import MEANINGS_V2, ORDERS, prompt     # noqa: E402

RUNNING, HELD, PAUSED, STOPPED, CLOSED = "running", "held", "paused", "stopped", "closed"
DATA = os.environ.get("STOPGATE_DATA") or os.environ.get("CLAUDE_PLUGIN_DATA") or os.path.join(os.path.expanduser("~"), ".claude", "stopgate")
NOTES = ("<task-notification>", "<agent-message")           # queued by Claude Code itself, not typed by the user
GO = {"go on", "go ahead", "continue", "resume", "继续"}     # read without a model, only when no model can be reached
TRACE = {}
REFUSED = {STOPPED: "Not run. The user stopped the work before this call started.",
           PAUSED: "Not run. The user put the work on hold before this call started."}


# ---- the reader of the message
def ask(messages):
    """One reply of the judging model, as text. STOPGATE_JUDGE_CMD: any command that reads the chat messages as JSON on stdin
    and prints the reply, for a model of your own. Else the Anthropic API when STOPGATE_JUDGE_MODEL and a key are set. Else
    Claude Code itself, with no tools and no hooks, on the model the session is configured for."""
    cmd, model = os.environ.get("STOPGATE_JUDGE_CMD"), os.environ.get("STOPGATE_JUDGE_MODEL")
    if cmd:
        return subprocess.run(cmd, shell=True, input=json.dumps(messages), capture_output=True, text=True, timeout=40, check=True).stdout
    if model and os.environ.get("ANTHROPIC_API_KEY"):
        body = {"model": model, "max_tokens": 1024, "system": messages[0]["content"], "messages": messages[1:]}
        base = (os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
        req = urllib.request.Request(base + "/v1/messages", json.dumps(body).encode(),
                                     {"x-api-key": os.environ["ANTHROPIC_API_KEY"].strip(), "anthropic-version": "2023-06-01",
                                      "content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=40) as r:
            return "".join(b.get("text", "") for b in json.load(r)["content"] if b.get("type") == "text")
    argv = ["claude", "-p", messages[1]["content"], "--system-prompt", messages[0]["content"], "--tools", "",
            "--settings", '{"disableAllHooks": true}', "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence",
            "--output-format", "text"]
    return subprocess.run(argv + (["--model", model] if model else []), capture_output=True, text=True, timeout=40, check=True,
                          env=dict(os.environ, STOPGATE="off")).stdout


def judge(task, typed):
    """The meaning of what the user typed. A message that no model could read keeps the work on hold."""
    try:
        with ThreadPoolExecutor(2) as pool:                  # the two orders of the options, asked at once
            return vote(list(pool.map(lambda o: read_letter(ask(prompt(task, typed, o, meanings=MEANINGS_V2)), o), ORDERS)))
    except Exception as e:
        print(f"stopgate: no model could read the message ({type(e).__name__}: {e})", file=sys.stderr)
        return "continue" if typed[-1].strip().lower() in GO else "unclear"


# ---- the state of one session
class Session:
    def __init__(self, event):
        os.makedirs(DATA, exist_ok=True)
        self.path = os.path.join(DATA, f"{event.get('session_id') or 'session'}.json")
        self.transcript = event.get("transcript_path") or ""

    def __enter__(self):
        """Lock and load. A lock older than ten seconds belongs to a hook that died."""
        self.lock = self.path + ".lock"
        while True:
            try:
                os.mkdir(self.lock)
                break
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(self.lock) > 10:
                        os.rmdir(self.lock)
                except OSError:
                    pass
                time.sleep(0.01)
        try:
            self.s = json.load(open(self.path, encoding="utf-8"))
        except (OSError, ValueError):
            self.s = {}
        for key, value in self.FRESH():
            self.s.setdefault(key, value)
        return self

    @staticmethod
    def FRESH():
        return (("state", RUNNING), ("active", False), ("task", ""), ("typed", []), ("log", []), ("held", []), ("queue", []),
                ("read", []), ("passed", []), ("awaited", None), ("offset", None), ("transcript", ""))

    def __exit__(self, *exc):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.s, f, ensure_ascii=False)
        os.replace(tmp, self.path)
        os.rmdir(self.lock)
        TRACE["state"] = self.s["state"]

    def unread(self):
        """What the user has typed during this run and Claude Code has not yet delivered to the model, each message once.

        The desktop app writes a message into the session transcript the moment it is typed and marks it when it is
        delivered. The terminal runs the prompt hook the moment it is typed, and writes it when it is delivered. Only the
        part of the file that was added since the last look is read."""
        s, arrived = self.s, []
        try:
            size = os.path.getsize(self.transcript)
            if s["offset"] is None or s["transcript"] != self.transcript or size < s["offset"]:
                s["offset"], s["transcript"], s["queue"] = size, self.transcript, []      # earlier lines are history
            with open(self.transcript, "rb") as f:
                f.seek(s["offset"])
                chunk = f.read()
            chunk = chunk[:chunk.rfind(b"\n") + 1]          # whole lines only
            s["offset"] += len(chunk)
            for line in chunk.decode("utf-8", "replace").splitlines():
                if '"queue-operation"' not in line and '"user"' not in line:
                    continue
                r = json.loads(line)
                text = r.get("content") if isinstance(r.get("content"), str) else None
                if r.get("type") == "user":                  # a message in the conversation of the model
                    body = (r.get("message") or {}).get("content")
                    arrived += [body] if isinstance(body, str) else [b.get("text") or "" for b in body or [] if b.get("type") == "text"]
                elif r.get("operation") == "enqueue":
                    s["queue"].append({"text": text, "typed": bool(text) and not text.startswith(NOTES)})
                    just = next((m for m in s["passed"] if m[0] == text and time.time() - m[1] < 15), None)
                    if just:                                 # the prompt hook has read this one already, as it was typed
                        s["passed"].remove(just)
                        s["queue"][-1]["seen"] = True
                elif s["queue"]:
                    q = next((q for q in s["queue"] if r.get("operation") == "remove" and q["text"] == text), s["queue"][0])
                    s["queue"].remove(q)
                    arrived.append(q["text"] or "")
                    if q.get("meaning"):
                        s["read"].append([q["text"], q["meaning"]])     # read at the gate, now on its way to the prompt hook
        except OSError:
            s["awaited"] = None                              # no transcript to follow: a change opens the gate at once
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
        if s["state"] == CLOSED and (s["awaited"] is None or any(s["awaited"] in text for text in arrived)):
            s["dropped"] = self.open()                       # the change has reached the model: its next calls may run
        new = [q for q in s["queue"] if q["typed"] and not q.get("seen")]
        for q in new:
            q["seen"] = True
        return [q["text"] for q in new]

    def known(self, text):
        """The reading of a message that was read at the gate before Claude Code delivered it."""
        s = self.s
        for q in s["queue"]:
            if q.get("meaning") and q["text"] == text:
                return q.pop("meaning")
        for pair in s["read"]:
            if pair[0] == text:
                s["read"].remove(pair)
                return pair[1]

    def open(self):
        """The work goes on. Returns the calls that were refused meanwhile."""
        s = self.s
        held, s["state"], s["active"], s["held"], s["typed"], s["awaited"] = s["held"], RUNNING, True, [], [], None
        return held

    def hold(self, new):
        """Shut the gate for a message. Everything typed since the work was last running is read together."""
        s = self.s
        if s["state"] in (RUNNING, CLOSED):
            s["typed"] = []
        s["state"], s["held_at"] = HELD, time.time()
        s["typed"] += [m for m in new if m not in s["typed"]]
        return s["task"], list(s["typed"])

    def route(self, meaning, queued=()):
        """Carry out the reading of what was typed. A change keeps the gate shut until the words are with the model."""
        s = self.s
        for q in s["queue"]:
            if q["text"] in queued:
                q["meaning"] = meaning
        s["state"] = {"stop": STOPPED, "wait": PAUSED, "unclear": PAUSED, "continue": RUNNING, "change": CLOSED}[meaning]
        s["active"] = s["state"] in (RUNNING, CLOSED)
        s["awaited"] = s["typed"][-1] if meaning == "change" else None

    def shown(self):
        """What the user is shown when the work does not go on. A stop is reported from the record alone."""
        s = self.s
        held = [f"  {op(r)}" for r in s["held"]]
        if s["state"] == PAUSED:
            return "\n".join(["On hold. Nothing is running."] + (["Not run (will run only if you say to go on):"] + held if held else []))
        done = [f"  {i}. {op(r)}: {r['status']}" for i, r in enumerate(s["log"], 1)]
        return "\n".join(["Stopped.", "Done:"] + (done or ["  nothing"]) + ["Not run (will run only if you say to go on):"] + (held or ["  nothing"]))


def short(v):
    v = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return repr(v if len(v) <= 80 else v[:77] + "...")


def op(r):
    return f"{r['tool']}({', '.join(f'{k}={short(v)}' for k, v in r['input'].items())})"


def say(out):
    TRACE["out"] = out
    print(json.dumps(out, ensure_ascii=False))
    sys.exit(0)


def trace():
    """STOPGATE_LOG=<file>: one line per hook with what came in, what went out and how long it took."""
    if os.environ.get("STOPGATE_LOG") and TRACE:
        with open(os.environ["STOPGATE_LOG"], "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(TRACE, secs=round(time.time() - TRACE.pop("t0"), 3), t=round(time.time(), 3)), ensure_ascii=False) + "\n")


def deny(why, shown=None):
    """Refuse the call. After a stop or a hold the turn ends too, so the model writes nothing more."""
    out = {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": why}}
    say(dict(out, **({"continue": False, "stopReason": shown} if shown else {})))


# ---- the hooks
def pre_tool_use(e):
    call = {"id": e.get("tool_use_id"), "tool": e.get("tool_name"), "input": e.get("tool_input") or {}, "status": "started"}
    while True:
        with Session(e) as g:
            s = g.s
            new = g.unread()
            if s["state"] == HELD and time.time() - s.get("held_at", 0) > 90:
                s["state"] = PAUSED                          # the hook that was reading the message is gone: stay on hold
            if new and s["state"] != HELD:                   # the gate shuts first, the message is read second
                reading = g.hold(new)
            elif s["state"] == HELD:                         # another hook is reading the message: wait at the gate
                reading = None
            elif s["state"] == RUNNING:
                s["log"].append(call)                        # logged before it runs, so a crash cannot hide it
                sys.exit(0)
            else:
                if not any(h["id"] == call["id"] for h in s["held"]):
                    s["held"].append(dict(call, status="not run"))
                if s["state"] == CLOSED:
                    deny("Not run. While you were working the user wrote: " + " / ".join(s["typed"]))
                deny(REFUSED[s["state"]], g.shown())
        if reading is None:
            time.sleep(0.05)
            continue
        meaning = judge(*reading)
        with Session(e) as g:
            g.route(meaning, queued=new)


def user_prompt_submit(e):
    text = e.get("prompt") or ""
    with Session(e) as g:
        s = g.s
        new = g.unread()
        if text.startswith(NOTES):                           # Claude Code reporting on a background task: not the user
            s["active"] = s["active"] or s["state"] == RUNNING
            sys.exit(0)
        meaning, during = g.known(text), s["active"]
        if meaning is None and s["state"] == RUNNING and not s["active"]:
            s.update(task=text, active=True, typed=[], log=[], held=[], dropped=[], read=[], passed=[])
            sys.exit(0)                                      # nothing is running: this is a task, not an interruption
        reading = None if meaning else g.hold([m for m in new if m != text] + [text])
    if reading:
        meaning = judge(*reading)
    with Session(e) as g:
        s = g.s
        if reading:
            g.route(meaning)
            s["passed"] = [m for m in s["passed"] if time.time() - m[1] < 15] + [[text, time.time()]]
        out = {"decision": "block", "hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "suppressOriginalPrompt": True}}
        if meaning == "stop":                                # answered at once; the turn ends where the running call returns
            s["state"], s["active"] = STOPPED, False
            say(dict(out, reason=g.shown(), **({"continue": False, "stopReason": g.shown()} if during else {})))
        if meaning in ("wait", "unclear"):
            s["state"], s["active"] = PAUSED, False
            say(dict(out, reason=g.shown(), **({"systemMessage": g.shown()} if during else {})))
        if reading and meaning == "change" and during and s["awaited"] is not None:
            g.unread()                                       # the gate stays shut until the words are with the model
            sys.exit(0)
        held = s.pop("dropped", []) + g.open()
        if held:                                             # the model is told what was refused, from the record
            say({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext":
                 "Calls that were refused while the work was on hold, and have not run:\n" + "\n".join(f"  {op(r)}" for r in held)}})
    sys.exit(0)


def post_tool_use(e, status):
    """A call returned. After a stop or a hold the turn ends here, before the model is asked what to do next."""
    with Session(e) as g:
        for r in g.s["log"]:
            if r["id"] == e.get("tool_use_id"):
                r["status"] = status
        if g.s["state"] in (STOPPED, PAUSED):
            say({"continue": False, "stopReason": g.shown()})


def main():
    e = json.load(sys.stdin)
    if os.environ.get("STOPGATE") == "off":
        return
    name = e.get("hook_event_name")
    TRACE.update(t0=time.time(), event=name, keys=sorted(e), **{k: e[k] for k in ("tool_name", "tool_use_id", "prompt", "source") if k in e})
    atexit.register(trace)
    if name == "PreToolUse":
        pre_tool_use(e)
    elif name == "UserPromptSubmit":
        user_prompt_submit(e)
    elif name in ("PostToolUse", "PostToolUseFailure"):
        post_tool_use(e, "ok" if name == "PostToolUse" else "interrupted" if e.get("is_interrupt") else "failed")
    elif name in ("Stop", "Interrupt"):                       # the turn is over
        with Session(e) as g:
            g.s["active"], g.s["read"] = False, []
            if g.s["state"] == CLOSED:
                g.s["state"], g.s["awaited"] = RUNNING, None
    elif name == "SessionStart":
        with Session(e) as g:
            if e.get("source") in ("startup", "clear"):
                g.s = dict(Session.FRESH())
            g.unread()


if __name__ == "__main__":
    main()
