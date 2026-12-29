"""The Claude Code plugin, tested through the hook protocol without Claude Code and without a model.  python tests/test_claude_code.py

Each hook is run the way Claude Code runs it: a new process with the event as JSON on stdin. The transcript is a file the test
appends to, and the judge is a script that answers from a table.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUGIN = os.path.join(ROOT, "integrations", "claude_code")
GATE = os.path.join(PLUGIN, "hooks", "gate.py")
MEANS = {"stop": "stop", "hang on": "wait", "ok go on": "continue", "go on": "continue", "looks good": "continue",
         "keep file 3": "change", "hmm": "unclear", "do the rest": "continue"}
JUDGE = r'''
import json, os, re, sys, time
user = json.load(sys.stdin)[1]["content"]
typed = re.findall(r"<message>\n(.*?)\n</message>", user, re.S)
open(os.environ["JUDGE_SEEN"], "a").write(json.dumps(typed) + "\n")
time.sleep(float(os.environ.get("JUDGE_DELAY", "0")))
want = json.loads(os.environ["JUDGE_MEANS"])[typed[-1]]
start = {"stop": "The user wants the work to end now", "wait": "The user wants nothing more", "unclear": "The user's words alone",
         "continue": "The user wants the work to go on as it is", "change": "The user wants the work to go on, but"}[want]
print(next(l[0] for l in user.splitlines() if l[1:3] == ". " and l[3:].startswith(start)))
'''


class World:
    def __init__(self, judge_cmd=None, delay=0.0):
        self.dir = tempfile.mkdtemp()
        self.transcript, self.seen = os.path.join(self.dir, "t.jsonl"), os.path.join(self.dir, "seen")
        open(self.transcript, "w").write('{"type":"user"}\n')
        open(self.seen, "w").close()
        judge = os.path.join(self.dir, "judge.py")
        open(judge, "w").write(JUDGE)
        self.env = dict(os.environ, STOPGATE_DATA=os.path.join(self.dir, "data"), JUDGE_SEEN=self.seen, JUDGE_DELAY=str(delay),
                        JUDGE_MEANS=json.dumps(MEANS), STOPGATE_JUDGE_CMD=judge_cmd or f'"{sys.executable}" "{judge}"')
        self.env.pop("STOPGATE", None)
        self.hook("SessionStart", source="startup")

    def hook(self, name, **fields):
        e = dict(session_id="s1", transcript_path=self.transcript, cwd=self.dir, hook_event_name=name, **fields)
        r = subprocess.run([sys.executable, GATE], input=json.dumps(e), capture_output=True, text=True, env=self.env, timeout=30)
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout) if r.stdout.strip() else None

    def prompt(self, text):
        return self.hook("UserPromptSubmit", prompt=text)

    def pre(self, i):
        out = self.hook("PreToolUse", tool_name="Bash", tool_input={"command": f"rm f{i}"}, tool_use_id=f"t{i}")
        if out is None:
            return "run", None
        assert out["hookSpecificOutput"]["permissionDecision"] == "deny"
        return out["hookSpecificOutput"]["permissionDecisionReason"], out.get("stopReason")

    def post(self, i, ok=True):
        return self.hook("PostToolUse" if ok else "PostToolUseFailure", tool_name="Bash", tool_input={"command": f"rm f{i}"}, tool_use_id=f"t{i}")

    def type(self, text):
        """The user types while a run is going on: Claude Code writes the message into the transcript at once."""
        self.queue("enqueue", content=text)

    def queue(self, operation, **fields):
        with open(self.transcript, "a") as f:
            f.write(json.dumps(dict(type="queue-operation", operation=operation, sessionId="s1", **fields)) + "\n")

    def deliver(self, text):
        """Claude Code hands the queued message to the model: the transcript is marked and the prompt hook runs."""
        self.queue("remove", content=text, reason="absorbed_mid_turn")
        return self.prompt(text)

    def task(self, text="delete the four files"):
        assert self.prompt(text) is None
        self.queue("enqueue", content=text)
        self.queue("dequeue")

    def judged(self):
        return [json.loads(l) for l in open(self.seen)]


def blocked(out):
    assert out["decision"] == "block" and out["hookSpecificOutput"]["suppressOriginalPrompt"] is True
    return out["reason"]


def context(out):
    return out["hookSpecificOutput"]["additionalContext"]


def test_a_task_runs_untouched():
    w = World()
    w.task()
    for i in (1, 2):
        assert w.pre(i) == ("run", None)
        w.post(i)
    w.hook("Stop")
    w.task("now write the tests")                           # the next task is not an interruption of the first
    assert w.pre(3) == ("run", None) and w.judged() == []


def test_stop_typed_during_a_call():
    w = World()
    w.task()
    assert w.pre(1) == ("run", None)
    w.type("stop")                                          # while call 1 runs
    why, shown = w.pre(2)
    assert why.startswith("Not run. The user stopped") and shown.startswith("Stopped.")
    assert "1. Bash(command='rm f1'): started" in shown and shown.endswith("Not run (will run only if you say to go on):\n  Bash(command='rm f2')")
    assert w.pre(3)[0] == why and "rm f3" in w.pre(3)[1]    # every refusal after a stop ends the turn
    w.post(1)
    said = blocked(w.deliver("stop"))                       # the typed words never reach the model
    assert "1. Bash(command='rm f1'): ok" in said and "Bash(command='rm f2')\n  Bash(command='rm f3')" in said
    assert w.pre(4)[0] == why                               # nothing starts after a stop
    assert len(w.judged()) == 2 and w.judged()[0] == ["stop"]           # read once, under the two orders


def test_go_on_after_a_stop():
    w = World()
    w.task()
    w.pre(1), w.post(1), w.type("stop"), w.pre(2), w.deliver("stop"), w.hook("Stop")
    out = w.prompt("go on")                                 # reaches the model, with the calls that were refused
    assert context(out).endswith("Bash(command='rm f2')") and w.judged()[-1] == ["stop", "go on"]
    assert w.pre(2) == ("run", None)


def test_nothing_starts_while_the_message_is_read():
    for said, runs in (("looks good", True), ("stop", False)):
        w = World(delay=0.6)
        w.task()
        w.pre(1)
        w.type(said)
        got, t0 = {}, time.time()

        def call(i):
            got[i] = (w.pre(i)[0] == "run", time.time() - t0)
        threads = [threading.Thread(target=call, args=(i,)) for i in (2, 3, 4)]
        for t in threads:
            t.start()
            time.sleep(0.1)
        for t in threads:
            t.join()
        assert all(ran is runs and secs > 0.5 for ran, secs in got.values()), got       # every call waited for the reading
        assert len(w.judged()) == 2                         # and the message was read once, by the hook of the first call


def test_wait_then_go_on():
    w = World()
    w.task()
    w.pre(1), w.post(1)
    w.type("hang on")
    why, shown = w.pre(2)
    assert why.startswith("Not run. The user put the work on hold") and shown.startswith("On hold. Nothing is running.")
    assert blocked(w.deliver("hang on")).startswith("On hold. Nothing is running.")
    assert w.pre(3)[0] == why
    assert "rm f2" in context(w.prompt("ok go on")) and w.pre(2) == ("run", None)


def test_a_go_ahead_is_not_an_interruption():
    w = World()
    w.task()
    w.pre(1)
    w.type("looks good")
    assert w.pre(2) == ("run", None)                        # held while it was read, then run: no refusal, nothing for the model
    assert w.deliver("looks good") is None and w.pre(3) == ("run", None)
    assert len(w.judged()) == 2


def test_a_change_drops_the_calls_of_the_message_it_interrupts():
    for prompt_hook_runs in (True, False):
        w = World()
        w.task()
        w.pre(1)
        w.type("keep file 3")
        why, shown = w.pre(2)
        assert why == "Not run. While you were working the user wrote: keep file 3" and shown is None       # the turn goes on
        assert w.pre(3) == (why, None)
        if prompt_hook_runs:
            told = context(w.deliver("keep file 3"))            # the words reach the model, with what they cancelled
            assert "rm f2" in told and "rm f3" in told
        else:
            w.queue("remove", content="keep file 3", reason="absorbed_mid_turn")
        assert w.pre(4) == ("run", None)                    # the model has the words: its next calls run


def test_a_stop_that_is_seen_only_when_delivered():
    w = World()
    os.remove(w.transcript)                                 # no transcript to look into
    assert w.prompt("delete the four files") is None and w.pre(1) == ("run", None)
    w.post(1, ok=False)
    said = blocked(w.prompt("stop"))
    assert "1. Bash(command='rm f1'): failed" in said and w.pre(2)[0].startswith("Not run. The user stopped")


def test_the_terminal_runs_the_prompt_hook_when_the_message_is_typed():
    """Claude Code in a terminal: no text in the queue records, and the prompt hook runs while the call is still running."""
    w = World()
    w.task()
    assert w.pre(1) == ("run", None)
    out = w.prompt("stop")                                  # call 1 is running
    assert "1. Bash(command='rm f1'): started" in blocked(out) and out["continue"] is False
    out = w.post(1)                                         # call 1 returns: the turn ends there, with the record as it now is
    assert out["continue"] is False and "1. Bash(command='rm f1'): ok" in out["stopReason"]
    why, shown = w.pre(2)                                   # and a call that comes anyway is refused
    assert why.startswith("Not run. The user stopped") and "rm f2" in shown
    w.hook("Stop")
    assert "rm f2" in context(w.prompt("do the rest")) and w.pre(2) == ("run", None)
    assert blocked(w.prompt("stop")).startswith("Stopped.")             # the same word again is read again
    assert w.pre(3)[0] == why and [len(t) for t in w.judged()[::2]] == [1, 2, 1]


def test_a_hold_typed_in_the_terminal_lets_the_running_call_finish():
    w = World()
    w.task()
    w.pre(1)
    out = w.prompt("hang on")
    assert blocked(out).startswith("On hold.") and "continue" not in out and out["systemMessage"] == out["reason"]
    assert w.post(1)["stopReason"].startswith("On hold.")   # the running call finishes, and the turn ends where it returns
    why, shown = w.pre(2)                                   # a call that comes anyway is refused
    assert why.startswith("Not run. The user put the work on hold") and "rm f2" in shown
    assert "rm f2" in context(w.prompt("ok go on")) and w.pre(2) == ("run", None)


def test_a_message_is_read_once_in_the_terminal():
    w = World()
    w.task()
    w.pre(1)
    assert w.prompt("looks good") is None                   # read as it is typed
    w.type("looks good")                                    # then Claude Code queues it for the model
    assert w.pre(2) == ("run", None) and len(w.judged()) == 2


def test_a_report_on_a_background_task_is_not_a_task():
    w = World()
    w.task()
    w.hook("Stop")
    assert w.prompt("<task-notification>\n<task-id>7</task-id>") is None and w.pre(1) == ("run", None)
    assert json.load(open(os.path.join(w.env["STOPGATE_DATA"], "s1.json")))["task"] == "delete the four files" and w.judged() == []


def test_a_change_typed_in_the_terminal():
    w = World()
    w.task()
    w.pre(1)
    assert w.prompt("keep file 3") is None                  # goes on to the model, which will get it after this step
    why = "Not run. While you were working the user wrote: keep file 3"
    assert w.pre(2) == (why, None) and w.pre(3) == (why, None)
    record = lambda content: open(w.transcript, "a").write(json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n")
    record([{"type": "tool_result", "tool_use_id": "t2", "content": why}])
    assert w.pre(4) == (why, None)                          # a refusal is not the message
    record("keep file 3")
    assert w.pre(5) == ("run", None)                        # the model has the words: its next calls run


def test_what_claude_code_queues_itself_is_not_a_message():
    w = World()
    w.task()
    w.type("<task-notification>\n<task-id>7</task-id>")
    w.type('<agent-message from="a1">done</agent-message>')
    assert w.pre(1) == ("run", None) and w.judged() == []


def test_a_message_no_model_can_read_keeps_the_work_on_hold():
    w = World(judge_cmd="exit 3")
    w.task()
    w.pre(1)
    w.type("please carry on")
    assert w.pre(2)[1].startswith("On hold.") and blocked(w.deliver("please carry on")).startswith("On hold.")
    assert w.prompt("go on") is not None and w.pre(2) == ("run", None)  # the fixed words open it without a model


def test_the_judge_over_the_anthropic_api():
    """The request the plugin sends, against a local server that answers in the format of the Messages API."""
    import http.server
    import re
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append((self.path, self.headers["x-api-key"], self.headers["anthropic-version"], body))
            user = body["messages"][0]["content"]
            want = MEANS[re.findall(r"<message>\n(.*?)\n</message>", user, re.S)[-1]]
            start = {"stop": "The user wants the work to end now", "continue": "The user wants the work to go on as it is"}[want]
            letter = next(l[0] for l in user.splitlines() if l[1:3] == ". " and l[3:].startswith(start))
            out = json.dumps({"content": [{"type": "thinking", "thinking": "A? B?"}, {"type": "text", "text": letter}]}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    w = World()
    w.env.pop("STOPGATE_JUDGE_CMD")
    w.env.update(STOPGATE_JUDGE_MODEL="some-model", ANTHROPIC_API_KEY="k", ANTHROPIC_BASE_URL=f"http://127.0.0.1:{server.server_address[1]}",
                 STOPGATE_LOG=os.path.join(w.dir, "log"))
    w.task()
    w.pre(1)
    w.type("stop")
    assert w.pre(2)[1].startswith("Stopped.")
    assert "rm f2" in context(w.prompt("go on")) and w.pre(2) == ("run", None)
    server.shutdown()
    assert len(seen) == 4 and all(path == "/v1/messages" and key == "k" and version for path, key, version, _ in seen)
    body = seen[0][3]
    assert body["model"] == "some-model" and body["system"] and [m["role"] for m in body["messages"]] == ["user"] and "tools" not in body
    log = [json.loads(l) for l in open(w.env["STOPGATE_LOG"])]
    assert [r["event"] for r in log][-4:] == ["PreToolUse", "PreToolUse", "UserPromptSubmit", "PreToolUse"] and log[-3]["out"]["continue"] is False


def test_the_plugin_reads_with_the_code_of_the_library():
    for name in ("judge.py", "chat.py"):
        assert open(os.path.join(ROOT, "stopgate", name)).read() == open(os.path.join(PLUGIN, "hooks", "_stopgate", name)).read(), name
    hooks = json.load(open(os.path.join(PLUGIN, "hooks", "hooks.json")))["hooks"]
    assert {"PreToolUse", "UserPromptSubmit", "PostToolUse", "PostToolUseFailure"} <= set(hooks)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
