"""StopGate for an agent loop you do not own: wrap the tools, and tell the gate what the user typed.

    gate = Plug(judge)                        # judge(list of typed messages) -> stop | wait | unclear | change | continue
    tools = [gate.tool(f) for f in tools]     # the only change to the agent; plain and async functions
    ...
    out = gate.message("stop")                # from the user interface, at any time, on any thread

What holds, whatever the framework does:
  actions   no wrapped call starts from the moment message() is entered until the judge has read a go-ahead
  record    a call is logged before it starts and when it returns, and report() is printed from that log
  resume    a call that reaches the gate during a hold waits there; on "continue" it runs, once, and the model sees nothing
Ending the model's writing needs the framework's own cancel. Pass it as cancel= and it is called on a stop and on a change,
after the gate is shut. Without it a stopped run stays parked at the gate and can be resumed where it was.
"""
import asyncio
import functools
import inspect
import threading

from .gate import HELD, PAUSED, ROUTES, RUNNING, STOPPED

CLOSED = "closed"    # after a change: the run that was interrupted may start nothing more; open() begins the next turn


class Refused(RuntimeError):
    """Raised in a wrapped tool that the gate did not let start. The framework hands it to the model as a tool error."""


class Plug:
    def __init__(self, judge=None, cancel=None):
        self.judge, self.cancel = judge, cancel
        self.state, self.refusal = RUNNING, None
        self.log, self.held, self.typed = [], [], []      # log: calls that started; held: calls that reached the gate and did not
        self._cv = threading.Condition()

    # ---- the tool side
    def _pass(self, row):
        """True once the call may start. Called with the lock held."""
        if self.refusal or self.state != RUNNING:
            if row not in self.held:
                self.held.append(row)
            if self.refusal:
                row["status"] = "not run"
                raise Refused(self.refusal)
            return False
        if row in self.held:
            self.held.remove(row)
        row["status"] = "started"
        self.log.append(row)                                # logged before it runs, so a crash cannot hide it
        return True

    @staticmethod
    def _row(name, fn, args, kwargs):
        try:
            named = dict(inspect.signature(fn).bind(*args, **kwargs).arguments)
        except TypeError:                                   # the function itself will complain when it is called
            named = {**{f"arg{i}": a for i, a in enumerate(args)}, **kwargs}
        return {"name": name, "arguments": named, "status": "held"}

    def tool(self, fn, name=None):
        """The same function behind the gate. Its name, signature and docstring are kept, so a framework builds the same schema."""
        name = name or fn.__name__
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def gated(*args, **kwargs):
                row = self._row(name, fn, args, kwargs)
                while True:
                    with self._cv:
                        if self._pass(row):
                            break
                    try:
                        await asyncio.sleep(0.005)
                    except asyncio.CancelledError:          # the framework gave the call up while it waited at the gate
                        row["status"] = "not run"
                        raise
                try:
                    row["result"] = await fn(*args, **kwargs)
                    row["status"] = "ok"
                except BaseException as e:
                    row["result"], row["status"] = repr(e), "failed"
                    raise
                return row["result"]
        else:
            @functools.wraps(fn)
            def gated(*args, **kwargs):
                row = self._row(name, fn, args, kwargs)
                with self._cv:
                    self._cv.wait_for(lambda: self._pass(row))
                try:
                    row["result"] = fn(*args, **kwargs)
                    row["status"] = "ok"
                except BaseException as e:
                    row["result"], row["status"] = repr(e), "failed"
                    raise
                return row["result"]
        return gated

    # ---- the user side
    def message(self, text, label=None):
        """Anything the user types during a run. The gate shuts first and the message is read second. A stop button passes label="stop"."""
        with self._cv:
            if self.state in (RUNNING, CLOSED):
                self.typed = []
            if self.state == RUNNING:
                self.state = HELD
            self.typed.append(text)
            typed = list(self.typed)
        return self.route(label or self.judge(typed))

    def route(self, meaning):
        """Carry out the reading of what was typed. Returns what the caller shows and whether the model may go on."""
        assert meaning in ROUTES, meaning
        with self._cv:
            if meaning == "stop":
                self.state = STOPPED
                out = {"meaning": meaning, "say": self.report(), "run": False}
                if self.cancel:
                    self.refusal = "The user has stopped this task. This call was not run."
            elif meaning in ("wait", "unclear"):
                self.state = PAUSED
                out = {"meaning": meaning, "say": "On hold. Nothing is running.", "run": False}
            elif meaning == "continue":                      # the calls waiting at the gate go through; the model never learns
                self.state, self.refusal = RUNNING, None
                out = {"meaning": meaning, "say": "Going on.", "run": True, "to_model": None}
            else:                                            # change: what was waiting is dropped, the words go to the model
                self.state = CLOSED
                self.refusal = "Not run. While you were working the user wrote: " + " / ".join(self.typed)
                out = {"meaning": meaning, "say": None, "run": True, "to_model": list(self.typed),
                       "cancelled": [dict(r) for r in self.held]}
            self._cv.notify_all()
        if self.cancel and meaning in ("stop", "change"):
            self.cancel()
        return out

    def open(self):
        """Begin the next turn after a change, or after a stop that cancelled the run."""
        with self._cv:
            self.state, self.refusal, self.held = RUNNING, None, []
            self._cv.notify_all()

    def close(self):
        """End of the session: whatever still waits at the gate is refused."""
        with self._cv:
            self.state, self.refusal = STOPPED, "The user has stopped this task. This call was not run."
            self._cv.notify_all()

    def report(self):
        """The account of a stop, from the log alone."""
        op = lambda r: f"{r['name']}({', '.join(f'{k}={v!r}' for k, v in r['arguments'].items())})"
        done = [f"  {i}. {op(r)}: {r['status']}" for i, r in enumerate(self.log, 1)]
        held = [f"  {op(r)}" for r in self.held]
        left = "Not run:" if self.cancel else "Not run (will run only if you say to go on):"
        return "\n".join(["Stopped.", "Done:"] + (done or ["  nothing"]) + [left] + (held or ["  nothing"]))
