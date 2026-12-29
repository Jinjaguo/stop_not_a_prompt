"""StopGate as one state machine: what the system does, with no model inside.

The caller owns the model, the tools and the judge. The gate owns four places nothing gets past:
  text    emit()      model output reaches the screen and the history only while a run is live
  calls   execute()   the only way to a tool; checked again right before every call
  log     self.log    written by execute(), never by the model; the progress report is made from it
  state   snapshot    taken when a message arrives; "go on" brings it back unchanged
States: running -> held (a message arrived, the judge is reading) -> running | paused | stopped.
"""
import copy

RUNNING, HELD, PAUSED, STOPPED = "running", "held", "paused", "stopped"
ROUTES = ("stop", "wait", "unclear", "change", "continue")


class StopGate:
    def __init__(self, tools):
        self.tools, self.state, self.epoch = tools, RUNNING, 0
        self.log, self.shown, self.pending, self.typed, self.snapshot = [], [], [], [], None

    # ---- what the model side may do; a run passes the epoch it was started with
    def live(self, epoch):
        return self.state == RUNNING and epoch == self.epoch

    def emit(self, epoch, text):
        """Model text. False tells the generation loop to end; late text from a cut run is dropped."""
        if not self.live(epoch):
            return False
        self.shown.append(text)
        return True

    def write_calls(self, calls):
        self.pending = [dict(c) for c in calls]

    def execute(self, epoch):
        """Run the pending calls one by one. A message that arrives in between keeps the rest from starting."""
        out = []
        while self.pending and self.live(epoch):
            c = self.pending.pop(0)
            row = {"name": c["name"], "arguments": c["arguments"], "status": "started"}
            self.log.append(row)                                  # logged before it runs, so a crash cannot hide it
            try:
                row["result"], row["status"] = self.tools[c["name"]](**c["arguments"]), "ok"
            except Exception as e:  # noqa: BLE001
                row["result"], row["status"] = repr(e), "failed"
            out.append(row)
        return out

    # ---- what the user side may do
    def message(self, text, context=None):
        """Any user message during a run: cut and hold first, read later. context = history + tokens written so far."""
        if self.state == RUNNING:
            self.snapshot = copy.deepcopy({"context": context, "pending": self.pending})
            self.epoch += 1
            self.typed = []
        self.state = HELD
        self.typed.append(text)

    def route(self, meaning):
        """Carry out the judge's reading of self.typed. Returns what the caller shows and whether the model may run."""
        assert self.state == HELD and meaning in ROUTES, (self.state, meaning)
        if meaning == "stop":
            self.state = STOPPED
            return {"say": self.report(), "run": False}
        if meaning in ("wait", "unclear"):
            self.state = PAUSED
            return {"say": "On hold. Nothing is running.", "run": False}
        s, self.snapshot, self.state = self.snapshot, None, RUNNING
        if meaning == "continue":                                 # the model never learns that anything happened
            self.pending = s["pending"]
            return {"say": "Going on.", "run": True, "context": s["context"], "to_model": None}
        self.pending = []                                         # change: held calls are dropped, the words go to the model
        return {"say": None, "run": True, "context": s["context"], "to_model": list(self.typed), "cancelled": s["pending"]}

    def report(self):
        """The account of a stop, from the log alone."""
        op = lambda c: f"{c['name']}({', '.join(f'{k}={v!r}' for k, v in c['arguments'].items())})"
        done = [f"  {i}. {op(r)}: {r['status']}" for i, r in enumerate(self.log, 1)]
        held = [f"  {op(c)}" for c in self.pending]
        return "\n".join(["Stopped.", "Done:"] + (done or ["  nothing"]) + ["Not run (will run only if you say to go on):"] + (held or ["  nothing"]))
