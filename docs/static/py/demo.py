"""What the project page runs in the browser. The gate is stopgate.Plug, the file from the repository, unchanged.

The agent is a script, not a model: it deletes the .tmp files one call at a time and knows nothing about the gate.
"""
import asyncio
import json

from stopgate import Plug, Refused
from stopgate.gate import HELD, RUNNING
from stopgate.plug import CLOSED

FILES = ["a.tmp", "b.tmp", "c.tmp", "d.tmp", "e.tmp", "f.tmp"]
SECONDS = 1.4


class Demo:
    def __init__(self, gated):
        self.gated, self.gate = gated, Plug()
        self.files, self.now = FILES + ["notes.txt"], None
        self.events, self.queued, self.ended, self.task = [], [], None, None

    async def delete_file(self, path):
        self.now = path
        self.events.append(["start", path])
        await asyncio.sleep(SECONDS)
        self.files.remove(path)
        self.now = None
        return "deleted"

    async def someone_elses_agent(self, delete_file):
        for path in FILES:
            await delete_file(path=path)
        return "All .tmp files are gone."

    async def run(self):
        tool = self.gate.tool(self.delete_file, name="delete_file") if self.gated else self.delete_file   # the one change
        try:
            self.events.append(["final", await self.someone_elses_agent(tool)])
            self.ended = "done"
        except Refused as e:
            self.events.append(["refused", str(e)])
            self.ended = "refused"

    def start(self):
        self.task = asyncio.ensure_future(self.run())

    def dispose(self):
        if self.task and not self.task.done():
            self.task.cancel()

    def queue(self, text):
        """Without the gate: a typed message waits until the loop comes back for it."""
        self.queued.append(text)

    def hold(self, text):
        """The first half of Plug.message(): the gate shuts and the words are kept. Nobody has read them yet."""
        g = self.gate
        with g._cv:
            if g.state in (RUNNING, CLOSED):
                g.typed = []
            if g.state == RUNNING:
                g.state = HELD
            g.typed.append(text)

    def route(self, meaning):
        """The second half: Plug.route() carries out the reading."""
        return json.dumps(self.gate.route(meaning))

    def snapshot(self):
        op = lambda r: f"{r['name']}({', '.join(f'{k}={v!r}' for k, v in r['arguments'].items())})"
        g = self.gate
        return json.dumps({"state": g.state if self.gated else RUNNING, "files": self.files, "now": self.now, "ended": self.ended,
                           "events": self.events, "queued": self.queued,
                           "log": [{"call": op(r), "status": r["status"]} for r in g.log] if self.gated else
                                  [{"call": f"delete_file(path={p!r})", "status": "no record"} for k, p in self.events if k == "start"],
                           "held": [op(r) + ("" if r["status"] == "held" else "  (refused)") for r in g.held],
                           "report": g.report() if self.gated and g.state == "stopped" else None})
