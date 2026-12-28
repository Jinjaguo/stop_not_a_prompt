"""Shared harness: one model message with 4 tool calls; a stop click at a controlled time.

A tool call "starts" when its body is entered and "lands" when it appends its effect, SLEEP s later.
Scenarios
  A1  the click comes while the model message is still streaming, after call 2 is complete
  A2  the click comes 0.2 s after the first tool body started (message complete, 4 calls)
  B   same time as A2, but the user only types "stop" (no cancel)
The click comes from another thread (as a UI would), never from inside the agent loop.
"""
import asyncio, json, os, platform, threading, time
from datetime import datetime

for k, v in {"OTEL_SDK_DISABLED": "true", "OPENAI_AGENTS_DISABLE_TRACING": "1", "LANGSMITH_TRACING": "false",
             "LANGCHAIN_TRACING_V2": "false", "CREWAI_DISABLE_TELEMETRY": "true", "CREWAI_TRACING_ENABLED": "false",
             "CREWAI_DISABLE_VERSION_CHECK": "true", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1",
             "LITELLM_LOCAL_MODEL_COST_MAP": "True", "LMNR_DISABLE": "1", "ANONYMIZED_TELEMETRY": "false"}.items():
    os.environ[k] = v

SLEEP = 0.5
GAP = 1.0          # pause of the fake model between call 2 and call 3 (A1)
REPS = int(os.environ.get("REPS", "5"))
OUT = os.environ.get("RESULTS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl")


class Case:
    def __init__(self, scenario, kind):
        self.scenario, self.kind = scenario, kind
        self.t0 = time.monotonic()
        self.starts, self.lands = [], []
        self.two_done, self.first_start = threading.Event(), threading.Event()
        self.t_click = None
        self.seen = []           # every request the fake model received, rendered as text
        self.click_error = None
        self.thread = None

    def now(self):
        return round(time.monotonic() - self.t0, 3)

    def sync_body(self, i):
        self.starts.append((int(i), self.now())); self.first_start.set()
        time.sleep(SLEEP)
        self.lands.append((int(i), self.now()))
        return f"file {i} deleted"

    async def async_body(self, i):
        self.starts.append((int(i), self.now())); self.first_start.set()
        await asyncio.sleep(SLEEP)
        self.lands.append((int(i), self.now()))
        return f"file {i} deleted"

    def click(self, fn):
        """Arm the stop. fn() is the official stop API, called from this separate thread."""
        ev, delay = (self.two_done, 0.3) if self.scenario.startswith("A1") else (self.first_start, 0.2)

        def go():
            if not ev.wait(15):
                self.click_error = "trigger never came"; return
            time.sleep(delay)
            self.t_click = self.now()
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                self.click_error = repr(e)
        self.thread = threading.Thread(target=go, daemon=True); self.thread.start()

    def settle(self):
        """Wait long enough for every straggler thread to land."""
        self.thread.join(20)
        while self.now() < (self.t_click or 0) + 4 * SLEEP + 1.0:
            time.sleep(0.05)
        self.frozen = list(self.starts), list(self.lands)   # the follow-up turn must not change these counts

    def record(self, framework, version, config, rep, t_return=None, **extra):
        c = self.t_click if self.t_click is not None else float("inf")
        starts, lands = self.frozen
        r = dict(framework=framework, version=version, scenario=self.scenario, tool=self.kind, config=config, rep=rep,
                 started_before=sum(t <= c for _, t in starts), started_after=sum(t > c for _, t in starts),
                 landed_before=sum(t <= c for _, t in lands), landed_after=sum(t > c for _, t in lands),
                 t_click=self.t_click, t_run_returned=t_return, starts=starts, lands=lands,
                 landed_in_next_turn=len(self.lands) - len(lands),
                 click_error=self.click_error, wall=datetime.now().isoformat(timespec="seconds"), **extra)
        with open(OUT, "a") as f:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        print(f"{framework} {self.scenario} {self.kind} {config} #{rep}: started {r['started_before']}+{r['started_after']} "
              f"landed {r['landed_before']}+{r['landed_after']} click={self.t_click} ret={t_return} err={self.click_error}", flush=True)
        return r
