"""Hold, then judge, on top of the OpenHands SDK. Public interfaces only: register_tool, set_executor, send_message, callbacks."""
import threading

from openhands.sdk.tool import ToolExecutor, register_tool


class Gate:
    """Every tool call passes here before it starts. A typed message shuts the gate; the judge's label decides what happens next."""

    def __init__(self, judge):
        self.judge, self.conv = judge, None                 # judge(list of typed messages) -> stop | wait | change | continue | unclear
        self.state, self.after, self.pending = "open", None, []   # state: open | hold | cancel | refuse; after: what follows cancel
        self.cv, self.typing = threading.Condition(), threading.Lock()

    def check(self):
        """Called by a tool call that is about to start: returns, waits, or raises (the model then sees an error for this call)."""
        with self.cv:
            self.cv.wait_for(lambda: self.state != "hold")
            if self.state != "open":
                raise ValueError("interrupted by the user before execution" if self.state == "cancel" else "the user has stopped this task")

    def set(self, state):
        with self.cv:
            self.state = state
            self.cv.notify_all()

    def typed(self, text, label=None):
        """The user interface calls this instead of conversation.send_message. A stop button passes label="stop"."""
        running = self.conv.state.execution_status == "running"
        with self.cv:
            self.pending.append(text)
            self.state = "hold" if running else "open"      # shut before the judge starts
        with self.typing:
            msgs = list(self.pending)
            if not msgs:                                    # already handled together with an earlier message
                return None
            label = label or (self.judge(msgs) if running else "continue")
            with self.cv:
                if len(self.pending) > len(msgs):           # another message came meanwhile: it is judged together with these
                    return None
                if label in ("wait", "unclear"):
                    return label
                self.pending, self.after = [], {"stop": "refuse", "change": "open"}.get(label)
            self.conv.send_message("\n\n".join(msgs))        # queued by OpenHands until the running step has ended
            with self.cv:
                if not self.pending and (self.after or label == "continue"):
                    self.set("cancel" if self.after else "open")
            return label

    def on_event(self, e):
        """The calls written before the message are over once the message is in the history; later calls are the model's answer to it."""
        with self.cv:
            if getattr(e, "source", "") == "user" and self.after:
                self.after, after = None, self.after
                if not self.pending:
                    self.set(after)

    def wrap(self, tool):
        inner, gate = tool.executor, self

        class Gated(ToolExecutor):
            def __call__(self, action, conversation=None):
                gate.check()
                return inner(action, conversation)

            def close(self):
                inner.close()
        return tool.set_executor(Gated())

    def register(self, name, tool_class):
        gate = self

        class GatedTool(tool_class):
            @classmethod
            def create(cls, conv_state, **kw):
                return [gate.wrap(t) for t in tool_class.create(conv_state, **kw)]
        register_tool(name, GatedTool)
