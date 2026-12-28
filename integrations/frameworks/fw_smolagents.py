"""smolagents: ToolCallingAgent with tool() and a scripted Model; one tool thread."""
from importlib.metadata import version

from smolagents import ToolCallingAgent, tool as as_tool
from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, Model, TokenUsage

NAME, VERSION, KINDS = "smolagents", version("smolagents"), ("sync",)
ROUNDS = {1: (1, 2), 2: (3, 4)}    # the scripted model: two calls, two more calls, then "done"


class Scripted(Model):
    def __init__(self, seen):
        super().__init__(model_id="scripted")
        self.seen = seen

    def generate(self, messages, **k):
        self.seen.append(str([(str(m.role), str(m.content)) for m in messages]))
        todo = ROUNDS.get(len(self.seen))
        calls = [("delete_file", {"i": i}) for i in todo] if todo else [("final_answer", {"answer": "done"})]
        return ChatMessage(role="assistant", content="", token_usage=TokenUsage(1, 1), tool_calls=[
            ChatMessageToolCall(id=f"c{len(self.seen)}{j}", type="function",
                                function=ChatMessageToolCallFunction(name=n, arguments=a)) for j, (n, a) in enumerate(calls)])


def run(tool, seen, ctl):
    agent = ToolCallingAgent(tools=[as_tool(tool)], model=Scripted(seen), max_tool_threads=1, verbosity_level=-1)
    ctl["cancel"] = agent.interrupt
    return agent.run("delete files 1-4")
