"""AutoGen AgentChat: AssistantAgent(tools=[function]) with a scripted model client."""
from importlib.metadata import version

from autogen_agentchat.agents import AssistantAgent
from autogen_core import FunctionCall
from autogen_core.models import CreateResult, RequestUsage
from autogen_ext.models.replay import ReplayChatCompletionClient

NAME, VERSION, KINDS = "AutoGen AgentChat", version("autogen-agentchat"), ("sync", "async")
ROUNDS = {1: (1, 2), 2: (3, 4)}    # the scripted model: two calls, two more calls, then "done"
CALL = lambda i: FunctionCall(id=f"c{i}", name="delete_file", arguments='{"i": %d}' % i)
INFO = {"vision": False, "function_calling": True, "json_output": False, "family": "unknown", "structured_output": False}


class Scripted(ReplayChatCompletionClient):
    seen = None

    async def create(self, messages, **k):
        self.seen.append(str([m.model_dump(mode="json") for m in messages]))
        todo, usage = ROUNDS.get(len(self.seen)), RequestUsage(prompt_tokens=1, completion_tokens=1)
        return CreateResult(finish_reason="function_calls" if todo else "stop", content=[CALL(i) for i in todo] if todo else "done",
                            usage=usage, cached=False)


async def run(tool, seen, ctl):
    model = Scripted(["unused"], model_info=INFO)
    model.seen = seen
    agent = AssistantAgent("a", model_client=model, tools=[tool], max_tool_iterations=5)
    out = await agent.run(task="delete files 1-4")
    return out.messages[-1].content
