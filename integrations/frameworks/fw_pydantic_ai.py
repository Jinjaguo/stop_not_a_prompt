"""PydanticAI: Agent(tools=[function]) with a FunctionModel; sequential tool-call execution mode."""
from importlib.metadata import version

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

NAME, VERSION, KINDS = "PydanticAI", version("pydantic-ai-slim"), ("sync", "async")
ROUNDS = {1: (1, 2), 2: (3, 4)}    # the scripted model: two calls, two more calls, then "done"


async def run(tool, seen, ctl):
    def scripted(messages, info):
        seen.append(str(ModelMessagesTypeAdapter.dump_python(messages, mode="json")))
        if len(seen) not in ROUNDS:
            return ModelResponse(parts=[TextPart("done")])
        return ModelResponse(parts=[ToolCallPart("delete_file", {"i": i}, tool_call_id=f"c{i}") for i in ROUNDS[len(seen)]])

    agent = Agent(FunctionModel(scripted), tools=[tool])
    with agent.parallel_tool_call_execution_mode("sequential"):
        out = await agent.run("delete files 1-4")
    return out.output
