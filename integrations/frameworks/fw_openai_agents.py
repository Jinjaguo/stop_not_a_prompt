"""OpenAI Agents SDK: Agent + Runner.run with function_tool and a scripted model."""
from importlib.metadata import version

from agents import Agent, RunConfig, Runner, function_tool
from agents.run_config import ToolExecutionConfig
from agents.testing import ScriptedModel, assistant_message, function_call

NAME, VERSION, KINDS = "OpenAI Agents SDK", version("openai-agents"), ("sync", "async")


class Scripted(ScriptedModel):
    seen = None

    async def get_response(self, *a, **k):
        self.seen.append(str(a[1] if len(a) > 1 else k["input"]))
        return await super().get_response(*a, **k)


async def run(tool, seen, ctl):
    call = lambda i: function_call("delete_file", {"i": i}, call_id=f"c{i}")
    model = Scripted([[call(1), call(2)], [call(3), call(4)], [assistant_message("done")]])    # two calls, two more, then "done"
    model.seen = seen
    agent = Agent(name="a", model=model, tools=[function_tool(tool)])
    config = RunConfig(tracing_disabled=True, tool_execution=ToolExecutionConfig(max_function_tool_concurrency=1))
    out = await Runner.run(agent, "delete files 1-4", run_config=config)
    return out.final_output
