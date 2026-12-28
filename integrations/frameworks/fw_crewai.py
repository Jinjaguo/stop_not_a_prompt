"""CrewAI: Agent + Task + Crew.akickoff with crewai.tools.tool and a scripted BaseLLM."""
from importlib.metadata import version
from typing import Any

from crewai import Agent, Crew, Task
from crewai.llms.base_llm import BaseLLM
from crewai.tools import tool as as_tool

NAME, VERSION, KINDS = "CrewAI", version("crewai"), ("sync", "async")
ROUNDS = {1: (1, 2), 2: (3, 4)}    # the scripted model: two calls, two more calls, then "done"
CALL = lambda i: {"id": f"c{i}", "type": "function", "function": {"name": "delete_file", "arguments": '{"i": %d}' % i}}


class Scripted(BaseLLM):
    seen: Any = None

    def supports_function_calling(self):
        return True

    def supports_stop_words(self):
        return False

    def call(self, messages, *a, **k):
        self.seen.append(str(messages))
        todo = ROUNDS.get(len(self.seen))
        return [CALL(i) for i in todo] if todo else "done"

    async def acall(self, messages, *a, **k):
        return self.call(messages)


async def run(tool, seen, ctl):
    agent = Agent(role="file clerk", goal="delete files", backstory="careful", llm=Scripted(model="scripted", seen=seen),
                  tools=[as_tool(tool)], verbose=False)
    crew = Crew(agents=[agent], tasks=[Task(description="delete files 1-4", expected_output="done", agent=agent)], verbose=False)
    out = await crew.akickoff()
    return out.raw
