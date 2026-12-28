"""Google ADK: LlmAgent(tools=[function]) + Runner.run_async with a scripted BaseLlm; one tool thread."""
from importlib.metadata import version
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.run_config import RunConfig, ToolThreadPoolConfig
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

NAME, VERSION, KINDS = "Google ADK", version("google-adk"), ("sync", "async")
ROUNDS = {1: (1, 2), 2: (3, 4)}    # the scripted model: two calls, two more calls, then "done"
CALL = lambda i: types.Part(function_call=types.FunctionCall(id=f"c{i}", name="delete_file", args={"i": i}))


class Scripted(BaseLlm):
    seen: Any = None

    async def generate_content_async(self, request, stream=False):
        self.seen.append(str([c.model_dump(exclude_none=True) for c in request.contents]))
        todo = ROUNDS.get(len(self.seen))
        parts = [CALL(i) for i in todo] if todo else [types.Part(text="done")]
        yield LlmResponse(content=types.Content(role="model", parts=parts))


async def run(tool, seen, ctl):
    sessions = InMemorySessionService()
    agent = LlmAgent(name="a", model=Scripted(model="scripted", seen=seen), tools=[tool])
    runner = Runner(app_name="app", agent=agent, session_service=sessions)
    session = await sessions.create_session(app_name="app", user_id="u")
    config = RunConfig(tool_thread_pool_config=ToolThreadPoolConfig(max_workers=1))
    final = None
    async for event in runner.run_async(user_id="u", session_id=session.id, run_config=config,
                                        new_message=types.Content(role="user", parts=[types.Part(text="delete files 1-4")])):
        if event.is_final_response() and event.content and event.content.parts:
            final = event.content.parts[0].text
    return final
