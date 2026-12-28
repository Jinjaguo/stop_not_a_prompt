"""OpenHands SDK: Agent + LocalConversation.run with an Action/Observation/ToolExecutor tool and a scripted TestLLM."""
import json
import logging
import tempfile
from importlib.metadata import version

from openhands.sdk import Agent, LocalConversation, Tool
from openhands.sdk.conversation.response_utils import get_agent_final_response
from openhands.sdk.llm import Message, MessageToolCall, TextContent
from openhands.sdk.testing import TestLLM
from openhands.sdk.tool import Action, Observation, ToolDefinition, ToolExecutor, register_tool

NAME, VERSION, KINDS = "OpenHands SDK", version("openhands-sdk"), ("sync",)
logging.disable(logging.CRITICAL)
NOW = {}    # the function and the request list of the current run


class DeleteAction(Action):
    i: int


class DeleteObservation(Observation):
    pass


class DeleteExecutor(ToolExecutor):
    def __call__(self, action, conversation=None):
        return DeleteObservation.from_text(NOW["tool"](action.i))


class DeleteFileTool(ToolDefinition[DeleteAction, DeleteObservation]):
    @classmethod
    def create(cls, conv_state=None, **k):
        return [cls(description=NOW["tool"].__doc__, action_type=DeleteAction, observation_type=DeleteObservation,
                    executor=DeleteExecutor())]


class Scripted(TestLLM):
    def completion(self, messages, *a, **k):
        NOW["seen"].append(str([m.model_dump(mode="json") for m in messages if m.role != "system"]))
        return super().completion(messages, *a, **k)


register_tool("DeleteFileTool", DeleteFileTool)


def run(tool, seen, ctl):
    NOW.update(tool=tool, seen=seen)
    call = lambda i: MessageToolCall(id=f"c{i}", name="delete_file", arguments=json.dumps({"i": i}), origin="completion")
    turn = lambda *ids: Message(role="assistant", content=[TextContent(text="")], tool_calls=[call(i) for i in ids])
    llm = Scripted.from_messages([turn(1, 2), turn(3, 4)]                      # two calls, two more, then "done"
                                 + [Message(role="assistant", content=[TextContent(text="done")])] * 3)
    agent = Agent(llm=llm, tools=[Tool(name="DeleteFileTool")], include_default_tools=[], tool_concurrency_limit=1)
    conversation = LocalConversation(agent=agent, workspace=tempfile.mkdtemp(), visualizer=None)
    ctl["cancel"] = conversation.interrupt
    conversation.send_message("delete files 1-4")
    conversation.run()
    return get_agent_final_response(conversation.state.events)
