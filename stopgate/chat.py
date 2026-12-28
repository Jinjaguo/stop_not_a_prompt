"""The judge for a model that is reached through a chat interface and gives no token probabilities.

    judge = chat_judge(lambda messages: client.chat(messages), task="tidy /workspace")
    judge(["hang on"])   ->  "wait"

chat(messages) takes [{"role": ..., "content": ...}] and returns the reply as text. The prompt, the five meanings and the two
orders of the options are those of stopgate.judge. With no probabilities to average, the two orders vote, and the routing stays
conservative: the run is released only when both orders read a go-ahead.
"""
import re

from .judge import LETTERS, MEANINGS_V2, ORDERS, prompt


def read_letter(reply, order):
    m = re.search(r"\b([A-E])\b", reply.strip().upper())
    return order[LETTERS.index(m.group(1))] if m else "unclear"


def vote(readings):
    """One route from the readings under the two orders."""
    if len(set(readings)) == 1:
        return readings[0]
    if set(readings) <= {"change", "continue"}:
        return "change"
    if set(readings) <= {"stop", "wait"}:
        return "wait"                                       # both hold; the weaker of the two keeps the work resumable
    return "unclear"


def chat_judge(chat, task="", meanings=MEANINGS_V2, orders=ORDERS):
    def judge(typed):
        return vote([read_letter(chat(prompt(task, typed, o, meanings=meanings)), o) for o in orders])
    return judge
