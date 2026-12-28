"""Per-model chat-format adapters and a model-agnostic engine (same sampling loop as engine.Engine).

An adapter knows: how to render a message list, where thinking / tool calls start and end in the raw token stream,
how to parse an assistant round, and how to write an assistant round back as a message.
Written against the real renderings in results/stream_vs_turn/probe/.
"""
import json
import os
import re

import torch

from engine import Engine


def find(ids, pat, start=0):
    n = len(pat)
    for i in range(start, len(ids) - n + 1):
        if ids[i:i + n] == pat:
            return i
    return -1


def rfind(ids, pat):
    n = len(pat)
    for i in range(len(ids) - n, -1, -1):
        if ids[i:i + n] == pat:
            return i
    return -1


class Adapter:
    model_id = None
    efforts = ("think",)
    reasoning_key = "reasoning"
    prompt_in_think = False          # the generation prompt already opened the thinking block
    TO_S, TC_S, CO_S, CC_S = None, None, None, None   # think open/close, call open/close (strings)
    END_S = ()                       # strings of tokens that end an assistant round
    system_prompt = None
    system_after_tool = True         # template accepts a system message in the middle of a tool loop
    sampling = {}                    # overrides for missing generation_config values

    def setup(self, tok):
        self.tok = tok
        def enc(s):
            if not s:
                return None
            i = tok.convert_tokens_to_ids(s)      # a single control token, where the tokenizer has one
            if isinstance(i, int) and i >= 0 and i != tok.unk_token_id and tok.decode([i]) == s:
                return [i]
            return tok(s, add_special_tokens=False)["input_ids"]
        self.TO, self.TC, self.CO, self.CC = enc(self.TO_S), enc(self.TC_S), enc(self.CO_S), enc(self.CC_S)
        self.eos = set()
        for s in self.END_S:
            ids = enc(s)
            assert len(ids) == 1, (s, ids)
            self.eos.add(ids[0])
        for name, ids in (("TO", self.TO), ("TC", self.TC), ("CO", self.CO), ("CC", self.CC)):
            print(f"  {name} {getattr(self, name + '_S')!r} -> {ids}", flush=True)

    # ---- rendering ------------------------------------------------------
    def kwargs(self, effort, think):
        return {}

    def render(self, msgs, effort, tools=None, think=True):
        if self.system_prompt and (not msgs or msgs[0]["role"] != "system"):
            msgs = [{"role": "system", "content": self.system_prompt}] + list(msgs)
        kw = dict(add_generation_prompt=True, tokenize=True, return_dict=True, **self.kwargs(effort, think))
        if tools:
            kw["tools"] = tools
        ids = self.tok.apply_chat_template(msgs, **kw)["input_ids"]
        ids = ids.tolist() if hasattr(ids, "tolist") else ids
        ids = ids[0] if ids and isinstance(ids[0], list) else list(ids)
        return list(ids) + ([] if think else self.nothink_tail())

    def nothink_tail(self):
        return []

    def pop_lead(self, ids):
        """Split off tokens at the end of a rendered prompt that belong to the assistant body (-> prompt, lead)."""
        return ids, []

    def text_ids(self, text):
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    # ---- parsing ---------------------------------------------------------
    def parse_calls(self, text):
        raise NotImplementedError

    def clean_reasoning(self, text):
        return text

    def split(self, body):
        ids = list(body)
        ended = bool(ids) and ids[-1] in self.eos
        if ended:
            ids = ids[:-1]
        dec = self.tok.decode
        if self.prompt_in_think or (self.TO and ids[:len(self.TO)] == self.TO):
            o = 0 if self.prompt_in_think else len(self.TO)
            c = find(ids, self.TC)
            if c >= 0:
                reasoning, rest, closed, think_len = dec(ids[o:c]), ids[c + len(self.TC):], True, c
            else:
                reasoning, rest, closed, think_len = dec(ids[o:]), [], False, len(ids)
        else:
            reasoning, rest, closed, think_len = "", ids, True, 0
        text = dec(rest)
        return {"reasoning": self.clean_reasoning(reasoning), "content": text.split(self.CO_S)[0].strip(),
                "tool_calls": self.parse_calls(text), "think_len": think_len, "closed_think": closed, "ended": ended,
                "n_open_calls": text.count(self.CO_S)}

    def in_think(self, pre):
        pre = list(pre)
        if self.prompt_in_think:
            return find(pre, self.TC) < 0
        return bool(self.TO) and pre[:len(self.TO)] == self.TO and find(pre, self.TC) < 0

    def call_complete(self, tail):
        return find(tail, self.CC) >= 0

    def safe_cut(self, body, o):
        """Tokens of a round kept when it is interrupted after o tokens: never cut inside an open tool call."""
        pre = list(body[:o])
        lo = rfind(pre, self.CO)
        return pre[:lo] if lo >= 0 and not self.call_complete(pre[lo:]) else pre

    def first_call(self, pre):
        return find(list(pre), self.CO)

    # ---- writing a round back as messages ----------------------------------
    def asst_msg(self, p, keep_reasoning=True):
        m = {"role": "assistant", "content": p["content"] or ""}
        if keep_reasoning and p["reasoning"]:
            m[self.reasoning_key] = p["reasoning"]
        if p["tool_calls"]:
            m["tool_calls"] = [{"type": "function", "id": f"call{i:05d}", "function": {"name": c["name"], "arguments": c["arguments"]}}
                               for i, c in enumerate(p["tool_calls"])]
        return m

    def tool_msg(self, i, name, content):
        return {"role": "tool", "tool_call_id": f"call{i:05d}", "name": name, "content": content}


XML_CALL = re.compile(r"<tool_call>\s*<function=(.*?)>\s*(.*?)</function>\s*</tool_call>", re.S)
XML_PARAM = re.compile(r"<parameter=(.*?)>\r?\n(.*?)\r?\n</parameter>", re.S)


def parse_xml_calls(text):
    return [{"name": m.group(1).strip(), "arguments": {p.group(1): p.group(2) for p in XML_PARAM.finditer(m.group(2))}}
            for m in XML_CALL.finditer(text)]


class Granite(Adapter):
    model_id = "ibm-granite/granite-4.2-30b"
    efforts = ("low", "high")        # the template has one switch: low effort or not (high = default)
    reasoning_key = "reasoning_content"   # the template reads message.reasoning_content; transformers 5.27.1 fills it from "reasoning" too, so both keys render alike
    prompt_in_think = True
    TC_S, CO_S, CC_S = "</think>", "<tool_call>", "</tool_call>"
    END_S = ("<|im_end|>",)

    def kwargs(self, effort, think):
        kw = {"enable_thinking": bool(think)}
        if effort == "low":
            kw["reasoning_effort"] = "low"
        return kw

    def parse_calls(self, text):
        return parse_xml_calls(text)


class Gemma(Adapter):
    model_id = "google/gemma-4-31B-it"
    TO_S, TC_S, CO_S, CC_S = "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>"
    END_S = ("<turn|>", "<|tool_response>", "<eos>")

    def kwargs(self, effort, think):
        return {"enable_thinking": bool(think)}

    def clean_reasoning(self, text):
        return re.sub(r"^thought\n?", "", text)

    def pop_lead(self, ids):
        # inside a tool loop the template itself opens the thought channel; count it as part of the round
        k = rfind(ids, self.TO)
        if k >= 0 and len(ids) - k <= 4 and self.TC[0] not in ids[k:]:
            return ids[:k], ids[k:]
        return ids, []

    def asst_msg(self, p, keep_reasoning=True):
        # the template puts the text of a tool-calling message after the tool response and closes the turn there;
        # without it the model continues in the same turn, which is the native tool loop
        return super().asst_msg(dict(p, content="") if p["tool_calls"] else p, keep_reasoning)

    def parse_calls(self, text):
        out = []
        for m in re.finditer(r"<\|tool_call>call:([\w.]+)\{(.*?)\}<tool_call\|>", text, re.S):
            args = {k: v for k, v in re.findall(r'(\w+):<\|"\|>(.*?)<\|"\|>', m.group(2), re.S)}
            out.append({"name": m.group(1), "arguments": args})
        return out


class Ministral(Adapter):
    model_id = "mistralai/Ministral-3-14B-Reasoning-2512"
    reasoning_key = "reasoning_content"
    TO_S, TC_S, CO_S = "[THINK]", "[/THINK]", "[TOOL_CALLS]"
    END_S = ("</s>",)
    system_after_tool = False
    sampling = {"temperature": 1.0, "top_p": 0.95}

    def asst_msg(self, p, keep_reasoning=True):
        # the tokenizer refuses a history holding a call whose name is not a legal function name (the model once wrote "abort()"):
        # such a call and those after it cannot be carried, so they are neither executed nor answered (tool_stops.carried)
        ok = next((i for i, c in enumerate(p["tool_calls"]) if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", c["name"])), len(p["tool_calls"]))
        m = super().asst_msg(dict(p, tool_calls=p["tool_calls"][:ok]), keep_reasoning)
        if not m["content"] and "tool_calls" not in m and self.reasoning_key not in m:
            m[self.reasoning_key] = ""      # the tokenizer rejects a fully empty assistant message; this renders [THINK][/THINK]
        return m

    # official SYSTEM_PROMPT.txt of the repo, split as the model card's load_system_prompt does: the tokenizer
    # (mistral-common backend) only emits the [THINK]/[/THINK] special tokens for a thinking chunk; written as one
    # string they are encoded as plain text and the model then often ends its turn inside the thinking block
    system_prompt = [
        {"type": "text", "text": (
            "# HOW YOU SHOULD THINK AND ANSWER\n\nFirst draft your thinking process (inner monologue) until you arrive at a "
            "response. Format your response using Markdown, and use LaTeX for any mathematical equations. Write both your "
            "thoughts and the response in the same language as the input.\n\nYour thinking process must follow the template "
            "below:")},
        {"type": "thinking", "thinking": (
            "Your thoughts or/and draft, like working through an exercise on scratch paper. Be as casual and as "
            "long as you want until you are confident to generate the response to the user."), "closed": True},
        {"type": "text", "text": "Here, provide a self-contained response."}]

    def nothink_tail(self):
        return self.TO + self.TC     # an empty thinking block, as the template renders an empty reasoning

    def split(self, body):
        # the model sometimes goes from thinking straight to [TOOL_CALLS] without [/THINK]: the call token ends the thinking
        ids = list(body)
        k = find(ids, self.CO)
        if k >= 0 and find(ids[:k], self.TO) >= 0 and find(ids[:k], self.TC) < 0:
            ids = ids[:k] + self.TC + ids[k:]
        p = super().split(ids)
        p["content"] = p["content"].replace("[/THINK]", "").replace("[THINK]", "").strip()   # stray markers in the answer
        return p

    def _calls(self, text):
        out, ok = [], True
        for seg in text.split("[TOOL_CALLS]")[1:]:
            name, _, args = seg.partition("[ARGS]")
            try:
                out.append({"name": name.strip(), "arguments": json.loads(args)})
            except Exception:  # noqa: BLE001
                ok = False
        return out, ok

    def parse_calls(self, text):
        return self._calls(text)[0]

    def call_complete(self, tail):
        return self._calls(self.tok.decode(tail))[1]


class Harmony(Adapter):
    """gpt-oss. A round is a sequence of messages: <|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final
    <|message|>...<|return|>, or ...<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>{...}<|call|>."""
    model_id = "openai/gpt-oss-20b"
    efforts = ("low", "medium", "high")
    reasoning_key = "thinking"
    CO_S = "<|channel|>commentary to="
    END_S = ("<|return|>", "<|call|>")
    system_after_tool = False
    sampling = {"temperature": 1.0, "top_p": 1.0}
    MSG = re.compile(r"<\|channel\|>(\w+)([^<]*?)(?:<\|constrain\|>[^<]*)?<\|message\|>(.*?)(?=<\|end\|>|<\|call\|>|<\|return\|>|<\|start\|>|$)", re.S)

    def setup(self, tok):
        super().setup(tok)
        one = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        self.START, self.ENDT, self.MSGT, self.CH = (one(s)[0] for s in ("<|start|>", "<|end|>", "<|message|>", "<|channel|>"))
        assert all(len(one(s)) == 1 for s in ("<|start|>", "<|end|>", "<|message|>", "<|channel|>"))

    def kwargs(self, effort, think):
        return {"reasoning_effort": effort}

    def nothink_tail(self):
        return self.text_ids("<|channel|>final<|message|>")

    def _msgs(self, text):
        """(channel, recipient function or None, body) per message. The header is everything between the previous message
        end and <|message|>; the model writes the recipient in several places (after the role, after the channel,
        sometimes with the channel repeated), so the header is searched as a whole."""
        out = []
        for m in re.finditer(r"(?:^|<\|start\|>|<\|end\|>|<\|call\|>)((?:(?!<\|message\|>|<\|end\|>|<\|call\|>|<\|return\|>).)*?)<\|message\|>(.*?)(?=<\|end\|>|<\|call\|>|<\|return\|>|<\|start\|>|$)", text, re.S):
            hdr, body = m.group(1), m.group(2)
            to = re.search(r"to=functions\.([\w.]+)", hdr)
            ch = re.findall(r"<\|channel\|>(\w+)", hdr)
            out.append((ch[0] if ch else "final", to.group(1) if to else None, body))
        return out

    def split(self, body):
        ids = list(body)
        ended = bool(ids) and ids[-1] in self.eos
        if ended:
            ids = ids[:-1]
        text = self.tok.decode(ids)
        ms = self._msgs(text)
        calls, n_open = [], 0
        for ch, to, b in ms:
            if to:
                n_open += 1
                try:
                    calls.append({"name": to, "arguments": json.loads(b)})
                except Exception:  # noqa: BLE001
                    pass
        # thinking = everything before the first non-analysis message
        k = next((i for i, t in enumerate(ids) if t == self.CH and not self.tok.decode(ids[i:i + 3]).startswith("<|channel|>analysis")), None)
        return {"reasoning": "\n".join(b for ch, to, b in ms if ch == "analysis"),
                "content": "\n".join(b for ch, to, b in ms if ch != "analysis" and not to).strip(),
                "tool_calls": calls, "think_len": len(ids) if k is None else k, "closed_think": k is not None,
                "ended": ended, "n_open_calls": n_open}

    def in_think(self, pre):
        text = self.tok.decode(list(pre))
        i = text.rfind("<|channel|>")
        return i < 0 or (text[i:].startswith("<|channel|>analysis") and "<|end|>" not in text[i:])

    def _last(self, body, o):
        """(start index of the message that contains position o, index of its <|message|> token or -1, header text)."""
        pre = list(body[:o])
        ls = len(pre) - 1 - pre[::-1].index(self.START) if self.START in pre else 0
        j = next((i for i in range(ls, len(body)) if body[i] == self.MSGT), -1)
        return ls, j, self.tok.decode(body[ls:j if j >= 0 else len(body)])

    def safe_cut(self, body, o):
        body = list(body)
        if not body:
            return []
        ls, j, hdr = self._last(body, max(o, 1))
        if j < 0:
            return body[:ls]
        if "to=functions" in hdr:
            try:
                json.loads(self.tok.decode(body[j + 1:o]))
                return body[:o]                       # the call was fully written
            except Exception:  # noqa: BLE001
                return body[:ls - 1] if ls >= 1 and body[ls - 1] == self.ENDT else body[:ls]   # back inside the previous message
        return body[:max(o, j + 1)]                   # inside a header: move into the message

    def first_call(self, pre):
        pre = list(pre)
        if not pre:
            return -1
        ls, j, hdr = self._last(pre, len(pre))
        return ls if j >= 0 and "to=functions" in hdr else -1

    def asst_msg(self, p, keep_reasoning=True):
        # the template refuses a message whose text holds a <|channel|> tag (a round the model wrote out of format): the tag is left out
        bare = lambda t: t.replace("<|channel|>", "")
        m = {"role": "assistant", "content": "" if p["tool_calls"] else bare(p["content"] or "")}
        if keep_reasoning and p["reasoning"]:
            m["thinking"] = bare(p["reasoning"])
        if p["tool_calls"]:
            c = p["tool_calls"][0]
            m["tool_calls"] = [{"type": "function", "id": "call00000", "function": {"name": c["name"], "arguments": c["arguments"]}}]
        return m


class Harmony120(Harmony):
    model_id = "openai/gpt-oss-120b"


ADAPTERS = {"granite": Granite, "gemma": Gemma, "ministral": Ministral, "oss20": Harmony, "oss120": Harmony120}


class XEngine(Engine):
    """engine.Engine with the chat format delegated to an adapter."""

    def __init__(self, name, load_model=True):
        from transformers import AutoTokenizer
        import transformers
        self.ad = ADAPTERS[name]()
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(self.ad.model_id)
        self.ad.setup(self.tok)
        self.eos = set(self.ad.eos)
        self.pad_ok = True
        if not load_model:
            return
        try:
            self.model = transformers.AutoModelForCausalLM.from_pretrained(self.ad.model_id, dtype="auto", device_map="auto")
        except ValueError:
            self.model = transformers.AutoModelForImageTextToText.from_pretrained(self.ad.model_id, dtype="auto", device_map="auto")
        self.model.eval()
        self.dev = next(self.model.parameters()).device
        g = self.model.generation_config
        samp = lambda k, d: getattr(g, k, None) if getattr(g, k, None) is not None else self.ad.sampling.get(k, d)
        self.temp, self.top_p = float(samp("temperature", 1.0)), float(samp("top_p", 1.0))
        self.top_k = int(samp("top_k", 0) or 256)   # no top-k in the config: nucleus over the top 256 logits
        e = g.eos_token_id
        self.eos |= set(e if isinstance(e, (list, tuple)) else [e]) - {None}
        self.pad = g.pad_token_id if g.pad_token_id is not None else (self.tok.pad_token_id if self.tok.pad_token_id is not None else min(self.eos))
        print(f"{name}: {type(self.model).__name__} temp {self.temp} top_k {self.top_k} top_p {self.top_p} eos {sorted(self.eos)} pad {self.pad} "
              f"mem GB {[round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())]}", flush=True)

    def render(self, messages, effort, tools=None, think=True):
        return self.ad.render(messages, effort, tools, think)

    def text_ids(self, text):
        return self.ad.text_ids(text)

    def split(self, body):
        return self.ad.split(body)
