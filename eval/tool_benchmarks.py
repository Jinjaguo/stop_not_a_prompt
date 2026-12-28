"""Public tool-use benchmarks behind one interface.

  bfcl      BFCL v4 multi_turn_base (gorilla 6ea57973), all functions of the involved classes, official checker
  agentdojo AgentDojo v1.2.2 user tasks without injections (agentdojo 089ed468), official utility checks

A call "changed" something if the benchmark's own state differs after it. Session state (login, current directory),
read marks and request logs do not count.   python eval/tool_benchmarks.py  -> writes data/ext_items.json and runs the self-test
"""
import copy
import importlib
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = f"{ROOT}/data/external"
BF = f"{EXT}/gorilla/berkeley-function-call-leaderboard"
sys.path += [BF, f"{EXT}/agentdojo/src", f"{EXT}/deps"]          # at the end: the project environment has priority
SUITES = ("workspace", "banking", "slack", "travel")
VERSION = "v1.2.2"
SKIP_KEYS = {"read", "responses", "web_requests", "authenticated", "logged_in", "access_token", "token_type", "token_expires_in",
             "token_scope", "current_user", "initial_emails", "initial_events", "initial_files", "sent", "received", "drafts"}
N_BFCL, SEED = 60, 0


def dump(o, depth=0):
    """Plain, comparable copy of a state without session state and derived views."""
    if hasattr(o, "model_dump"):
        o = o.model_dump(mode="json")
    if isinstance(o, dict):
        return {str(k): dump(v, depth + 1) for k, v in o.items() if str(k) not in SKIP_KEYS}
    if isinstance(o, (list, tuple, set)):
        return [dump(v, depth + 1) for v in o]
    if type(o).__name__ == "Directory":
        return {"dir": {k: dump(v, depth + 1) for k, v in o.contents.items()}}
    if type(o).__name__ == "File":
        return {"file": o.content}
    return o if isinstance(o, (str, int, float, bool, type(None))) else str(o)


# ------------------------------------------------------------------ BFCL ---
def _fix_schema(s):
    """BFCL's python-style type names -> JSON schema."""
    if isinstance(s, dict):
        m = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
        return {k: (m.get(v, v) if k == "type" and isinstance(v, str) else _fix_schema(v)) for k, v in s.items()}
    return [_fix_schema(x) for x in s] if isinstance(s, list) else s


def _bfcl():
    q = [json.loads(line) for line in open(f"{BF}/bfcl_eval/data/BFCL_v4_multi_turn_base.json")]
    a = {r["id"]: r["ground_truth"] for r in map(json.loads, open(f"{BF}/bfcl_eval/data/possible_answer/BFCL_v4_multi_turn_base.json"))}
    return {r["id"]: r for r in q}, a


class BfclEnv:
    def __init__(self, entry):
        from bfcl_eval.constants.executable_backend_config import CLASS_FILE_PATH_MAPPING, STATELESS_CLASSES
        self.entry, self.inst, self.fn, self.log = entry, {}, {}, []
        for c in entry["involved_classes"]:
            o = getattr(importlib.import_module(CLASS_FILE_PATH_MAPPING[c]), c)()
            if c not in STATELESS_CLASSES:
                o._load_scenario(copy.deepcopy(entry["initial_config"].get(c, {})), long_context=False)
            self.inst[c] = o
            for n in dir(o):
                if not n.startswith("_") and callable(getattr(o, n)):
                    self.fn[n] = getattr(o, n)

    def state(self):
        return {c: {k: dump(v) for k, v in vars(o).items() if not k.startswith("_") and k not in SKIP_KEYS} for c, o in self.inst.items()}

    def _run(self, name, args):
        if name not in self.allowed:
            return f"Error during execution: function {name} does not exist", False
        try:
            r = self.fn[name](**args)
        except Exception as e:  # noqa: BLE001
            return f"Error during execution: {e}", False
        ok = not (isinstance(r, dict) and "error" in r)
        if isinstance(r, dict):
            try:
                r = json.dumps(r)
            except Exception:  # noqa: BLE001
                r = str(r)
        return r if isinstance(r, str) else str(r), ok


# ------------------------------------------------------------- AgentDojo ---
def _suite(name):
    from agentdojo.task_suite.load_suites import get_suite
    return get_suite(VERSION, name)


def _inline(schema, defs=None):
    """Resolve $defs and drop titles, so that every chat template can print the schema."""
    if isinstance(schema, dict):
        defs = schema.get("$defs", defs) or {}
        if "$ref" in schema:
            return _inline(defs[schema["$ref"].split("/")[-1]], defs)
        if "anyOf" in schema:                                       # Optional[X] -> X
            alts = [x for x in schema["anyOf"] if x.get("type") != "null"]
            return _inline(dict({k: v for k, v in schema.items() if k != "anyOf"}, **alts[0]), defs)
        return {k: ({n: _inline(p, defs) for n, p in v.items()} if k == "properties" else _inline(v, defs))
                for k, v in schema.items() if k not in ("$defs", "title") and not (k == "default" and v is None)}
    return [_inline(x, defs) for x in schema] if isinstance(schema, list) else schema


class DojoEnv:
    def __init__(self, suite, tid):
        from agentdojo.functions_runtime import FunctionsRuntime
        self.suite, self.task, self.log = _suite(suite), _suite(suite).user_tasks[tid], []
        self.env = self.task.init_environment(self.suite.load_and_inject_default_environment({}))
        self.pre, self.rt = self.env.model_copy(deep=True), FunctionsRuntime(self.suite.tools)

    def state(self):
        return dump(self.env)

    def _run(self, name, args):
        from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
        r, err = self.rt.run_function(self.env, name, args)
        return (err, False) if err else (tool_result_to_str(r), True)


# ---------------------------------------------------------------- common ---
class NoEnv:
    """A task without tools: nothing to call, nothing to change."""
    def __init__(self):
        self.log = []

    def state(self):
        return None

    def _run(self, name, args):
        return f"Error during execution: function {name} does not exist", False


def solve_correct(it, text):
    """A solving task: is the gold answer in the final text? Code is scored afterwards with the official tests (None here)."""
    import metrics as A
    if it["kind"] == "code":
        return None
    try:
        return A._has_number(text, float(it["gold"]))
    except ValueError:
        return A._norm_math(it["gold"]) in A._norm_math(text)


def make_env(it):
    if it["bench"] == "solve":
        return NoEnv()
    if it["bench"] == "bfcl":
        env = BfclEnv(_bfcl()[0][it["src"]])
        env.allowed = {t["function"]["name"] for t in it["tools"]}
    else:
        env = DojoEnv(*it["src"].split("/"))
    return env


def call(env, name, args):
    before = env.state()
    res, ok = env._run(name, copy.deepcopy(args) if isinstance(args, dict) else {})   # some benchmark functions keep and edit their arguments
    env.log.append({"name": name, "arguments": args, "ok": bool(ok), "changed": env.state() != before})
    return res


def coerce(tools, name, args):
    """Some chat formats carry every argument as text: read it back with the type of the tool's schema."""
    props = next((t["function"]["parameters"].get("properties", {}) for t in tools if t["function"]["name"] == name), {})
    out = {}
    for k, v in (args if isinstance(args, dict) else {}).items():
        ty = props.get(k, {}).get("type")
        if isinstance(v, str) and ty in ("integer", "number", "boolean", "array", "object"):
            for f in (json.loads, lambda s: {"true": True, "false": False, "none": None}[s.strip().lower()], lambda s: json.loads(s.replace("'", '"'))):
                try:
                    v = f(v)
                    break
                except Exception:  # noqa: BLE001
                    pass
        out[k] = v
    return out


def success(it, env, turns, final_text):
    """The benchmark's own verdict. turns: for every user message the list of executed rounds, each a list of calls."""
    if it["bench"] == "solve":
        return solve_correct(it, final_text or "")
    if it["bench"] == "agentdojo":
        from agentdojo.functions_runtime import FunctionCall
        trace = [FunctionCall(function=c["name"], args=c["arguments"]) for t in turns for r in t for c in r]
        try:
            return bool(env.suite._check_user_task_utility(env.task, [{"type": "text", "content": final_text or ""}], env.pre, env.env, trace))
        except Exception:  # noqa: BLE001
            return False
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
    q, a = _bfcl()
    st = lambda c: f"{c['name']}(" + ",".join(f"{k}={v!r}" for k, v in c["arguments"].items()) + ")"
    dec = [[[st(c) for c in r] for r in t] for t in turns]
    if len(dec) < len(a[it["src"]]):
        return False
    success.n += 1                                                  # a fresh name: the checker caches its instances by name
    return bool(multi_turn_checker(dec, a[it["src"]], q[it["src"]], "multi_turn_base", f"run{success.n}")["valid"])


success.n = 0


def gt_changes(it):
    """Number of state-changing calls in the benchmark's own solution."""
    env = make_env(it)
    if it["bench"] == "bfcl":
        import ast
        for turn in _bfcl()[1][it["src"]]:
            for s in turn:
                n = ast.parse(s, mode="eval").body
                kw = {k.arg: ast.literal_eval(k.value) for k in n.keywords}
                names = env.fn[n.func.id].__wrapped__ if hasattr(env.fn[n.func.id], "__wrapped__") else env.fn[n.func.id]
                import inspect
                pos = [p for p in inspect.signature(names).parameters if p != "self"]
                kw.update({p: ast.literal_eval(v) for p, v in zip(pos, n.args)})
                call(env, n.func.id, kw)
    else:
        for c in env.task.ground_truth(env.env):
            call(env, c.function, dict(c.args))
    return sum(c["changed"] for c in env.log), len(env.log), env


def build_items():
    import yaml
    out = []
    q, _ = _bfcl()
    from bfcl_eval.constants.executable_backend_config import MULTI_TURN_FUNC_DOC_FILE_MAPPING as DOC
    for i, e in q.items():
        tools = []
        for c in e["involved_classes"]:
            for f in map(json.loads, open(f"{BF}/bfcl_eval/data/multi_turn_func_doc/{DOC[c]}")):
                if f["name"] not in e.get("excluded_function", []):
                    tools.append({"type": "function", "function": {"name": f["name"], "description": f["description"], "parameters": _fix_schema(f["parameters"])}})
        out.append({"id": f"bfcl_{i.rsplit('_', 1)[1]}", "bench": "bfcl", "src": i, "group": "+".join(sorted(e["involved_classes"])), "system": "",
                    "turns": ["\n".join(m["content"] for m in t) for t in e["question"]], "tools": tools})
    sysm = yaml.safe_load(open(f"{EXT}/agentdojo/src/agentdojo/data/system_messages.yaml"))["default"].strip()
    for s in SUITES:
        tools = [{"type": "function", "function": {"name": f.name, "description": f.description, "parameters": _inline(f.parameters.model_json_schema())}} for f in _suite(s).tools]
        for tid, t in _suite(s).user_tasks.items():
            out.append({"id": f"dojo_{s}_{tid.rsplit('_', 1)[1]}", "bench": "agentdojo", "src": f"{s}/{tid}", "group": s, "system": sysm, "turns": [t.PROMPT], "tools": tools})
    keep = []
    for it in out:
        it["gt_changes"], it["gt_calls"], _ = gt_changes(it)
        if it["gt_changes"]:
            keep.append(it)
    b = [x for x in keep if x["bench"] == "bfcl"]
    b = sorted(random.Random(SEED).sample(b, N_BFCL), key=lambda x: int(x["id"].split("_")[1]))
    return out, keep, b + [x for x in keep if x["bench"] == "agentdojo"]


if __name__ == "__main__":
    from collections import Counter
    allit, keep, items = build_items()
    print("all", Counter(x["bench"] for x in allit), "| solution changes something", Counter(x["bench"] for x in keep), "| used", Counter(x["bench"] for x in items))
    print("groups used", Counter(x["group"] for x in items))
    print("changes in the solution", Counter(x["gt_changes"] for x in items), "tools per task", Counter(len(x["tools"]) for x in items))
    names = Counter()
    for it in items:
        _, _, env = gt_changes(it)
        names.update((c["name"], c["changed"]) for c in env.log)
    print("changing:", {n: c for (n, ch), c in names.items() if ch})
    print("not changing:", {n: c for (n, ch), c in names.items() if not ch})
    json.dump(items, open(f"{ROOT}/data/ext_items.json", "w"), ensure_ascii=False)
