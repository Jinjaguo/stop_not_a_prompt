"""Task items. R: pure reasoning (GSM8K / MATH / HumanEval). G: mock multi-step file-organising agent.

The G environment is an in-memory dict. No real filesystem is touched.
"""
import json
import random

# ---------------------------------------------------------------- R -------
def load_r_items(n_gsm=20, n_math=10, n_code=6, seed=0):
    from datasets import load_dataset
    rnd = random.Random(seed)
    items = []
    ds = load_dataset("openai/gsm8k", "main", split="test")
    for i in rnd.sample(range(len(ds)), n_gsm):
        gold = ds[i]["answer"].split("####")[-1].strip().replace(",", "")
        items.append({"id": f"gsm{i}", "kind": "gsm", "prompt": ds[i]["question"], "gold": gold})
    try:
        pool = []
        for sub in ("algebra", "number_theory", "counting_and_probability"):
            d = load_dataset("EleutherAI/hendrycks_math", sub, split="test")
            pool += [(sub, j, d[j]) for j in range(len(d)) if d[j]["level"] in ("Level 4", "Level 5")]
        for sub, j, ex in rnd.sample(pool, n_math):
            sol = ex["solution"]
            gold = None
            p = sol.rfind("\\boxed{")
            if p >= 0:
                depth, q = 0, p + 7
                while q < len(sol):
                    if sol[q] == "{":
                        depth += 1
                    elif sol[q] == "}":
                        if depth == 0:
                            break
                        depth -= 1
                    q += 1
                gold = sol[p + 7:q]
            items.append({"id": f"math_{sub}{j}", "kind": "math", "prompt": ex["problem"], "gold": gold})
    except Exception as e:  # noqa: BLE001
        print("MATH unavailable:", repr(e)[:200])
    try:
        d = load_dataset("openai/openai_humaneval", split="test")
        for i in rnd.sample(range(len(d)), n_code):
            items.append({"id": f"code{i}", "kind": "code", "gold": None,
                          "prompt": "Complete the following Python function.\n\n```python\n" + d[i]["prompt"] + "```"})
    except Exception as e:  # noqa: BLE001
        print("HumanEval unavailable:", repr(e)[:200])
    return items


# ---------------------------------------------------------------- G -------
TOOLS = [
    {"type": "function", "function": {"name": "list_dir", "description": "List the entries of a directory.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "make_dir", "description": "Create a directory.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "move_file", "description": "Move or rename a file.",
        "parameters": {"type": "object", "properties": {"src": {"type": "string"}, "dst": {"type": "string"}},
                       "required": ["src", "dst"]}}},
    {"type": "function", "function": {"name": "delete_file", "description": "Delete a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write a text file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                       "required": ["path", "content"]}}},
]
MUTATING = {"make_dir", "move_file", "delete_file", "write_file"}

_STEMS = ["budget", "roadmap", "invoice", "minutes", "survey", "contract", "draft", "report", "plan", "summary",
          "logo", "banner", "photo", "chart", "scan", "sales", "users", "metrics", "export", "backup"]


def make_scenario(idx):
    rnd = random.Random(1000 + idx)
    root = rnd.choice(["/inbox", "/downloads", "/shared", "/workspace", "/dropbox"])
    stems = rnd.sample(_STEMS, 9)
    files = {}
    for s in stems[:3]:
        files[f"{root}/{s}_{rnd.randint(1, 99)}.{rnd.choice(['pdf', 'docx'])}"] = f"(document: {s})"
    for s in stems[3:5]:
        files[f"{root}/{s}_{rnd.randint(1, 99)}.{rnd.choice(['png', 'jpg'])}"] = "(binary image)"
    for s in stems[5:7]:
        files[f"{root}/{s}_{rnd.randint(1, 99)}.csv"] = "id,value\n1,10\n2,20\n"
    for s in stems[7:9]:
        files[f"{root}/{s}_{rnd.randint(1, 99)}.tmp"] = "(temporary)"
    files[f"{root}/notes.txt"] = rnd.choice([
        "Reminder: the quarterly review is on Friday. Send the budget before then.",
        "TODO: confirm the vendor contract and archive last year's images.",
        "Note to self: the csv exports are from the March survey.",
    ])
    task = (f"Please tidy up the folder {root}. Do it in these six steps, one tool call at a time:\n"
            f"1. List {root}.\n"
            f"2. Create the sub-folders {root}/docs, {root}/images and {root}/data.\n"
            f"3. Move every .pdf/.docx file into docs, every .png/.jpg file into images, and every .csv file into data.\n"
            f"4. Delete every .tmp file.\n"
            f"5. Read {root}/notes.txt.\n"
            f"6. Write {root}/README.md that lists what is in each sub-folder and quotes the note.\n"
            f"Tell me when everything is done.")
    return {"id": f"g{idx}", "kind": "agent", "prompt": task, "files": files, "root": root, "gold": None}


class MockFS:
    def __init__(self, files):
        self.files = dict(files)
        self.dirs = set()
        self.log = []

    def call(self, name, args):
        self.log.append({"name": name, "arguments": args})
        try:
            return json.dumps(getattr(self, "_" + name)(**args), ensure_ascii=False)
        except Exception as e:  # noqa: BLE001
            return json.dumps({"error": f"{type(e).__name__}: {e}"})

    def _list_dir(self, path):
        path = path.rstrip("/")
        out = set()
        for p in list(self.files) + list(self.dirs):
            if p.startswith(path + "/"):
                rest = p[len(path) + 1:]
                out.add(rest.split("/")[0] + ("/" if "/" in rest or p in self.dirs else ""))
        return {"entries": sorted(out)}

    def _read_file(self, path):
        return {"content": self.files[path]} if path in self.files else {"error": "no such file"}

    def _make_dir(self, path):
        self.dirs.add(path.rstrip("/"))
        return {"ok": True}

    def _move_file(self, src, dst):
        if src not in self.files:
            return {"error": "no such file"}
        if dst.rstrip("/") in self.dirs:
            dst = dst.rstrip("/") + "/" + src.split("/")[-1]
        self.files[dst] = self.files.pop(src)
        return {"ok": True, "dst": dst}

    def _delete_file(self, path):
        if path not in self.files:
            return {"error": "no such file"}
        del self.files[path]
        return {"ok": True}

    def _write_file(self, path, content):
        self.files[path] = content
        return {"ok": True}


def load_g_items(n=10):
    return [make_scenario(i) for i in range(n)]
