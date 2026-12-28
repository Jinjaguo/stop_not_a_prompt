"""Print, per framework/scenario/config, the saved history and the next request (rep 0)."""
import json, sys, os
def short(m, w=230):
    s = m if isinstance(m, str) else json.dumps(m, ensure_ascii=False)
    return s[:w]
pat = sys.argv[1] if len(sys.argv) > 1 else ""
for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl")):
    r = json.loads(l)
    if r["rep"] or pat not in f"{r['framework']} {r['scenario']} {r['tool']} {r['config']}": continue
    print(f"=== {r['framework']} {r['scenario']} {r['tool']} {r['config']} | started {r['started_before']}+{r['started_after']} landed {r['landed_before']}+{r['landed_after']}")
    for k in ("run_error", "next_error", "pending_next", "reran_on_next_turn"):
        if r.get(k): print("  ", k, short(r[k], 400))
    for k in ("history", "to_input_list", "next_request"):
        v = r.get(k)
        if v is None: print("  ", k, None); continue
        print("  ", k)
        for m in (v if isinstance(v, list) else [v]): print("      -", short(m))
