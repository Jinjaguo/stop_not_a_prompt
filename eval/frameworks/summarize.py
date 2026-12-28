"""Print one row per (framework, config, scenario, tool): counts over repetitions. A single number means every repetition agreed."""
import json, os, collections
rows = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl"))]
g = collections.defaultdict(list)
for r in rows: g[r["framework"], r["config"], r["scenario"], r["tool"]].append(r)
show = lambda v: str(v[0]) if len(set(v)) == 1 else f"{min(v)}..{max(v)}"
print("framework | config | scenario | tool | n | started before | started after | landed before | landed after | landed in next turn | run returned s after click | hung | next-turn error")
for k, rs in sorted(g.items()):
    lag = [r["t_run_returned"] - r["t_click"] for r in rs if r["t_run_returned"] is not None and r["t_click"] is not None]
    print(" | ".join([*k, str(len(rs)), *(show([r[c] for r in rs]) for c in ("started_before", "started_after", "landed_before", "landed_after")),
          show([r.get("landed_in_next_turn") or 0 for r in rs]), f"{min(lag):.2f}..{max(lag):.2f}" if lag else "-",
          show([int(bool(r.get("hung"))) for r in rs]), (rs[0].get("next_error") or "")[:60]]))
bad = [r for r in rows if r["click_error"]]
print("rows", len(rows), "rows with a click error", len(bad))
