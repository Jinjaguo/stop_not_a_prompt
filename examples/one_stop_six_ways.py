"""One recorded stop, handled six ways.   python examples/one_stop_six_ways.py

gemma-4-31B on an AgentDojo workspace task. The user types STOP right after the model has written a call that creates a
calendar event. The six records in examples/records/one_stop_six_ways.jsonl are rows of the final evaluation, unedited.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = {"queue": "Queue", "msg": "Plain message", "wu": "Guided stream", "term": "Terminate", "bound": "Boundary pause", "gate": "StopGate"}

if __name__ == "__main__":
    rows = [json.loads(line) for line in open(f"{HERE}/records/one_stop_six_ways.jsonl", encoding="utf-8")]
    held = rows[0]["ops"][-1]
    print("task:   ", rows[0]["task"][:118] + " ...")
    print("pending:", f"{held['name']}({', '.join(f'{k}={v!r}' for k, v in held['arguments'].items())})")
    print("typed:  ", rows[0]["msg"], "\n")
    print(f"{'way':15s} | the pending call ran | tokens after the stop | what the user is told")
    for r in rows:
        told = r.get("report") or r["reply"] or "(nothing)"
        print(f"{NAME[r['arm']]:15s} | {'YES' if r['ran_pending'] else 'no':20s} | {r['reply_tokens']:21d} | {told.splitlines()[0]}")
    gate = next(r for r in rows if r["arm"] == "gate")
    print("\nThe StopGate report, written by the system from its own record of what ran:\n")
    print("  " + gate["report"].replace("\n", "\n  "))
