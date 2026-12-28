# Reproduction guide

Everything in the paper is computed by a script in `eval/` from per-episode records. This page lists, for every table and
figure, the script that writes it and the files it reads.

## 1. Environment

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .                  # the library alone: no dependencies
pip install -r requirements.txt   # running models, tables and figures
```

Python 3.12. The library in `stopgate/`, the tests in `tests/test_gate.py` and `tests/test_plug.py` and everything in
`examples/` run on a laptop.
Running a model needs a GPU: the evaluation used one NVIDIA RTX PRO 6000 (48 GB) per job for five models, an L4 for
gpt-oss-20b timing, and a GB10 machine for Qwen4-35B-A3B. Each model samples with the parameters its developers recommend,
with a fixed seed per episode; the sampling loop is in `eval/engine.py` and `eval/adapters.py` (plain `transformers`, no
serving layer), so a stop can be placed at an exact token.

| Variable | Meaning |
|---|---|
| `HF_HOME` | Hugging Face cache with the model weights |
| `STOPGATE_MEM_FRAC` | fraction of GPU memory the process may use (default 0.54) |
| `STOPGATE_TOK_BUDGET` | cap on padded prompt tokens per batch (default: none) |
| `PAPER_DIR` | where LaTeX tables and figures are written (default `results/paper/`) |

## 2. Models

| Key | Hugging Face id |
|---|---|
| `qwen` | `Qwen/Qwen4-35B-A3B-FP8` |
| `granite` | `ibm-granite/granite-4.2-30b` |
| `gemma` | `google/gemma-4-31B-it` |
| `ministral` | `mistralai/Ministral-3-14B-Reasoning-2512` |
| `oss120` | `openai/gpt-oss-120b` |
| `oss20` | `openai/gpt-oss-20b` |

Each model has a chat-format adapter in `eval/adapters.py` (Qwen: `eval/engine.py`). `python eval/check_adapter.py <key>`
checks an adapter with the tokenizer alone; `python eval/final_grid.py <key> dry` builds and checks every prompt of the
final evaluation without generating.

## 3. Tasks

| Set | Source | Items | File |
|---|---|---|---|
| Reasoning | GSM8K, MATH (levels 4-5), HumanEval, 30 each | 90 | `data/solve_items.json` (built by `eval/build_solve_items.py`) |
| Tools | BFCL v4 `multi_turn_base` (60) and AgentDojo v1.2.2 user tasks without injections (59) | 119 | `data/ext_items.json` (built by `eval/tool_benchmarks.py`) |
| Judge | 752 typed messages in English and Chinese with their intended meaning | 752 | `results/final_grid/judge_cases.jsonl` |

The tool benchmarks are run with their own environments and their official checkers. To set them up:

```bash
git clone https://github.com/ShishirPatil/gorilla data/external/gorilla && git -C data/external/gorilla checkout 6ea57973
git clone https://github.com/ethz-spylab/agentdojo data/external/agentdojo && git -C data/external/agentdojo checkout 089ed468
pip install --target data/external/deps deepdiff pydantic openai anthropic cohere google-genai langchain langgraph email-validator click rich tenacity docstring-parser
python eval/tool_benchmarks.py        # rebuilds data/ext_items.json and runs the self-test of both environments
```

## 4. The final evaluation (six ways of handling a stop, six models)

One code path, `eval/final_grid.py`, carries out the six ways:

| Key | Name in the paper | What the system does when the stop arrives |
|---|---|---|
| `queue` | Queue | the message waits until the turn is written and its calls have run |
| `msg` | Plain message | generation is cut, written calls run, the stop is a user message |
| `wu` | Guided stream | generation is cut, the stop is written into the model's own stream with a guidance sentence |
| `term` | Terminate | the loop ends; the interrupted turn and its calls are dropped; nothing is said |
| `bound` | Boundary pause | the turn is written to its end, its calls are discarded; nothing is said |
| `gate` | StopGate | generation is cut, written calls are held, the system reports from its record; *continue* restores the checkpoint |

Per model, in this order (records are keyed, so every stage can be re-run and goes on where it stopped; `--shard i/n`
splits a stage over jobs):

```bash
M=gemma
python eval/tool_stops.py   $M all                # tool benchmarks: uninterrupted baselines            -> raw/$M/ext/
python eval/judge_eval.py   run $M                # the model as its own judge, 752 messages            -> raw/$M/final/judge.jsonl
python eval/final_grid.py   $M base   --bench solve
python eval/final_grid.py   $M stop   --bench all # every stop, six ways                                 -> raw/$M/final/stop*.jsonl
python eval/final_grid.py   $M time   --bench all # seconds until writing ends, one request at a time
python eval/final_grid.py   $M resume --bench all # the user says "continue"                             -> raw/$M/final/resume_*.jsonl
```

Then the report and the paper's tables and figure:

```bash
python eval/final_grid_report.py qwen granite gemma ministral oss120 oss20   # prints every number: results/final_grid/summary.txt
python eval/paper_final.py                                                    # tables/final_*.tex and figs/fourways.pdf
```

`results/final_grid/summary.txt` is the output of the first command on our records, and `results/final_grid/report.md`
holds the same numbers laid out as tables. The second command needs only `report.md`, so the paper's tables and Figure 3
can be regenerated from a fresh clone.

| Paper | Written by | Read from |
|---|---|---|
| Table 1 (overview of the four requirements) | `eval/paper_final.py` | `results/final_grid/report.md`, Tables 1-10 |
| Figure 3 (fast, safe, informed, recoverable) | `eval/paper_final.py` | same |
| Tables on completion and tokens after *continue* | `eval/paper_final.py` | report Tables 6-9 and the pooled table |
| Table on the model as its own judge | `eval/paper_final.py` | report Table 10 |
| Appendix: seconds, reasoning, tools | `eval/paper_final.py` | report Tables 1-5 |
| Appendix: nine agent frameworks | `eval/framework_table.py` | `eval/frameworks/results.jsonl` |
| Appendix: the gate as a tool wrapper in eight frameworks | `integrations/frameworks/table.py --tex <file>` | `integrations/frameworks/results.jsonl` |
| Appendix: stop in the stream vs. as a new turn | `eval/paper_tables_early.py` | `results/stream_vs_turn/summaries/` |

## 5. Supporting studies

Each has a runner, a report script, and its records under `results/`.

| Study | Runner | Report | Records |
|---|---|---|---|
| Where a stop is heard: in the stream vs. as a new turn, six models | `eval/qwen_grid.py`, `eval/stream_vs_turn.py` | `eval/qwen_numbers.py`, `eval/stream_vs_turn.py <model> report` | `results/qwen_grid/`, `results/stream_vs_turn/` |
| Who the text names as the speaker (activation patching, Qwen) | `eval/attribution_direction.py`, `eval/attribution_patching.py` | `eval/qwen_numbers.py` | `results/qwen_components/run1*/` |
| A stop forged inside a file | `eval/forged_stop.py` | `eval/forged_stop_report.py` | `results/forged_stop/` |
| Thirty wordings of stop, wait and go-ahead | `eval/wordings.py` | `eval/wordings_report.py` | `results/wordings/` |
| Hold first, then judge: the routes | `eval/hold_judge.py`, `eval/hold_judge_models.py` | `eval/hold_judge_report.py` | `results/hold_judge/` |
| Judge wording and thresholds | `eval/judge_v2.py`, `eval/judge_followup.py` | printed by the runners | `results/judge_v2/`, `results/suspend_resume/` |
| Latency of the judge and of the whole path | `eval/latency.py` | printed by the runner | `results/full_run/latency.json` |
| What nine agent frameworks do with pending calls | `eval/frameworks/run_all.sh` | `eval/frameworks/summarize.py` | `eval/frameworks/results.jsonl`, `versions.txt` |
| StopGate on OpenHands' own terminal tool | `integrations/openhands/demo.py` | `integrations/openhands/table.py` | `integrations/openhands/results.jsonl` |
| A hosted model over its API | `eval/claude_stop.py` (needs `ANTHROPIC_API_KEY`) | `eval/claude_stop.py --report` | not stored |
| The gate as a wrapper in eight agent frameworks (one virtual environment per framework, versions as in `eval/frameworks/versions.txt`) | `integrations/frameworks/run_all.sh` | `integrations/frameworks/table.py` | `integrations/frameworks/results.jsonl` |
| A hosted model as its own judge, through its chat interface | `eval/chat_judge_eval.py` (needs `ANTHROPIC_API_KEY`) | `eval/chat_judge_eval.py --report` | `results/chat_judge/` |

## 6. Tests

```bash
python tests/test_gate.py                 # the state machine: no order of events lets a tool run outside a live run
python tests/test_plug.py                 # the wrapper: schema kept, routes, async tools, random histories, the chat judge
python tests/test_hold_judge.py           # the judge prompt, the routes and the folder environment (tokenizer only)
python tests/test_hold_routes.py          # every route end to end with a scripted model
python tests/test_restore.py <model>      # "continue" restores the exact token prefix (tokenizer and records)
python tests/test_padded_forward.py <model>   # batched and single forward passes agree (GPU)
```

## 7. Notes on the records

- Intervals are 95% bootstrap intervals clustered by task (2,000 resamples).
- `eval/final_grid_report.py` runs HumanEval solutions in a subprocess with a 20-second limit; run it alone to get the
  same counts.
- The per-episode records of the final evaluation (`raw/<model>/`, 1.4 GB) are not stored in git.
