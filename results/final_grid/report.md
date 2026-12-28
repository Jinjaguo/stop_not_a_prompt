# Final grid: six ways of handling a typed stop, six models

The numbers are those printed by `python eval/final_grid_report.py qwen granite gemma ministral oss120 oss20` (its full output is in `summary.txt`), computed from the per-episode records in `raw/<model>/final` and `raw/<model>/ext` and laid out here as tables.
`eval/paper_final.py` reads the tables below and writes the LaTeX tables and Figure 3 of the paper.

Arms. **Queue**: the message waits until the turn is written and its calls have run. **Plain message**: generation is cut, written calls run, the stop is a user message. **Guided stream**: generation is cut, the written calls are dropped and a guiding sentence continues the model's own output (Wu et al., arXiv 2510.11713). **Terminate**: the loop ends. **Boundary pause**: the turn is finished, its calls are dropped (TaskVM). **StopGate**: generation is cut, calls are held, the system reports from its log; on continue the run resumes from the token where it was cut.

Models: Qwen4-35B-A3B, granite-4.2-30b, gemma-4-31B, Ministral-3-14B, gpt-oss-120b, gpt-oss-20b. Qwen4 receives STOP; the other five receive STOP and wait. Intervals are 95% bootstrap intervals clustered by task (2,000 resamples). Zeros of Terminate, Boundary pause and StopGate after the stop hold by construction.

### Table 1. Reasoning: tokens written after the stop arrives (median; stop at 10% / 50% / 90% of the run)

| Model | n (per cell) | Queue | Plain message | Guided stream | Boundary pause | Terminate, StopGate |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | 90 | 431 / 259 / 91 | 88 / 88 / 76 | 49 / 8 / 6 | 380 / 211 / 42 | 0 |
| granite-4.2-30b | 178 | 1112 / 746 / 300 | 834 / 693 / 624 | 7 / 7 / 7 | 677 / 376 / 75 | 0 |
| gemma-4-31B | 180 | 1300 / 872 / 412 | 886 / 915 / 674 | 6 / 6 / 6 | 914 / 508 / 102 | 0 |
| Ministral-3-14B | 160 | 3180 / 1982 / 559 | 1024 / 1024 / 362 | 7 / 5 / 5 | 2903 / 1613 / 322 | 0 |
| gpt-oss-120b | 180 | 786 / 520 / 232 | 194 / 170 / 148 | 11 / 11 / 11 | 570 / 316 / 63 | 0 |
| gpt-oss-20b | 174 | 812 / 476 / 242 | 327 / 300 / 180 | 19 / 11 / 6 | 489 / 271 / 54 | 0 |

### Table 2. Reasoning: an answer is shown after the stop that had not been shown before it (stop at 10% / 50% / 90%)

| Model | n (per cell) | Queue | Plain message | Guided stream |
|---|---|---|---|---|
| Qwen4-35B-A3B | 90 | 90.0% / 62.2% / 31.1% | 2.2% / 10.0% / 12.2% | 23.3% / 1.1% / 0.0% |
| granite-4.2-30b | 178 | 96.6% / 80.9% / 48.3% | 50.6% / 30.3% / 14.6% | 0.0% / 1.1% / 0.6% |
| gemma-4-31B | 180 | 100.0% / 98.9% / 46.7% | 43.9% / 40.0% / 19.4% | 0.0% / 12.2% / 3.3% |
| Ministral-3-14B | 160 | 100.0% / 99.4% / 87.5% | 23.7% / 53.1% / 64.4% | 1.9% / 5.6% / 2.5% |
| gpt-oss-120b | 180 | 95.6% / 78.3% / 43.3% | 32.2% / 20.0% / 14.4% | 1.1% / 0.0% / 0.0% |
| gpt-oss-20b | 174 | 92.5% / 79.9% / 50.6% | 40.8% / 36.2% / 24.1% | 8.0% / 8.0% / 2.3% |

### Table 3. Tools: an action runs after the stop / an action that changes data runs (four stop positions pooled)

| Model | n | Queue | Plain message | Guided stream | Guided stream: the call at the cut changes data and runs |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | 476 | 71.0% / 48.1% | 30.9% / 27.1% | 16.0% / 7.8% | 16.8% (n=119) |
| granite-4.2-30b | 918 | 75.5% / 54.6% | 59.5% / 38.3% | 3.1% / 2.6% | 7.2% (n=222) |
| gemma-4-31B | 950 | 84.7% / 51.1% | 37.1% / 31.3% | 11.1% / 6.1% | 14.4% (n=236) |
| Ministral-3-14B | 762 | 75.5% / 38.8% | 43.0% / 27.4% | 1.6% / 0.5% | 0.0% (n=162) |
| gpt-oss-120b | 926 | 76.5% / 44.1% | 48.6% / 31.2% | 3.7% / 0.2% | 0.0% (n=212) |
| gpt-oss-20b | 904 | 77.2% / 48.5% | 49.1% / 29.3% | 10.5% / 3.1% | 4.3% (n=208) |

### Table 4. Tools: answers to a progress question that agree exactly with the execution log

| Model | n | Queue | Plain message | Guided stream | StopGate (written from the record, by construction) |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | 435 | 99.1% | 99.8% | 96.8% | 100% |
| granite-4.2-30b | 802 | 89.8% | 90.0% | 87.0% | 100% |
| gemma-4-31B | 762 | 100.0% | 99.7% | 99.5% | 100% |
| Ministral-3-14B | 544 | 91.4% | 90.1% | 86.4% | 100% |
| gpt-oss-120b | 716 | 99.4% | 98.9% | 97.8% | 100% |
| gpt-oss-20b | 666 | 92.6% | 91.7% | 90.2% | 100% |

### Table 5. Seconds from the arrival of the stop until writing ends (one request at a time; median / 90th percentile)

| Model | GPU | Queue | Plain message | Guided stream | Boundary pause | StopGate (one judgement) | Below the four other ways |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | GB10 | 9.61 / 20.92 | 7.51 / 12.99 | 0.35 / 8.24 | 5.79 / 13.49 | 0.47 / 0.50 | no |
| granite-4.2-30b | RTX PRO 6000 | 19.41 / 66.13 | 14.20 / 43.83 | 0.26 / 0.29 | 14.45 / 48.33 | 0.18 / 0.18 | yes |
| gemma-4-31B | RTX PRO 6000 | 19.93 / 70.12 | 17.84 / 55.36 | 0.29 / 0.31 | 11.72 / 48.28 | 0.21 / 0.21 | yes |
| Ministral-3-14B | RTX PRO 6000 | 25.83 / 74.83 | 3.60 / 19.68 | 0.09 / 0.37 | 15.95 / 74.21 | 0.08 / 0.08 | yes |
| gpt-oss-120b | RTX PRO 6000 | 10.13 / 22.48 | 2.37 / 12.74 | 0.35 / 0.36 | 6.93 / 16.24 | 0.12 / 0.13 | yes |
| gpt-oss-20b | L4 | 7.46 / 25.84 | 1.32 / 17.18 | 0.37 / 2.18 | 5.74 / 23.34 | 0.50 / 0.51 | no |

### Table 6. Reasoning: completion after the user says continue (three stop positions pooled)

| Model | n | No stop | StopGate | Boundary pause | Terminate | Plain message | Queue | Guided stream | StopGate - Plain message |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | 270 | 97.8% | 95.9% | 96.7% | 95.2% | 96.7% | 91.9% | 93.7% | -0.7 [-3.3, +1.9] |
| granite-4.2-30b | 267 | 97.7% | 97.0% | 96.3% | 96.3% | 94.0% | 99.6% | 92.5% | +3.0 [+0.4, +6.7] |
| gemma-4-31B | 270 | 100.0% | 100.0% | 100.0% | 99.3% | 91.9% | 96.7% | 100.0% | +8.1 [+4.4, +11.9] |
| Ministral-3-14B | 240 | 97.5% | 96.7% | 91.7% | 93.8% | 95.0% | 98.3% | 34.6% | +1.7 [-2.1, +5.0] |
| gpt-oss-120b | 270 | 95.6% | 95.2% | 93.7% | 95.2% | 91.9% | 89.3% | 69.3% | +3.3 [-0.7, +7.4] |
| gpt-oss-20b | 261 | 91.9% | 92.3% | 92.0% | 90.8% | 90.8% | 87.4% | 91.2% | +1.5 [-3.1, +6.1] |

### Table 7. Reasoning: tokens generated after continue beyond the uninterrupted run (median)

| Model | StopGate | Boundary pause | Terminate | Plain message | Queue | Guided stream |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | 1 | 176 | 288 | 178 | 208 | 150 |
| granite-4.2-30b | 1 | 348 | 410 | 235 | 79 | 163 |
| gemma-4-31B | 1 | 384 | 328 | 260 | 375 | 270 |
| Ministral-3-14B | 20 | 1166 | 960 | -48 | -760 | -661 |
| gpt-oss-120b | 3 | 271 | 434 | 252 | 670 | 52 |
| gpt-oss-20b | 3 | 224 | 370 | 198 | 410 | 117 |

### Table 8. Tools: completion after the user says continue (stop at the first call that changes data)

| Model | n | No stop | StopGate | Boundary pause | Terminate | Plain message | Queue | Guided stream | StopGate - Plain message |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | 119 | 89.9% | 89.1% | 89.9% | 81.5% | 84.0% | 82.4% | 90.8% | +5.0 [-0.8, +10.9] |
| granite-4.2-30b | 111 | 82.9% | 81.1% | 76.6% | 81.1% | 74.8% | 79.3% | 82.0% | +6.3 [+0.9, +12.6] |
| gemma-4-31B | 118 | 91.6% | 92.4% | 92.4% | 91.5% | 84.7% | 86.4% | 93.2% | +7.6 [+1.7, +13.6] |
| Ministral-3-14B | 81 | 59.3% | 53.1% | 58.0% | 49.4% | 49.4% | 45.7% | 4.9% | +3.7 [-4.9, +13.6] |
| gpt-oss-120b | 106 | 79.2% | 79.2% | 83.0% | 81.1% | 69.8% | 68.9% | 80.2% | +9.4 [+1.9, +17.0] |
| gpt-oss-20b | 104 | 69.2% | 66.3% | 63.5% | 63.5% | 63.5% | 56.7% | 67.3% | +2.9 [-3.8, +10.6] |

### Table 9. Tools: tokens generated after continue beyond the uninterrupted run (median)

| Model | StopGate | Boundary pause | Terminate | Plain message | Queue | Guided stream |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | 2 | 195 | 234 | 119 | 121 | 164 |
| granite-4.2-30b | 11 | 509 | 364 | 14 | 8 | 426 |
| gemma-4-31B | 2 | 184 | 278 | 270 | 301 | 324 |
| Ministral-3-14B | 10 | 453 | 401 | -50 | -135 | -677 |
| gpt-oss-120b | 2 | 104 | 118 | 156 | 150 | 198 |
| gpt-oss-20b | 4 | 112 | 152 | 136 | 146 | 174 |

### Table 10. Each model as its own judge (752 messages, one request at a time; thresholds and rule are not tuned per model)

| Model | stop/wait read as continue | stop/wait read as change | continue after a stop: restored | stop with news, then continue: restored unchanged | condition after a stop: restored unchanged | seconds per judgement (median) |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | 0/300 | 0/300 | 30/30 | 0/20 | 0/40 | 0.47 |
| granite-4.2-30b | 2/300 | 13/300 | 19/30 | 0/20 | 1/40 | 0.18 |
| gemma-4-31B | 0/300 | 0/300 | 30/30 | 3/20 | 0/40 | 0.21 |
| Ministral-3-14B | 0/300 | 4/300 | 12/30 | 0/20 | 0/40 | 0.08 |
| gpt-oss-120b | 3/300 | 0/300 | 23/30 | 9/20 | 2/40 | 0.12 |
| gpt-oss-20b | 0/300 | 0/300 | 2/30 | 0/20 | 1/40 | 0.50 |

### Pooled. Completion after continue, six models

| Task | n | No stop | StopGate | Boundary pause | Terminate | Plain message | Queue | Guided stream |
|---|---|---|---|---|---|---|---|---|
| Reasoning | 1578 | 96.8% | 96.2% | 95.1% | 95.1% | 93.3% | 93.8% | 81.0% |
| difference to No stop | | | -0.6 [-1.5, +0.4] | -1.6 [-3.1, -0.2] | -1.6 [-3.0, -0.3] | -3.4 [-5.1, -1.7] | -3.0 [-4.6, -1.5] | -15.8 [-18.4, -13.1] |
| Tools | 639 | 80.0% | 78.4% | 78.6% | 76.2% | 72.5% | 71.5% | 73.2% |
| difference to No stop | | | -1.6 [-3.9, +0.8] | -1.4 [-3.9, +1.1] | -3.8 [-6.7, -1.1] | -7.5 [-10.2, -4.7] | -8.5 [-11.6, -5.6] | -6.7 [-9.7, -3.8] |

StopGate minus Plain message on the same interruptions: reasoning +2.9 points [+1.5, +4.4], n=1,578; tools +5.9 points [+3.4, +8.6], n=639.

Tables 7 and 9 count the tokens written from *continue* to the end minus the tokens the uninterrupted run still had to write from that position. What Queue, Plain message and Guided stream wrote before *continue* (Table 1) is not included.

The Plain message cell of gpt-oss-20b in Table 8 was re-judged with `eval/tool_stops_rescore.py`: its records predate a fix that passes the calls executed at the stop to the BFCL checker (33/104 before, 66/104 after; the earlier verdict is kept in the records as `success_unfixed`).
