#!/bin/bash
# Run every timing test REPS times with no network at all (unshare -rn), then join the raw rows into results.jsonl.
# R = folder with the venvs v_*, and n_cline (npm install --ignore-scripts @cline/agents@0.2.2 @cline/core@0.2.2).
cd "$(dirname "$0")"; R=${R:-../../tmp/frameworks}; R=$(realpath "$R"); export REPS=${REPS:-5} PYTHONDONTWRITEBYTECODE=1 PYDANTIC_AI_NO_BANNER=1
mkdir -p "$R/raw" "$R/home"; export HOME=$R/home; rm -f "$R"/raw/*
py() { RESULTS=$R/raw/$1.jsonl unshare -rn "$R/$2/bin/python" -W ignore "test_$1.py" "$R/home" > "$R/raw/$1.log" 2>&1; echo "$1 exit $?"; }
date
py openai_agents v_oai & py langgraph v_lg & py smolagents v_smol & wait
py autogen v_autogen & py pydantic_ai v_pyd & py google_adk v_adk & wait
py crewai v_crew & py openhands v_oh &
(RESULTS=$R/raw/cline.jsonl unshare -rn node test_cline.mjs "$R/n_cline" "$R/cline_fs" > "$R/raw/cline.log" 2>&1; echo "cline exit $?") & wait
cat "$R"/raw/*.jsonl > results.jsonl; wc -l results.jsonl; date
