#!/bin/bash
# Every framework in its own environment, with no network at all (unshare -rn); rows go to results.jsonl.
# R = folder with one virtual environment per framework: v_oai v_lg v_smol v_autogen v_pyd v_adk v_crew v_oh
cd "$(dirname "$0")"; R=${R:-../../tmp/frameworks}; R=$(realpath "$R"); export REPS=${REPS:-5} PYTHONDONTWRITEBYTECODE=1 PYDANTIC_AI_NO_BANNER=1
mkdir -p "$R/plug" "$R/home"; export HOME=$R/home; rm -f "$R"/plug/*
py() { RESULTS=$R/plug/$1.jsonl timeout 1800 unshare -rn "$R/$2/bin/python" -W ignore scenario.py "$1" > "$R/plug/$1.log" 2>&1; echo "$1 exit $?"; }
py openai_agents v_oai & py langgraph v_lg & py smolagents v_smol & py autogen v_autogen & wait
py pydantic_ai v_pyd & py google_adk v_adk & py crewai v_crew & py openhands v_oh & wait
cat "$R"/plug/*.jsonl > results.jsonl; wc -l results.jsonl
