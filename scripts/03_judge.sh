#!/bin/bash
# One-word self-reports -> valence -2..+2 (Methods, Judges). First judge Qwen3-32B -> $WELFARE_OUT/gen/judge1/<file>.val.jsonl;
# second judge Mistral-Small-24B (JUDGE_MID) -> judge2 (all files except Mistral-Small-24B's own outputs).
source "$(dirname "$0")/env.sh"; cd "$REPO/judging"
L="$WELFARE_OUT/judge_list.txt"
# numeric and yes/no files need no judge
ls "$O"/gen/story_*.jsonl "$O"/gen/chat_*.jsonl "$O"/gen/genpatch*.jsonl 2>/dev/null | grep -vE '_(numeric|end)(_seed[0-9]+)?_[a-z0-9]+\.jsonl$' > "$L"
run judge1 python3 -u valence_judge.py "$L" "$O/gen/judge1"
grep -v '_ms24\.jsonl$' "$L" > "$L.2"
run judge2 JUDGE_MID=mistralai/Mistral-Small-24B-Instruct-2501 python3 -u valence_judge.py "$L.2" "$O/gen/judge2"
