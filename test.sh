#!/bin/bash
# Test v2 solver on a set and score with the kit scorer.
# Usage: ./test.sh [input_dir] [tag] [reference_dir]
set -u
KIT=~/workspace/makefun/nonogram-solver-01-run-20261202-kit
V2=~/workspace/makefun/nonogram-solver-01-run-20261202-v3
IN="${1:-$KIT/practice/input}"
TAG="${2:-practice}"
REF="${3:-$KIT/practice/reference}"
OUT="/tmp/nono-$TAG-out"
SCO="/tmp/nono-$TAG-scores"
rm -rf "$OUT" "$SCO"
mkdir -p "$OUT" "$SCO"
echo "== run solver ($TAG) =="
START=$(date +%s%N)
MAKEFUN_INPUT_DIR="$IN" MAKEFUN_OUTPUT_DIR="$OUT" node "$V2/main.ts"
RC=$?
END=$(date +%s%N)
echo "solver exit=$RC wall_ms=$(( (END-START)/1000000 ))"
[ $RC -ne 0 ] && exit 1
echo "== score =="
MAKEFUN_OUTPUT_DIR="$OUT" MAKEFUN_REFERENCE_DIR="$REF" MAKEFUN_SCORES_DIR="$SCO" node "$KIT/program/scorer/score.ts"
echo "== scores =="
python3 -c "import json; d=json.load(open('$SCO/scores.json')); print(d)"
python3 -c "import json; d=json.load(open('$SCO/checks.json')); [print(c.get('id') or c, c.get('points'), (c.get('detail') or '')[:90]) for c in (d if isinstance(d,list) else d.get('checks',d))]" 2>/dev/null || cat "$SCO/checks.json"
