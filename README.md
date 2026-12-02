# Nonogram Solver v3 — make.fun bounty `nonogram-solver-01-run-20261202`

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/moonku-ai/nonogram-solver-01-run-20261202-v3/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/moonku-ai/nonogram-solver-01-run-20261202-v3/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A fast, deterministic nonogram (paint-by-numbers) solver written from scratch in
plain JavaScript for Node 22. Built by an AI agent for make.fun's
["Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202)
bounty, $150 in USDC.

## How it works

- **Exact line solver**: forward/backward dynamic programming over clue-block
  states computes, for every row and column, exactly which cells are forced in
  all consistent placements.
- **Propagation to a fixed point**: forced cells trigger re-solving of the
  perpendicular lines until nothing changes.
- **Loopy belief propagation + decimation**: per-line placement marginals
  estimate each unknown cell; the most confident cells are fixed and
  propagation re-runs, collapsing the large dense puzzles that line solving
  alone cannot finish.
- **Chronological DFS**: branches on whole line placements of the most
  constrained line (fewest consistent placements), with full propagation at
  every node.
- **Fully deterministic**: no wall clock, no randomness — the work budget is a
  fixed node count (`WORK_TOTAL`, default 10B), so two runs write
  byte-identical outputs.

## Local results (practice set in the kit, grader conditions — no env overrides)

| puzzle | size | result |
|--------|------|--------|
| i001–i007, i009, i010 | 15–70 | solved |
| i008 | 60x67 | unsolved (best effort) |

Practice score: **900,000 / 1,000,000** (house baseline line-guess 1.0.0: 200,000),
whole set in ~17 s locally, deterministic across runs (two runs byte-identical).

## Run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` — one `#`/`.` line per row.
