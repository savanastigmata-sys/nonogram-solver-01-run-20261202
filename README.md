# Nonogram Solver — exact DP + probing search

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/savanastigmata-sys/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/savanastigmata-sys/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver in a single `main.ts` (Node 22, stdlib only, no dependencies).
It reads every `<id>/puzzle.txt` under `MAKEFUN_INPUT_DIR` and writes
`<id>/solution.txt` under `MAKEFUN_OUTPUT_DIR`.

Method: exact DP line solving to a fixed point (scratch buffers reused, no
per-call allocation), with an O(k + W) greedy fast path for lines with no
FILLED cell, bounded probing at the root, per-node probing of the most
constrained line, then depth-first search branching on that line — its
placements when few (<= 8), else the most constraining cell. Propagation
reuses dirty-line sets so a branch only re-solves the lines it touches. All
cutoffs are by counted work (line solves), never by the wall clock, so two
executions write the same bytes.

Measured on the practice set with the official scorer: **600,000 / 1,000,000**
(6 of 10 puzzles solved: i001–i006; the 60–70 tier is beyond reach for this
search class — i007 unsolved at 5,000,000 work). The line-guess baseline
scores 200,000 on the same set. Full 10-puzzle run takes ~25 s, inside the
60 s wall. Determinism verified: two runs write byte-identical outputs.

Run: `MAKEFUN_INPUT_DIR=<input> MAKEFUN_OUTPUT_DIR=<output> node main.ts`

License: MIT (see LICENSE).
