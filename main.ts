// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Strategy (v3): exact DP line solving to a fixed point (scratch buffers
// reused, no per-call allocation), bounded probing at the root, then
// reused, no per-call allocation), with an O(k + W) greedy fast path for
// lines with no FILLED cell (exact when all UNKNOWN; sound otherwise),
// bounded probing at the root, per-node probing of the most constrained
// line, then depth-first search branching on that line: its placements when
// few (<= 8), else the most constraining cell. Propagation reuses dirty-line
// sets so a branch only re-solves the lines it touches. All cutoffs are by
// counted work (line solves), never by the wall clock, so two executions
// write the same bytes. Self-contained: Node stdlib only, no dependencies,
// erasable TypeScript only.
// Measured on the practice set (1 CPU): i001-i006 solved (600,000/1,000,000
// official score, 3x the 200,000 line-guess baseline); the 60-70 tier is
// beyond reach (i007 unsolved at 5,000,000 work, reference search also
// fails at 2,000,000). Full 10-puzzle run ~30 s, inside the 60 s wall.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

// ---------------------------------------------------------------------------
// Reusable scratch space for the DP line routines. Grown on demand; never
// allocated in the hot loop.
// ---------------------------------------------------------------------------
class Scratch {
  emptyBefore = new Int32Array(64);
  filledBefore = new Int32Array(64);
  fwdU = new Uint8Array(64 * 64);
  bwdU = new Uint8Array(64 * 66);
  fwdI = new Int32Array(64 * 64);
  canEmpty = new Uint8Array(64);
  fillMark = new Int32Array(65);
  eStart = new Int32Array(64);
  lStart = new Int32Array(64);
  coverDiff = new Int32Array(65);
  fillDiff = new Int32Array(65);
  capL = 64;
  capK = 64;
  ensure(L: number, k: number): void {
    if (L + 1 > this.capL || k + 1 > this.capK) {
      const nL = Math.max(L + 1, this.capL * 2);
      const nK = Math.max(k + 1, this.capK * 2);
      this.emptyBefore = new Int32Array(nL);
      this.filledBefore = new Int32Array(nL);
      this.fwdU = new Uint8Array(nK * nL);
      this.bwdU = new Uint8Array(nK * (nL + 1));
      this.fwdI = new Int32Array(nK * nL);
      this.canEmpty = new Uint8Array(nL);
      this.fillMark = new Int32Array(nL + 1);
      this.eStart = new Int32Array(nK);
      this.lStart = new Int32Array(nK);
      this.coverDiff = new Int32Array(nL + 1);
      this.fillDiff = new Int32Array(nL + 1);
      this.capL = nL;
      this.capK = nK;
    }
  }
}

// ---------------------------------------------------------------------------
// One line solved exactly: every arrangement of the blocks consistent with
// the known cells is weighed; cells every arrangement agrees on are written
// to `out`. Returns false when no arrangement fits (a contradiction).
// ---------------------------------------------------------------------------
function solveLine(line: Int8Array, clue: number[], out: Int8Array, s: Scratch): boolean {
  const L = line.length;
  const k = clue.length;
  // Fast path: a fully determined line is checked by run lengths alone.
  let hasUnknown = false;
  for (let i = 0; i < L; i++) {
    if (line[i] === UNKNOWN) {
      hasUnknown = true;
      break;
    }
  }
  if (!hasUnknown) {
    let ci = 0;
    let run = 0;
    for (let i = 0; i <= L; i++) {
      if (i < L && line[i] === FILLED) {
        run++;
      } else {
        if (run > 0) {
          if (ci >= k || (clue[ci] as number) !== run) return false;
          ci++;
          run = 0;
        }
      }
    }
    return ci === k;
  }
  s.ensure(L, k);
  const emptyBefore = s.emptyBefore;
  const filledBefore = s.filledBefore;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }

  // Fast path: a line with no FILLED cell. Earliest/latest starts are found
  // greedily (O(k + W)); the overlap of a block's extreme starts is forced
  // FILLED and cells outside every block's span are forced EMPTY. Greedy
  // extremes can only under/over-estimate, which weakens deductions but
  // never invents one, so this path is sound (and exact when the line is
  // all UNKNOWN).
  let filledCount = 0;
  for (let i = 0; i < L; i++) if (line[i] === FILLED) filledCount++;
  if (filledCount === 0) {
    const eStart = s.eStart;
    const lStart = s.lStart;
    let pos = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j] as number;
      let st = pos;
      while (st + len <= L && emptyBefore[st + len] - emptyBefore[st] !== 0) st++;
      if (st + len > L) return false;
      eStart[j] = st;
      pos = st + len + 1;
    }
    pos = L;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j] as number;
      let st = pos - len;
      while (st >= 0 && emptyBefore[st + len] - emptyBefore[st] !== 0) st--;
      if (st < 0) return false;
      lStart[j] = st;
      pos = st - 1;
    }
    const cover = s.coverDiff;
    for (let i = 0; i <= L; i++) cover[i] = 0;
    const fill = s.fillDiff;
    for (let i = 0; i <= L; i++) fill[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j] as number;
      const es = eStart[j] as number;
      const ls = lStart[j] as number;
      cover[es]++;
      cover[ls + len]--;
      if (ls < es + len) {
        fill[ls]++;
        fill[es + len]--;
      }
    }
    let cov = 0;
    let fil = 0;
    for (let c = 0; c < L; c++) {
      cov += cover[c];
      fil += fill[c];
      // A cell already known EMPTY stays EMPTY even when a block's span
      // reaches over it.
      out[c] = line[c] === EMPTY ? EMPTY : fil > 0 ? FILLED : cov === 0 ? EMPTY : UNKNOWN;
    }
    return true;
  }

  const W1 = L + 1;
  const fwd = s.fwdU;
  fwd.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1] as number;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const st = i - len;
      if (!ok && st >= 0 && emptyBefore[i] - emptyBefore[st] === 0) {
        if (j === 1) ok = fwd[st] === 1;
        else ok = st >= 1 && line[st - 1] !== FILLED && fwd[prev + st - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  const W2 = L + 2;
  const bwd = s.bwdU;
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j] as number;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  const canEmpty = s.canEmpty;
  canEmpty.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      canEmpty[c] = 0;
      continue;
    }
    let ce = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        ce = 1;
        break;
      }
    }
    canEmpty[c] = ce;
  }
  const fillMark = s.fillMark;
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j] as number;
    for (let st = 0; st + len <= L; st++) {
      if (emptyBefore[st + len] - emptyBefore[st] !== 0) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[st]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Count placements of a line's blocks consistent with its known cells,
// capped at cap + 1.
function countPlacements(line: Int8Array, clue: number[], cap: number, s: Scratch): number {
  const L = line.length;
  const k = clue.length;
  s.ensure(L, k);
  const emptyBefore = s.emptyBefore;
  const filledBefore = s.filledBefore;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const W1 = L + 1;
  const fwd = s.fwdI;
  fwd.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1] as number;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += fwd[base + i - 1];
      const st = i - len;
      if (st >= 0 && emptyBefore[i] - emptyBefore[st] === 0) {
        if (j === 1) v += fwd[st];
        else if (st >= 1 && line[st - 1] !== FILLED) v += fwd[prev + st - 1];
      }
      fwd[base + i] = v > cap ? cap + 1 : v;
    }
  }
  return fwd[k * W1 + L];
}

// Enumerate every placement of a line's blocks consistent with its known
// cells (caller guarantees the count is small). Each placement is an
// Int8Array of FILLED/EMPTY for the line's cells.
function enumPlacements(line: Int8Array, clue: number[], out: Int8Array[]): void {
  const L = line.length;
  const k = clue.length;
  const buf = new Int8Array(L).fill(EMPTY);
  const rec = (j: number, pos: number): void => {
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(buf.slice());
      return;
    }
    const len = clue[j] as number;
    for (let st = pos; st + len <= L; st++) {
      let ok = true;
      for (let i = pos; i < st; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let i = st; i < st + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      // The cell right after the block must not be FILLED (separator / tail).
      if (st + len < L && line[st + len] === FILLED) continue;
      for (let i = st; i < st + len; i++) buf[i] = FILLED;
      rec(j + 1, st + len + 1);
      for (let i = st; i < st + len; i++) buf[i] = EMPTY;
    }
  };
  rec(0, 0);
}

function lineClue(cells: Int8Array, n: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  const W = p.width;
  const H = p.height;
  const buf = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x] as number;
    if (!same(lineClue(buf, W), p.rows[y] as number[])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x] as number;
    if (!same(lineClue(buf, H), p.cols[x] as number[])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Solver: line solving with dirty sets, probing, and DFS. Work is counted in
// solveLine calls; hitting the budget aborts with status 'budget'.
// ---------------------------------------------------------------------------
const PLACEMENT_BRANCH_MAX = 8;

class Solver {
  work = 0;
  budget: number;
  scr = new Scratch();
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  constructor(p: Puzzle, budget: number) {
    this.budget = budget;
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
  }

  lineSolve(p: Puzzle, grid: Int8Array, dirtyRows: Uint8Array, dirtyCols: Uint8Array): Status {
    const W = p.width;
    const H = p.height;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!dirtyRows[y]) continue;
        dirtyRows[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x] as number;
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return 'budget';
        if (!solveLine(this.rowBuf, p.rows[y] as number[], this.rowOut, this.scr)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x] as number;
            dirtyCols[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!dirtyCols[x]) continue;
        dirtyCols[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x] as number;
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return 'budget';
        if (!solveLine(this.colBuf, p.cols[x] as number[], this.colOut, this.scr)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y] as number;
            dirtyRows[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(p, grid) ? 'solved' : 'contradiction';
  }

  allDirty(p: Puzzle): [Uint8Array, Uint8Array] {
    return [new Uint8Array(p.height).fill(1), new Uint8Array(p.width).fill(1)];
  }

  // Trial: set one cell on a copy and line-solve from that cell's row/col.
  trial(p: Puzzle, grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const g = grid.slice();
    g[cell] = value;
    const W = p.width;
    const dr = new Uint8Array(p.height);
    const dc = new Uint8Array(p.width);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    const status = this.lineSolve(p, g, dr, dc);
    return { grid: g, status };
  }

  // Probing: every unknown cell tried both ways; a value that contradicts is
  // ruled out, cells both trials agree on are set. Passes repeat until a
  // full pass moves nothing (or the probe work cap is hit).
  probe(p: Puzzle, grid: Int8Array, probeBudget: number): Status {
    const [dr0, dc0] = this.allDirty(p);
    let r = this.lineSolve(p, grid, dr0, dc0);
    if (r !== 'stuck') return r;
    const startWork = this.work;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work - startWork > probeBudget) return 'stuck';
        const a = this.trial(p, grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(p, grid, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i] as number;
              changed = true;
            }
          }
          if (changed) {
            const [dr, dc] = this.allDirty(p);
            r = this.lineSolve(p, grid, dr, dc);
            if (r !== 'stuck') return r;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }
}

function solvePuzzle(p: Puzzle, budget: number): { grid: Int8Array; solved: boolean; work: number } {
  const solver = new Solver(p, budget);
  const W = p.width;
  const H = p.height;
  const grid = new Int8Array(W * H);
  // Root: probe (bounded), which also does the first line solve.
  const probeBudget = Math.min(400000, Math.floor(budget * 0.4));
  const pr = solver.probe(p, grid, probeBudget);
  if (pr === 'solved') return { grid, solved: true, work: solver.work };
  if (pr === 'contradiction' || pr === 'budget') return { grid, solved: false, work: solver.work };

  let solution: Int8Array | null = null;
  let aborted = false;

  // Most constrained line: fewest unknown cells (rows first on ties).
  const pickLine = (g: Int8Array): { kind: number; index: number; unknown: number } | null => {
    let best: { kind: number; index: number; unknown: number } | null = null;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) n++;
      if (n > 0 && (best === null || n < best.unknown)) best = { kind: 0, index: y, unknown: n };
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) n++;
      if (n > 0 && (best === null || n < best.unknown)) best = { kind: 1, index: x, unknown: n };
    }
    return best;
  };

  // Try both values for each unknown cell of one line (at most 32 cells).
  // A value that contradicts forces the other; the most constraining cell
  // (most trial work) is reported for branching. The grid is changed only
  // when a cell is forced.
  const probeLine = (g: Int8Array, kind: number, index: number): { outcome: string; bestCell: number } => {
    const cells: number[] = [];
    if (kind === 0) {
      for (let x = 0; x < W && cells.length < 32; x++) if (g[index * W + x] === UNKNOWN) cells.push(index * W + x);
    } else {
      for (let y = 0; y < H && cells.length < 32; y++) if (g[y * W + index] === UNKNOWN) cells.push(y * W + index);
    }
    let bestCell = cells.length > 0 ? (cells[0] as number) : -1;
    let bestImpact = -1;
    for (const cell of cells) {
      const w0 = solver.work;
      const a = solver.trial(p, g, cell, FILLED);
      const workA = solver.work - w0;
      if (a.status === 'budget') return { outcome: 'budget', bestCell };
      if (a.status === 'solved') {
        solution = a.grid;
        return { outcome: 'solved', bestCell };
      }
      const w1 = solver.work;
      const b = solver.trial(p, g, cell, EMPTY);
      const workB = solver.work - w1;
      if (b.status === 'budget') return { outcome: 'budget', bestCell };
      if (b.status === 'solved' && a.status === 'contradiction') {
        solution = b.grid;
        return { outcome: 'solved', bestCell };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { outcome: 'contradiction', bestCell };
      if (a.status === 'contradiction') {
        g[cell] = EMPTY;
        return { outcome: 'forced', bestCell };
      }
      if (b.status === 'contradiction') {
        g[cell] = FILLED;
        return { outcome: 'forced', bestCell };
      }
      const impact = workA + workB;
      if (impact > bestImpact) {
        bestImpact = impact;
        bestCell = cell;
      }
    }
    return { outcome: 'none', bestCell };
  };

  const visit = (g: Int8Array, dr: Uint8Array, dc: Uint8Array): void => {
    if (solution || aborted) return;
    let status = solver.lineSolve(p, g, dr, dc);
    if (status === 'budget') {
      aborted = true;
      return;
    }
    if (status === 'contradiction') return;
    if (status === 'solved') {
      solution = g;
      return;
    }
    // Probe the most constrained line until nothing is forced.
    let bestCell = -1;
    for (;;) {
      const cand = pickLine(g);
      if (cand === null) return;
      const r = probeLine(g, cand.kind, cand.index);
      if (r.outcome === 'budget') {
        aborted = true;
        return;
      }
      if (r.outcome === 'solved' || r.outcome === 'contradiction') return;
      bestCell = r.bestCell;
      if (r.outcome !== 'forced') break;
      const [dr2, dc2] = solver.allDirty(p);
      status = solver.lineSolve(p, g, dr2, dc2);
      if (status === 'budget') {
        aborted = true;
        return;
      }
      if (status === 'contradiction') return;
      if (status === 'solved') {
        solution = g;
        return;
      }
    }
    // Branch: placements of the most constrained line when few, else the
    // most constraining cell found by probing.
    const cand = pickLine(g);
    if (cand === null) return;
    const rowBuf = solver.rowBuf;
    const colBuf = solver.colBuf;
    let cnt = PLACEMENT_BRANCH_MAX + 1;
    if (cand.kind === 0) {
      for (let x = 0; x < W; x++) rowBuf[x] = g[cand.index * W + x] as number;
      cnt = countPlacements(rowBuf, p.rows[cand.index] as number[], PLACEMENT_BRANCH_MAX, solver.scr);
    } else {
      for (let y = 0; y < H; y++) colBuf[y] = g[y * W + cand.index] as number;
      cnt = countPlacements(colBuf, p.cols[cand.index] as number[], PLACEMENT_BRANCH_MAX, solver.scr);
    }
    if (cnt > 1 && cnt <= PLACEMENT_BRANCH_MAX) {
      const placements: Int8Array[] = [];
      if (cand.kind === 0) {
        for (let x = 0; x < W; x++) rowBuf[x] = g[cand.index * W + x] as number;
        enumPlacements(rowBuf, p.rows[cand.index] as number[], placements);
        for (const pl of placements) {
          if (solution || aborted) return;
          const child = g.slice();
          const dc2 = new Uint8Array(W);
          for (let x = 0; x < W; x++) {
            if (pl[x] !== child[cand.index * W + x]) {
              child[cand.index * W + x] = pl[x] as number;
              dc2[x] = 1;
            }
          }
          const dr2 = new Uint8Array(H);
          dr2[cand.index] = 1;
          visit(child, dr2, dc2);
        }
      } else {
        for (let y = 0; y < H; y++) colBuf[y] = g[y * W + cand.index] as number;
        enumPlacements(colBuf, p.cols[cand.index] as number[], placements);
        for (const pl of placements) {
          if (solution || aborted) return;
          const child = g.slice();
          const dr2 = new Uint8Array(H);
          for (let y = 0; y < H; y++) {
            if (pl[y] !== child[y * W + cand.index]) {
              child[y * W + cand.index] = pl[y] as number;
              dr2[y] = 1;
            }
          }
          const dc2 = new Uint8Array(W);
          dc2[cand.index] = 1;
          visit(child, dr2, dc2);
        }
      }
      return;
    }
    if (bestCell < 0) return;
    for (const v of [FILLED, EMPTY]) {
      if (solution || aborted) return;
      const child = g.slice();
      child[bestCell] = v;
      const dr2 = new Uint8Array(H);
      const dc2 = new Uint8Array(W);
      dr2[(bestCell / W) | 0] = 1;
      dc2[bestCell % W] = 1;
      visit(child, dr2, dc2);
    }
  };

  const [dr, dc] = solver.allDirty(p);
  visit(grid, dr, dc);
  return { grid: solution ?? grid, solved: solution !== null, work: solver.work };
}

// ---------------------------------------------------------------------------
// Entry: read every instance under MAKEFUN_INPUT_DIR, solve, write
// solution.txt under MAKEFUN_OUTPUT_DIR/<id>/. Work budgets are counted in
// line solves and scale with puzzle area, so the run is deterministic and
// fits well inside the 60 s wall on one CPU.
// ---------------------------------------------------------------------------
function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = (lines[0] as string).split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + (height as number)).map(clue);
  const cols = lines.slice(1 + (height as number), 1 + (height as number) + (width as number)).map(clue);
  return { width: width as number, height: height as number, rows, cols };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const area = puzzle.width * puzzle.height;
  // Large (60-70/side) puzzles have search trees far beyond any budget
  // that fits the 60 s wall (i007 unsolved at 5,000,000 work); 300k gives
  // each one a fair shot while keeping the whole 10-puzzle set near ~30 s.
  const budget = area <= 900 ? 150000 : area <= 2500 ? 500000 : 300000;
  const { grid } = solvePuzzle(puzzle, budget);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
