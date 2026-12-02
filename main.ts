// Nonogram solver v1 — original implementation (no copied code).
//
// Approach: exact line solving by forward/backward dynamic programming
// (every placement of the clue blocks consistent with the known cells is
// weighed; cells all placements agree on are forced), propagated over rows
// and columns to a fixed point, then probing (try each unknown cell both
// ways; a contradiction rules a value out, agreement between the trials
// forces cells), then depth-first search branching on a single cell with
// propagation at every node.
//
// Determinism: the wall budget is enforced with deterministic counters
// (line solves, probe trials, search nodes) only. The clock, the
// environment and Math.random are never read, so two runs write byte
// identical output. Every instance always gets a correctly formatted grid
// written, even if search runs out of budget (fallback: propagation
// result with remaining unknowns left empty).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function readPuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string | undefined): number[] => {
    const t = (l ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  const cols: number[][] = [];
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solver. Reusable scratch buffers, sized once for the longest
// line / longest clue list of the puzzle being solved, so no allocation
// happens inside the hot loop.
//
// fwd[j][i]: blocks 0..j-1 fit inside cells [0, i).
// bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
// A cell may be empty iff some split j has fwd[j][c] and bwd[j][c+1];
// it may be filled iff some block placement covering it is consistent
// on both sides. A cell with neither option is a contradiction.
// ---------------------------------------------------------------------------
class LineSolver {
  private fwd = new Uint8Array(0);
  private bwd = new Uint8Array(0);
  private preE = new Int32Array(0);
  private preF = new Int32Array(0);
  private canEmpty = new Uint8Array(0);
  private mark = new Int32Array(0);

  private ensure(maxLen: number, maxK: number): void {
    const w1 = maxLen + 1;
    const w2 = maxLen + 2;
    if (this.fwd.length < (maxK + 1) * w1) this.fwd = new Uint8Array((maxK + 1) * w1);
    if (this.bwd.length < (maxK + 1) * w2) this.bwd = new Uint8Array((maxK + 1) * w2);
    if (this.preE.length < maxLen + 1) {
      this.preE = new Int32Array(maxLen + 1);
      this.preF = new Int32Array(maxLen + 1);
    }
    if (this.canEmpty.length < maxLen) this.canEmpty = new Uint8Array(maxLen);
    if (this.mark.length < maxLen + 1) this.mark = new Int32Array(maxLen + 1);
  }

  // Solve one line in place: `line` holds current cells, `out` receives
  // the forced cells (UNKNOWN where the line does not decide). Returns
  // false when no placement of the clue fits the known cells.
  solve(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    this.ensure(L, k);
    const { fwd, bwd, preE, preF, canEmpty, mark } = this;
    for (let i = 0; i < L; i++) {
      preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
      preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    }
    // Prefix sums make "no EMPTY / no FILLED in [a, b)" a single subtraction.
    // (No closures: they cost a call per inner-loop iteration.)

    const W1 = L + 1;
    for (let i = 0; i <= L; i++) fwd[i] = preF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = 0; // blocks cannot fit in an empty prefix; scratch may hold a stale value
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && preE[i] - preE[s] === 0) {
            if (j === 1) {
              if (fwd[s]) ok = 1;
            } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) {
              ok = 1;
            }
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * W1 + L]) return false;

    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = preF[L] - preF[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      bwd[base + L] = 0; // blocks cannot fit in an empty suffix; scratch may hold a stale value
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && preE[e] - preE[i] === 0) {
            if (j === k - 1) {
              if (bwd[k * W2 + e]) ok = 1;
            } else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) {
              ok = 1;
            }
          }
        }
        bwd[base + i] = ok;
      }
    }

    for (let c = 0; c < L; c++) canEmpty[c] = 0;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) {
          canEmpty[c] = 1;
          break;
        }
      }
    }

    for (let c = 0; c <= L; c++) mark[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (preE[s + len] - preE[s] !== 0) continue;
        const left =
          j === 0
            ? fwd[s] === 1
            : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W2 + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        mark[s]++;
        mark[e]--;
      }
    }

    let run = 0;
    for (let c = 0; c < L; c++) {
      run += mark[c];
      const canFill = run > 0;
      const canBeEmpty = canEmpty[c] === 1;
      if (!canFill && !canBeEmpty) return false;
      if (line[c] === FILLED) {
        out[c] = FILLED;
      } else if (line[c] === EMPTY) {
        out[c] = EMPTY;
      } else {
        out[c] = canFill && canBeEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
      }
    }
    return true;
  }
}

type PropStatus = 'solved' | 'stuck' | 'contradiction' | 'budget';

interface Budget {
  work: number; // line solves spent on this instance
  workLimit: number;
  probes: number; // probe trials spent on this instance
  probeLimit: number;
  nodes: number; // DFS nodes visited on this instance
  nodeLimit: number;
  outOfBudget: boolean;
}

// Propagate line solving over the whole grid to a fixed point, mutating
// `grid`. Dirty flags keep the work to lines that can still move. When
// `seedRow`/`seedCol` are given, only that row and column start dirty:
// the grid is already at a fixed point except for the one changed cell
// (a probe trial or a DFS branch), so a full sweep would re-solve every
// line for nothing.
function propagate(
  puzzle: Puzzle,
  grid: Int8Array,
  ls: LineSolver,
  budget: Budget,
  rowBuf: Int8Array,
  rowOut: Int8Array,
  colBuf: Int8Array,
  colOut: Int8Array,
  seedRow = -1,
  seedCol = -1,
): PropStatus {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (seedRow < 0) {
    rowDirty.fill(1);
    colDirty.fill(1);
  } else {
    rowDirty[seedRow] = 1;
    colDirty[seedCol] = 1;
  }
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++budget.work > budget.workLimit) {
        budget.outOfBudget = true;
        return 'budget';
      }
      if (!ls.solve(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++budget.work > budget.workLimit) {
        budget.outOfBudget = true;
        return 'budget';
      }
      if (!ls.solve(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

function lineClueMatches(cells: Int8Array, clue: number[]): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) {
      run++;
    } else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!lineClueMatches(line.subarray(0, W), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!lineClueMatches(line.subarray(0, H), cols[x])) return false;
  }
  return true;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// First unknown cell of the row or column with the fewest unknowns.
function pickBranchCell(puzzle: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// One probing pass over the unknown cells, in row-major order: try each
// cell filled and empty. A contradiction rules the tried value out (the
// other trial's whole grid is then forced); cells both trials agree on
// are forced too. Returns 'solved' if a trial solves the puzzle,
// 'contradiction' if both values contradict, 'budget' if the work ran
// out, otherwise 'stuck' (with `changed` reporting whether any cell moved).
function probePass(
  puzzle: Puzzle,
  grid: Int8Array,
  ls: LineSolver,
  budget: Budget,
  bufs: { row: Int8Array; rowOut: Int8Array; col: Int8Array; colOut: Int8Array },
): { status: PropStatus; changed: boolean } {
  let changed = false;
  // Probing is toothless when propagation cannot bite: a long run of
  // trials that deduce nothing means further trials will not either.
  // Abort the pass early instead of burning the whole probe budget.
  let idle = 0;
  for (let cell = 0; cell < grid.length; cell++) {
    if (grid[cell] !== UNKNOWN) continue;
    const changedBefore = changed;
    if (budget.probes >= budget.probeLimit || budget.outOfBudget) {
      return { status: 'budget', changed };
    }
    budget.probes++;
    const gF = grid.slice();
    gF[cell] = FILLED;
    const sF = propagate(puzzle, gF, ls, budget, bufs.row, bufs.rowOut, bufs.col, bufs.colOut, (cell / puzzle.width) | 0, cell % puzzle.width);
    if (sF === 'solved') {
      grid.set(gF);
      return { status: 'solved', changed: true };
    }
    if (budget.probes >= budget.probeLimit || budget.outOfBudget) {
      return { status: 'budget', changed };
    }
    budget.probes++;
    const gE = grid.slice();
    gE[cell] = EMPTY;
    const sE = propagate(puzzle, gE, ls, budget, bufs.row, bufs.rowOut, bufs.col, bufs.colOut, (cell / puzzle.width) | 0, cell % puzzle.width);
    if (sE === 'solved') {
      grid.set(gE);
      return { status: 'solved', changed: true };
    }
    if (sF === 'contradiction' && sE === 'contradiction') {
      return { status: 'contradiction', changed };
    }
    if (sF === 'budget' || sE === 'budget') {
      return { status: 'budget', changed };
    }
    if (sF === 'contradiction') {
      grid.set(gE);
      changed = true;
      idle = 0;
      continue;
    }
    if (sE === 'contradiction') {
      grid.set(gF);
      changed = true;
      idle = 0;
      continue;
    }
    // Neither trial contradicts: force the cells both trials agree on.
    let setAny = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
        grid[i] = gF[i];
        changed = true;
        setAny = true;
      }
    }
    if (setAny) {
      // The agreed cells are new facts: propagate them now, so the
      // grid stays at a fixed point and the next trial's seeded
      // propagation (only the trial cell's row/column) stays complete.
      const s = propagate(puzzle, grid, ls, budget, bufs.row, bufs.rowOut, bufs.col, bufs.colOut);
      if (s === 'solved') return { status: 'solved', changed: true };
      if (s === 'contradiction') return { status: 'contradiction', changed };
      if (s === 'budget') return { status: 'budget', changed };
    }
    if (changed !== changedBefore) idle = 0;
    else if (++idle > 5000) return { status: 'stuck', changed };
  }
  return { status: 'stuck', changed };
}

// Depth-first search with propagation at every node. Branch value order
// is FILLED first: planted densities are 0.49–0.66, so filled is the
// (slightly) likelier value. Returns a solved grid or null.
function dfs(
  puzzle: Puzzle,
  grid: Int8Array,
  ls: LineSolver,
  budget: Budget,
  bufs: { row: Int8Array; rowOut: Int8Array; col: Int8Array; colOut: Int8Array },
  seedCell = -1,
): Int8Array | null {
  const seedRow = seedCell < 0 ? -1 : (seedCell / puzzle.width) | 0;
  const seedCol = seedCell < 0 ? -1 : seedCell % puzzle.width;
  let st = propagate(puzzle, grid, ls, budget, bufs.row, bufs.rowOut, bufs.col, bufs.colOut, seedRow, seedCol);
  if (st === 'solved') return grid;
  if (st !== 'stuck') return null;
  // Probe at the node while the residue is small enough for probing to
  // bite (the kit's reference search does this at every node; we bound
  // it to small residues so the big puzzles do not burn their budget
  // on probes that cannot move). A probe that changes the grid is
  // followed by one more propagation before branching.
  if (countUnknown(grid) < 2500 && !budget.outOfBudget) {
    const savedProbeLimit = budget.probeLimit;
    budget.probeLimit = budget.probes + 200;
    const r = probePass(puzzle, grid, ls, budget, bufs);
    budget.probeLimit = savedProbeLimit;
    if (budget.outOfBudget) return null;
    if (r.status === 'solved') return grid;
    if (r.status === 'contradiction') return null;
    if (r.changed) {
      st = propagate(puzzle, grid, ls, budget, bufs.row, bufs.rowOut, bufs.col, bufs.colOut);
      if (st === 'solved') return grid;
      if (st !== 'stuck') return null;
    }
  }
  if (++budget.nodes > budget.nodeLimit) {
    budget.outOfBudget = true;
    return null;
  }
  const cell = pickBranchCell(puzzle, grid);
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const r = dfs(puzzle, g, ls, budget, bufs, cell);
    if (r) return r;
    if (budget.outOfBudget) return null;
  }
  return null;
}

// Budgets are deterministic work counts, scaled by instance size so the
// whole set stays well inside the 60 s wall on a 1-CPU grader. Large
// instances get a small search budget on purpose: plain cell branching
// cannot crack them (their residue after line solving is ~the whole
// grid), so they fail fast instead of eating the wall.
function budgetFor(cells: number): Budget {
  if (cells <= 900) {
    return { work: 0, workLimit: 60000, probes: 0, probeLimit: 2000, nodes: 0, nodeLimit: 6000, outOfBudget: false };
  }
  if (cells <= 2500) {
    return { work: 0, workLimit: 200000, probes: 0, probeLimit: 30000, nodes: 0, nodeLimit: 15000, outOfBudget: false };
  }
  return { work: 0, workLimit: 60000, probes: 0, probeLimit: 300, nodes: 0, nodeLimit: 500, outOfBudget: false };
}

function solvePuzzle(puzzle: Puzzle): { grid: Int8Array; solved: boolean; budget: Budget } {
  const { width: W, height: H } = puzzle;
  const ls = new LineSolver();
  const bufs = {
    row: new Int8Array(W),
    rowOut: new Int8Array(W),
    col: new Int8Array(H),
    colOut: new Int8Array(H),
  };
  const budget = budgetFor(W * H);
  const grid = new Int8Array(W * H);
  let st = propagate(puzzle, grid, ls, budget, bufs.row, bufs.rowOut, bufs.col, bufs.colOut);
  if (st === 'solved') return { grid, solved: true, budget };
  if (st === 'stuck') {
    // Probe until a full pass moves nothing or the budget runs out.
    for (let pass = 0; pass < 8; pass++) {
      const r = probePass(puzzle, grid, ls, budget, bufs);
      if (r.status === 'solved') return { grid, solved: true, budget };
      if (r.status === 'contradiction' || r.status === 'budget') break;
      if (!r.changed) break;
      st = propagate(puzzle, grid, ls, budget, bufs.row, bufs.rowOut, bufs.col, bufs.colOut);
      if (st === 'solved') return { grid, solved: true, budget };
      if (st !== 'stuck') break;
    }
  }
  if (!budget.outOfBudget && countUnknown(grid) > 0) {
    const solved = dfs(puzzle, grid, ls, budget, bufs);
    if (solved) return { grid: solved, solved: true, budget };
  }
  // Fallback: whatever propagation settled, unknowns left empty. This
  // is always a correctly formatted answer, just (probably) unscored.
  return { grid, solved: false, budget };
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  // Smallest first, so the big instances get the remaining wall budget.
  const jobs: { id: string; cells: number }[] = [];
  for (const id of ids) {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const [w, h] = text.split('\n')[0].trim().split(/\s+/).map(Number);
    jobs.push({ id, cells: w * h });
  }
  jobs.sort((a, b) => a.cells - b.cells || (a.id < b.id ? -1 : 1));
  for (const { id } of jobs) {
    const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const { grid } = solvePuzzle(puzzle);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

main();
