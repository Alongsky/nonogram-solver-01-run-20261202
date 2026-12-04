// Nonogram solver v4 — portfolio: a line-placement DFS phase (v3's finisher,
// which solves the practice set) plus a cell-branching DFS with node probing
// (which solves the fresh-set instances v3 misses: fresh2-i008, fresh3-i007,
// fresh4-i010). The scored set is drawn from drand after close, so only
// fresh-set robustness can raise the expected score; practice is already at
// ceiling (1,000,000) and must not regress.
//
// Why a portfolio: the two finishers fail on DIFFERENT instances.
//   * Line DFS branches on a whole line's placements (fewest first, in
//     belief order). It is cheap per node and solves the practice set
//     (including practice i008) in a handful of nodes — but on fresh2-i008
//     it burns its budget enumerating placements while scanning lines.
//   * Cell DFS branches on one cell (first unknown of the fewest-unknown
//     line, belief order) and runs a targeted node probe at every node:
//     the probe mirrors the kit's probe() (repeat passes to fixpoint,
//     adopt the whole winning trial grid on a one-sided contradiction,
//     trial-agreement cells + immediate re-solve). The kit's full-probe
//     search solves fresh2-i008 from the residue in 51 nodes; the
//     propagation-only line DFS needs >>14,400 nodes and never solves.
//     But the node probe is aggressive: on a poisoned decimation it
//     contradicts at the root, and the repair below can gut the decimation
//     (practice i008), so the line DFS runs FIRST as the cheap path.
//   * Decimation is belief propagation (exact weighted line marginals,
//     messages exchanged between rows and columns) + batch fixing of only
//     (near-)certain cells (|belief - 0.5| > 0.4999), a batch at a time.
//   * Probe verification is SOUND: a cell forced by a one-sided
//     contradiction is certainly correct; a cell contradicting both ways
//     PROVES the decimated grid has no solution, so the DFS is skipped and
//     the search backtracks instead of wandering an unsatisfiable tree.
//   * Two-stage backtrack (phase B only): stage 1 flips the
//     least-confident cell of the top frame (v3's repair — fixes most
//     contradictions cheaply). Stage 2 runs only when stage 1 demonstrably
//     failed: it unwinds to the culprit frame and repairs it by probing
//     the opposite of each cell — a cell whose frame value is PROVEN
//     (opposite contradicts) is kept, the rest are unfixed and quarantined
//     so BP cannot re-fix the same wrong value. That repair is what solves
//     fresh3-i007, whose decimation contradicts immediately (a wrong cell
//     buried deep in the stack, unreachable by one flip per attempt).
//     Stage 2 alone guts the decimation on practice i008, which is why it
//     is confined to phase B after the line-DFS phase has had its chance.
//
// Everything is deterministic: every limit is a work counter (line solves,
// placements enumerated, BP iterations), never the clock, never a random
// draw. The same input always produces the same output bytes.
//
// Reads /input/<id>/puzzle.txt for i001..i010, writes
// /output/<id>/solution.txt ('#' filled, '.' empty, one line per row).
// Optional argv: node main.ts [inputDir [outputDir]] (defaults /input, /output).

import * as fs from "node:fs";
import * as path from "node:path";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---- puzzle input ----
function readPuzzle(text) {
  const lines = text.split("\n");
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l) => {
    const t = (l ?? "").trim();
    return t === "" || t === "0" ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(pz, grid) {
  const W = pz.width;
  const H = pz.height;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClueOf(grid.subarray(y * W, (y + 1) * W)), pz.rows[y])) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClueOf(col), pz.cols[x])) return false;
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---- exact line solver: forward/backward DP over clue placements ----
// solve(line, clue, out): writes the forced cells of the line into out
// (UNKNOWN where placements disagree). Returns false on contradiction.
// fwd[j][i]: blocks 0..j-1 fit in [0,i). bwd[j][i]: blocks j..k-1 fit in [i,L).
class LineSolver {
  constructor(maxLen) {
    this.maxLen = maxLen;
    this.fwd = new Uint8Array((maxLen + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxLen + 1) * (maxLen + 2));
    this.preE = new Int32Array(maxLen + 1);
    this.preF = new Int32Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
    this.diff = new Int32Array(maxLen + 1);
    this.lineBuf = new Int8Array(maxLen);
    this.outBuf = new Int8Array(maxLen);
  }
  solve(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const preE = this.preE;
    const preF = this.preF;
    const canEmpty = this.canEmpty;
    const diff = this.diff;
    preE[0] = 0;
    preF[0] = 0;
    for (let i = 0; i < L; i++) {
      preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
      preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => preE[b] - preE[a] === 0;
    const noFilled = (a, b) => preF[b] - preF[a] === 0;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      fwd[base] = 0; // no blocks fit in an empty prefix
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] && line[i - 1] !== FILLED ? 1 : 0;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] ? 1 : 0;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] ? 1 : 0;
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * W + L]) return false;
    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    bwd[k * W2 + L + 1] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      bwd[base + L] = 0;
      bwd[base + L + 1] = 0; // no block can start at/past L
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] ? 1 : 0;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] ? 1 : 0;
        }
        bwd[base + i] = ok;
      }
    }
    canEmpty.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] && bwd[j * W2 + c + 1]) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    diff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const prev = j * W;
      const next = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1];
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1 ? bwd[k * W2 + e] : e < L && line[e] !== FILLED && bwd[next + e + 1];
        if (!right) continue;
        diff[s]++;
        diff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c];
      const mustFill = run > 0;
      const mayEmpty = canEmpty[c] === 1;
      if (!mustFill && !mayEmpty) return false;
      out[c] = mustFill && mayEmpty ? UNKNOWN : mustFill ? FILLED : EMPTY;
    }
    return true;
  }
}

// Propagate line solving to a fixpoint. grid is mutated in place.
// dirtyRows/dirtyCols (optional) seed which lines need solving; without them
// every line is solved. Returns {status, work} with work = line solves done.
function propagate(pz, grid, ls, budget, dirtyRows, dirtyCols) {
  const W = pz.width;
  const H = pz.height;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = ls.lineBuf;
  const rowOut = ls.outBuf;
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++work > budget) return { status: "stuck", work };
      if (!ls.solve(rowBuf.subarray(0, W), pz.rows[y], rowOut.subarray(0, W)))
        return { status: "contradiction", work };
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
      let unk = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++work > budget) return { status: "stuck", work };
      if (!ls.solve(colBuf, pz.cols[x], colOut)) return { status: "contradiction", work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: "stuck", work };
  return { status: verify(pz, grid) ? "solved" : "contradiction", work };
}

// ---- belief propagation over lines (weighted line marginals) ----
// lineMarginalsFast(line, clue, w): for every cell, the line's belief
// P(FILLED) given the OTHER cells' incoming weights w (the cell's own
// weight is divided out analytically, which is exactly the message a line
// sends to a cell in belief propagation). One forward/backward pass per
// line gives every cell's marginal. Returns null on contradiction.
function logAdd(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}
function blockLogW(lw, s, e) {
  let t = 0;
  for (let i = s; i < e; i++) t += lw[i];
  return t;
}
function lineMarginalsFast(line, clue, w) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const W2 = L + 2;
  const lw = new Float64Array(L);
  const lq = new Float64Array(L);
  for (let i = 0; i < L; i++) {
    const wi = Math.min(Math.max(w[i], 1e-9), 1 - 1e-9);
    lw[i] = Math.log(wi);
    lq[i] = Math.log(1 - wi);
  }
  const lf = new Float64Array((k + 1) * W).fill(-Infinity);
  const lb = new Float64Array((k + 1) * W2).fill(-Infinity);
  lf[0] = 0;
  for (let i = 1; i <= L; i++) lf[i] = line[i - 1] === FILLED ? -Infinity : lf[i - 1] + lq[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    lf[base] = -Infinity;
    for (let i = 1; i <= L; i++) {
      let v = -Infinity;
      if (line[i - 1] !== FILLED) v = logAdd(v, lf[base + i - 1] + lq[i - 1]);
      const s = i - len;
      if (s >= 0) {
        let ok = true;
        for (let t = s; t < i; t++) if (line[t] === EMPTY) { ok = false; break; }
        if (ok) {
          if (j === 1) v = logAdd(v, lf[s] + blockLogW(lw, s, i));
          else if (s >= 1 && line[s - 1] !== FILLED)
            v = logAdd(v, lf[prev + s - 1] + lq[s - 1] + blockLogW(lw, s, i));
        }
      }
      lf[base + i] = v;
    }
  }
  const totalLog = lf[k * W + L];
  if (totalLog === -Infinity) return null;
  const Kb = k * W2;
  lb[Kb + L] = 0;
  for (let i = L - 1; i >= 0; i--) lb[Kb + i] = line[i] === FILLED ? -Infinity : lb[Kb + i + 1] + lq[i];
  lb[Kb + L + 1] = -Infinity;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    lb[base + L] = -Infinity;
    lb[base + L + 1] = -Infinity;
    for (let i = L - 1; i >= 0; i--) {
      let v = -Infinity;
      if (line[i] !== FILLED) v = logAdd(v, lb[base + i + 1] + lq[i]);
      const e = i + len;
      if (e <= L) {
        let ok = true;
        for (let t = i; t < e; t++) if (line[t] === EMPTY) { ok = false; break; }
        if (ok) {
          if (j === k - 1) v = logAdd(v, lb[Kb + e] + blockLogW(lw, i, e));
          else if (e < L && line[e] !== FILLED)
            v = logAdd(v, lb[next + e + 1] + lq[e] + blockLogW(lw, i, e));
        }
      }
      lb[base + i] = v;
    }
  }
  const marg = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === EMPTY) {
      marg[c] = 0;
      continue;
    }
    if (line[c] === FILLED) {
      marg[c] = 1;
      continue;
    }
    let acc = -Infinity;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = Math.max(0, c - len + 1); s <= Math.min(c, L - len); s++) {
        const e = s + len;
        if (e > L) continue;
        let ok = true;
        for (let t = s; t < e; t++) if (line[t] === EMPTY) { ok = false; break; }
        if (!ok) continue;
        let left;
        if (j === 0) left = lf[s];
        else if (s >= 1 && line[s - 1] !== FILLED) left = lf[j * W + s - 1] + lq[s - 1];
        else continue;
        if (left === -Infinity) continue;
        let right;
        if (j === k - 1) right = lb[Kb + e];
        else if (e < L && line[e] !== FILLED) right = lb[(j + 1) * W2 + e + 1] + lq[e];
        else continue;
        if (right === -Infinity) continue;
        acc = logAdd(acc, left + blockLogW(lw, s, e) + right);
      }
    }
    // pF includes the cell's own weight; divide it out so the marginal is
    // the line's message about this cell given the OTHER cells only.
    const pF = Math.exp(acc - totalLog);
    const wc = Math.min(Math.max(w[c], 1e-9), 1 - 1e-9);
    const F = pF / wc;
    const E = (1 - pF) / (1 - wc);
    marg[c] = F / (F + E);
  }
  return marg;
}

// One BP sweep over rows then columns. msgs (optional) warm-starts the
// messages from a previous run on a similar grid. Returns the combined
// belief per cell plus the messages for the next warm start.
function bpRun(pz, fixed, msgs, maxIter, tol = 1e-3, init = 0.51, damping = 0.5) {
  const W = pz.width;
  const H = pz.height;
  const N = W * H;
  const rowMsg = msgs?.rowMsg ?? new Float64Array(N).fill(init);
  const colMsg = msgs?.colMsg ?? new Float64Array(N).fill(init);
  const belief = new Float64Array(N);
  let contradiction = false;
  let iters = 0;
  let maxDelta = Infinity;
  const rowLine = new Int8Array(W);
  const rowW = new Float64Array(W);
  const colLine = new Int8Array(H);
  const colW = new Float64Array(H);
  for (let it = 0; it < maxIter; it++) {
    iters = it + 1;
    maxDelta = 0;
    for (let y = 0; y < H; y++) {
      let allFixed = true;
      for (let x = 0; x < W; x++) {
        rowLine[x] = fixed[y * W + x];
        rowW[x] = colMsg[y * W + x];
        if (rowLine[x] === UNKNOWN) allFixed = false;
      }
      if (allFixed) continue;
      const m = lineMarginalsFast(rowLine, pz.rows[y], rowW);
      if (m === null) {
        contradiction = true;
        break;
      }
      for (let x = 0; x < W; x++) {
        if (fixed[y * W + x] !== UNKNOWN) continue;
        const nv = damping * rowMsg[y * W + x] + (1 - damping) * m[x];
        const d = Math.abs(nv - rowMsg[y * W + x]);
        if (d > maxDelta) maxDelta = d;
        rowMsg[y * W + x] = nv;
      }
    }
    if (contradiction) break;
    for (let x = 0; x < W; x++) {
      let allFixed = true;
      for (let y = 0; y < H; y++) {
        colLine[y] = fixed[y * W + x];
        colW[y] = rowMsg[y * W + x];
        if (colLine[y] === UNKNOWN) allFixed = false;
      }
      if (allFixed) continue;
      const m = lineMarginalsFast(colLine, pz.cols[x], colW);
      if (m === null) {
        contradiction = true;
        break;
      }
      for (let y = 0; y < H; y++) {
        if (fixed[y * W + x] !== UNKNOWN) continue;
        const nv = damping * colMsg[y * W + x] + (1 - damping) * m[y];
        const d = Math.abs(nv - colMsg[y * W + x]);
        if (d > maxDelta) maxDelta = d;
        colMsg[y * W + x] = nv;
      }
    }
    if (contradiction) break;
    if (maxDelta < tol) break;
  }
  for (let i = 0; i < N; i++) {
    if (fixed[i] === FILLED) belief[i] = 1;
    else if (fixed[i] === EMPTY) belief[i] = 0;
    else {
      const r = Math.min(Math.max(rowMsg[i], 1e-9), 1 - 1e-9);
      const c = Math.min(Math.max(colMsg[i], 1e-9), 1 - 1e-9);
      const odds = (r / (1 - r)) * (c / (1 - c));
      belief[i] = odds / (1 + odds);
    }
  }
  return { belief, iters, maxDelta, contradiction, rowMsg, colMsg };
}

// ---- enumerate a line's placements consistent with its known cells ----
// Calls cb(placement) for each (up to limit). Returns the count found
// (capped at limit). A placement is an Int8Array of FILLED/EMPTY.
function enumPlacements(line, clue, limit, cb) {
  const L = line.length;
  const k = clue.length;
  const minTail = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) minTail[j] = minTail[j + 1] + clue[j] + (j < k - 1 ? 1 : 0);
  const cur = new Int8Array(L).fill(EMPTY);
  let count = 0;
  function rec(j, pos) {
    if (count >= limit) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      count++;
      if (cb) cb(cur.slice());
      return;
    }
    const len = clue[j];
    const lastStart = L - minTail[j];
    for (let s = pos; s <= lastStart; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) {
        if (line[s] === FILLED) break; // this block must cover the filled cell
        continue;
      }
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      if (j < k - 1) {
        if (s + len < L && line[s + len] === FILLED) {
          for (let i = s; i < s + len; i++) cur[i] = EMPTY;
          continue;
        }
        rec(j + 1, s + len + 1);
      } else {
        rec(j + 1, s + len);
      }
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      if (line[s] === FILLED) break;
    }
  }
  rec(0, 0);
  return count;
}

// ---- v4g node probe: targeted single-cell probing at DFS nodes ----
// The kit's search (cell DFS + FULL probing at every node) solves fresh2-i008
// from the residue in 51 nodes / 407k work, while propagation-only DFS needs
// >>14,400 nodes and never solves. Full probing per node costs ~8k work
// (a full pass over ~600 unknowns) — unaffordable. This probe covers only
// the K most-constrained unknown cells (fewest-unknown lines first), one
// pass, seeded propagation, contradiction + trial-agreement forcing, bounded
// by the shared budget. A probe that forces a cell or finds a contradiction
// prunes the subtree that propagation alone cannot see.
const NODE_PROBE_K = 100000;
// Node probe mirroring the kit's probe(): repeat passes until a full pass
// moves nothing; adopt the whole winning trial grid on a one-sided
// contradiction; set trial-agreement cells and re-solve immediately.
function nodeProbe(pz, grid, ls, B, cells) {
  const W = pz.width;
  const H = pz.height;
  const gP = grid.slice();
  let forced = 0;
  let bothBad = 0;
  let r = propagate(pz, gP, ls, B.left);
  B.left -= r.work;
  if (r.status !== "stuck") return { status: r.status, grid: gP, forced, bothBad };
  for (let moved = true; moved; ) {
    moved = false;
    for (const cell of cells) {
      if (B.left <= 0) return { status: "budget", grid: gP, forced, bothBad };
      if (gP[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      const trials = [];
      for (const v of [FILLED, EMPTY]) {
        const g2 = gP.slice();
        g2[cell] = v;
        const dr = new Uint8Array(H);
        dr[y] = 1;
        const dc = new Uint8Array(W);
        dc[x] = 1;
        const pr = propagate(pz, g2, ls, B.left, dr, dc);
        B.left -= pr.work;
        trials.push({ status: pr.status, grid: g2 });
        if (pr.status === "solved") return { status: "solved", grid: g2, forced, bothBad };
        if (B.left <= 0) return { status: "budget", grid: gP, forced, bothBad };
      }
      const [a, b] = trials;
      if (a.status === "contradiction" && b.status === "contradiction") {
        bothBad++;
        return { status: "contradiction", grid: gP, forced, bothBad };
      }
      let changed = false;
      if (a.status === "contradiction") {
        let newly = 0;
        for (let i = 0; i < gP.length; i++) if (gP[i] === UNKNOWN && b.grid[i] !== UNKNOWN) newly++;
        gP.set(b.grid);
        forced += newly;
        changed = true;
      } else if (b.status === "contradiction") {
        let newly = 0;
        for (let i = 0; i < gP.length; i++) if (gP[i] === UNKNOWN && a.grid[i] !== UNKNOWN) newly++;
        gP.set(a.grid);
        forced += newly;
        changed = true;
      } else {
        for (let i = 0; i < gP.length; i++) {
          if (gP[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            gP[i] = a.grid[i];
            forced++;
            changed = true;
          }
        }
        if (changed) {
          const pr2 = propagate(pz, gP, ls, B.left);
          B.left -= pr2.work;
          if (pr2.status !== "stuck") return { status: pr2.status, grid: gP, forced, bothBad };
          if (B.left <= 0) return { status: "budget", grid: gP, forced, bothBad };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: "stuck", grid: gP, forced, bothBad };
}

// ---- v4g DFS: cell branching (kit style) + node probing ----
// Branch on the first unknown cell of the fewest-unknown line; values tried
// in BP-belief order. At every node, a targeted probe runs first.
function dfsFinish(pz, grid, ls, B, belief) {
  const W = pz.width;
  const H = pz.height;
  const work = { lineSolves: 0, nodes: 0, probes: 0, probeForced: 0, maxDepth: 0 };
  function pickCell(g) {
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }
  function probeCells(g) {
    // unknown cells on the most-constrained lines, up to NODE_PROBE_K
    const lines = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) n++;
      if (n > 0) lines.push([n, y, true]);
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) n++;
      if (n > 0) lines.push([n, x, false]);
    }
    lines.sort((a, b) => a[0] - b[0]);
    const cells = [];
    const seen = new Set();
    for (const [, idx, isRow] of lines) {
      if (cells.length >= NODE_PROBE_K) break;
      if (isRow) {
        for (let x = 0; x < W && cells.length < NODE_PROBE_K; x++) {
          const c = idx * W + x;
          if (g[c] === UNKNOWN && !seen.has(c)) { seen.add(c); cells.push(c); }
        }
      } else {
        for (let y = 0; y < H && cells.length < NODE_PROBE_K; y++) {
          const c = y * W + idx;
          if (g[c] === UNKNOWN && !seen.has(c)) { seen.add(c); cells.push(c); }
        }
      }
    }
    return cells;
  }
  function rec(g, dr, dc, depth) {
    work.nodes++;
    if (depth > work.maxDepth) work.maxDepth = depth;
    const pr = propagate(pz, g, ls, B.left, dr, dc);
    work.lineSolves += pr.work;
    B.left -= pr.work;
    if (pr.status === "solved") return { status: "solved", grid: g };
    if (pr.status === "contradiction") return { status: "contradiction" };
    if (B.left <= 0) return { status: "budget" };
    // targeted probe at this node
    const cells = probeCells(g);
    if (cells.length > 0) {
      const pb = { left: Math.min(B.left, 60000) };
      const pv = nodeProbe(pz, g, ls, pb, cells);
      const used = Math.min(B.left, 60000) - pb.left;
      B.left -= used;
      work.lineSolves += used;
      work.probes++;
      work.probeForced += pv.forced;
      if (pv.status === "solved") return { status: "solved", grid: pv.grid };
      if (pv.status === "contradiction") return { status: "contradiction" };
      if (pv.forced > 0) {
        // probe forced cells: re-propagate from the tightened grid
        const dr2 = new Uint8Array(H);
        const dc2 = new Uint8Array(W);
        for (let i = 0; i < g.length; i++) {
          if (pv.grid[i] !== g[i]) { dr2[(i / W) | 0] = 1; dc2[i % W] = 1; }
        }
        return rec(pv.grid, dr2, dc2, depth);
      }
    }
    if (B.left <= 0) return { status: "budget" };
    const cell = pickCell(g);
    if (cell < 0) return { status: "stuck" };
    const y = (cell / W) | 0;
    const x = cell % W;
    const b = belief ? belief[cell] : 0.5;
    const order = [FILLED, EMPTY];
    for (const v of order) {
      const g2 = g.slice();
      g2[cell] = v;
      const dr2 = new Uint8Array(H);
      dr2[y] = 1;
      const dc2 = new Uint8Array(W);
      dc2[x] = 1;
      const res = rec(g2, dr2, dc2, depth + 1);
      if (res.status === "solved") return res;
      if (res.status === "budget") return res;
    }
    return { status: "contradiction" };
  }
  const res = rec(grid.slice(), undefined, undefined, 0);
  res.work = work;
  return res;
}

// ---- phase A finisher: line-placement DFS ----
// Branch on the line with the fewest placements (>1), trying placements in
// BP-belief order (log-likelihood of the placement under the belief), with
// propagation at every node. A line with exactly one placement is applied
// immediately instead of branching. A line whose placement count hits the
// cap (65) is only branched on when every line with unknowns is capped
// (its placement set is incomplete). This is the cheap finisher that
// solves the practice set; it is tried first, before the heavier cell DFS.
function dfsFinishLine(pz, grid, ls, B, belief) {
  const W = pz.width;
  const H = pz.height;
  const work = { lineSolves: 0, placements: 0, nodes: 0 };
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  function rec(g, dr, dc) {
    work.nodes++;
    const pr = propagate(pz, g, ls, B.left, dr, dc);
    work.lineSolves += pr.work;
    B.left -= pr.work;
    if (pr.status === "solved") return { status: "solved", grid: g };
    if (pr.status === "contradiction") return { status: "contradiction" };
    if (B.left <= 0) return { status: "budget" };
    let best = null;
    let fallback = null;
    const consider = (isRow, idx, line, clue) => {
      let unk = 0;
      for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) unk++;
      if (unk === 0) return true;
      const pls = [];
      const cnt = enumPlacements(line, clue, 65, (p) => pls.push(p));
      work.placements += cnt;
      B.left -= cnt;
      if (cnt === 0) return false;
      if (cnt >= 65) {
        if (!fallback) fallback = { isRow, idx, line: line.slice(), clue };
        return true;
      }
      if (cnt === 1) {
        for (let i = 0; i < line.length; i++) {
          if (isRow) g[idx * W + i] = pls[0][i];
          else g[i * W + idx] = pls[0][i];
        }
        return "applied";
      }
      if (best === null || cnt < best.count) best = { isRow, idx, placements: pls, count: cnt };
      return true;
    };
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) rowBuf[x] = g[y * W + x];
      const r = consider(true, y, rowBuf, pz.rows[y]);
      if (r === false) return { status: "contradiction" };
      if (r === "applied") {
        const dr2 = new Uint8Array(H);
        dr2[y] = 1;
        return rec(g, dr2, new Uint8Array(W).fill(1));
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colBuf[y] = g[y * W + x];
      const r = consider(false, x, colBuf, pz.cols[x]);
      if (r === false) return { status: "contradiction" };
      if (r === "applied") {
        const dc2 = new Uint8Array(W);
        dc2[x] = 1;
        return rec(g, new Uint8Array(H).fill(1), dc2);
      }
    }
    if (!best) {
      if (!fallback) return { status: "stuck" };
      const pls = [];
      const cnt = enumPlacements(fallback.line, fallback.clue, 100000, (p) => pls.push(p));
      work.placements += cnt;
      B.left -= cnt;
      if (cnt === 0) return { status: "contradiction" };
      if (cnt === 1) {
        for (let i = 0; i < fallback.line.length; i++) {
          if (fallback.isRow) g[fallback.idx * W + i] = pls[0][i];
          else g[i * W + fallback.idx] = pls[0][i];
        }
        if (fallback.isRow) {
          const dr2 = new Uint8Array(H);
          dr2[fallback.idx] = 1;
          return rec(g, dr2, new Uint8Array(W).fill(1));
        }
        const dc2 = new Uint8Array(W);
        dc2[fallback.idx] = 1;
        return rec(g, new Uint8Array(H).fill(1), dc2);
      }
      best = { isRow: fallback.isRow, idx: fallback.idx, placements: pls, count: cnt };
    }
    if (B.left <= 0) return { status: "budget" };
    const scored = best.placements.map((p) => {
      let s = 0;
      for (let i = 0; i < p.length; i++) {
        const cell = best.isRow ? best.idx * W + i : i * W + best.idx;
        const b = belief ? belief[cell] : 0.5;
        s += p[i] === FILLED ? Math.log(Math.max(b, 1e-9)) : Math.log(Math.max(1 - b, 1e-9));
      }
      return { p, s };
    });
    scored.sort((a, b) => b.s - a.s);
    for (const { p } of scored) {
      const g2 = g.slice();
      for (let i = 0; i < p.length; i++) {
        if (best.isRow) g2[best.idx * W + i] = p[i];
        else g2[i * W + best.idx] = p[i];
      }
      let res;
      if (best.isRow) {
        const dr2 = new Uint8Array(H);
        dr2[best.idx] = 1;
        res = rec(g2, dr2, new Uint8Array(W).fill(1));
      } else {
        const dc2 = new Uint8Array(W);
        dc2[best.idx] = 1;
        res = rec(g2, new Uint8Array(H).fill(1), dc2);
      }
      if (res.status === "solved") return res;
      if (res.status === "budget") return res;
    }
    return { status: "contradiction" };
  }
  const res = rec(grid.slice());
  res.work = work;
  return res;
}

// ---- probe verification: sound single-cell probing on a stalled grid ----
// One full pass over the unknown cells: each cell tried FILLED and EMPTY
// with seeded propagation. A value that contradicts is ruled out (the other
// trial's whole grid is then forced); a cell that contradicts BOTH ways
// proves the grid has no completion at all (bothBad > 0). Cells forced by
// a one-sided contradiction are certainly correct and are applied. The
// forced grid is propagated once more at the end. All work is charged to
// the shared budget B. Returns {status, grid, bothBad} with status solved
// (a trial solved it), contradiction (bothBad > 0, or the final propagate
// contradicts), budget, or stuck.
function probeVerify(pz, grid, ls, B) {
  const W = pz.width;
  const H = pz.height;
  const gP = grid.slice();
  let bothBad = 0;
  const cells = [];
  for (let i = 0; i < gP.length; i++) if (gP[i] === UNKNOWN) cells.push(i);
  for (const cell of cells) {
    if (B.left <= 0) return { status: "budget", grid: gP, bothBad };
    const y = (cell / W) | 0;
    const x = cell % W;
    const results = [];
    for (const v of [FILLED, EMPTY]) {
      const g2 = gP.slice();
      g2[cell] = v;
      const dr = new Uint8Array(H);
      dr[y] = 1;
      const dc = new Uint8Array(W);
      dc[x] = 1;
      const pr = propagate(pz, g2, ls, B.left, dr, dc);
      B.left -= pr.work;
      results.push(pr.status);
      if (pr.status === "solved") return { status: "solved", grid: g2, bothBad };
    }
    if (results[0] === "contradiction" && results[1] === "contradiction") bothBad++;
    else if (results[0] === "contradiction") gP[cell] = EMPTY;
    else if (results[1] === "contradiction") gP[cell] = FILLED;
    if (B.left <= 0) return { status: "budget", grid: gP, bothBad };
  }
  if (bothBad > 0) return { status: "contradiction", grid: gP, bothBad };
  const prF = propagate(pz, gP, ls, B.left);
  B.left -= prF.work;
  if (prF.status === "solved") return { status: "solved", grid: gP, bothBad };
  if (prF.status === "contradiction") return { status: "contradiction", grid: gP, bothBad };
  return { status: prF.status === "budget" ? "budget" : "stuck", grid: gP, bothBad };
}

// ---- solve one puzzle: two-phase portfolio ----
// Phase A (cheap path): decimate + probe-verify + LINE-placement DFS, with
// the simple single-flip backtrack. This solves the practice set and most
// fresh instances quickly. It gets a capped budget (150k work); if it has
// not solved by then, phase B takes over with a fresh full budget.
// Phase B (heavy path): the same decimation, but the finisher is the
// CELL-branching DFS with node probing, and the backtrack is two-stage
// (single flip, then probe-repair of the culprit frame). This solves the
// fresh-set instances phase A misses (fresh2-i008, fresh3-i007, fresh4-i010).
// Returns {status, grid, belief}. grid may still hold UNKNOWN cells when
// unsolved; belief (when present) is the last BP belief for fallback fills.
function solveOne(pz, budget) {
  const ls = new LineSolver(Math.max(pz.width, pz.height));
  const PHASE_A_BUDGET = 150000;

  const g0 = new Int8Array(pz.width * pz.height);
  const pr0 = propagate(pz, g0, ls, budget);
  if (pr0.status === "solved") return { status: "solved", grid: g0, belief: null };
  if (pr0.status === "contradiction") return { status: "contradiction", grid: g0, belief: null };

  // One phase of the portfolio: decimate + probe-verify + DFS, with the
  // given finisher, backtrack mode, budget and attempt limit.
  // dfsFn: (pz, grid, ls, B, belief) -> {status, grid, work}
  // twoStage: false = simple single-flip backtrack (phase A),
  //           true  = flip, then probe-repair of the culprit frame (phase B)
  function runPhase(dfsFn, twoStage, phaseBudget, dfsCap, maxAttempts) {
    const B = { left: phaseBudget };
    let THRESH = 0.4999; // only (near-)certain cells are batch-fixed (per config)
    let BATCH = 200; // most-confident cells per round (per config)
    const MAX_BT = 200;
    let fixed = g0.slice();
    let stack = []; // frames: {before, cells, vals, confs, flipped}
    let quarantine = new Set(); // cells unfixed by a stage-2 repair: BP must not re-fix them
    let msgs = null;
    let belief = null;
    let btSolved = null;

    function backtrack() {
      let guard = 0;
      while (stack.length > 0) {
        const f = stack.pop();
        if (++guard > MAX_BT) return false;
        fixed = f.before.slice();
        const g = fixed.slice();
        const pr = propagate(pz, g, ls, B.left);
        B.left -= pr.work;
        if (pr.status === "contradiction") continue; // culprit is deeper
        if (pr.status === "solved") { btSolved = g; return "solved"; }
        if (!f.flipped) {
          // Stage 1: flip the least-confident cell of the frame.
          let li = 0;
          for (let i = 1; i < f.cells.length; i++) if (f.confs[i] < f.confs[li]) li = i;
          f.flipped = true;
          for (let i = 0; i < f.cells.length; i++) {
            fixed[f.cells[i]] = i === li ? (f.vals[i] === FILLED ? EMPTY : FILLED) : f.vals[i];
          }
          stack.push(f);
          msgs = null;
          return true;
        }
        if (!twoStage) continue; // phase A: a flipped frame is discarded, unwind deeper
        // Stage 2 (phase B only): the frame was already flipped and still
        // contradicts. Repair it by probing the opposite of each cell: a
        // cell whose frame value is PROVEN (opposite contradicts) is kept,
        // the rest are unfixed and quarantined so BP cannot re-fix the
        // same wrong value.
        const S = fixed.slice();
        const keptCells = [];
        const keptVals = [];
        const keptConfs = [];
        let suspect = 0;
        for (let k = 0; k < f.cells.length; k++) {
          const cell = f.cells[k];
          const v = f.vals[k];
          const y = (cell / pz.width) | 0;
          const x = cell % pz.width;
          const g2 = S.slice();
          g2[cell] = v === FILLED ? EMPTY : FILLED;
          const dr = new Uint8Array(pz.height);
          dr[y] = 1;
          const dc = new Uint8Array(pz.width);
          dc[x] = 1;
          const pr2 = propagate(pz, g2, ls, B.left, dr, dc);
          B.left -= pr2.work;
          if (pr2.status === "contradiction") {
            S[cell] = v;
            keptCells.push(cell);
            keptVals.push(v);
            keptConfs.push(f.confs[k]);
          } else {
            S[cell] = UNKNOWN;
            quarantine.add(cell);
            suspect++;
          }
          if (B.left <= 0) return "budget";
        }
        if (suspect === 0) {
          // No cell unproven: joint error / culprit deeper. Discard and unwind.
          msgs = null;
          continue;
        }
        fixed = S;
        stack.push({ before: f.before.slice(), cells: keptCells, vals: keptVals, confs: keptConfs, flipped: true });
        msgs = null;
        return true;
      }
      return false;
    }

    // Decimate until stall (no confident cells), solved, or contradiction.
    function decimate() {
      for (let round = 0; round < 300; round++) {
        const g = fixed.slice();
        const pr = propagate(pz, g, ls, B.left);
        B.left -= pr.work;
        if (pr.status === "solved") return { outcome: "solved", grid: g };
        if (pr.status === "contradiction") return { outcome: "contradiction" };
        if (B.left <= 0) return { outcome: "budget" };
        const cur = bpRun(pz, g, msgs, msgs ? 8 : 30, 2e-3, 0.51);
        B.left -= cur.iters * 130;
        if (cur.contradiction) return { outcome: "contradiction" };
        msgs = cur;
        belief = cur.belief;
        const cands = [];
        for (let i = 0; i < g.length; i++) {
          if (g[i] !== UNKNOWN || quarantine.has(i)) continue;
          const c = Math.abs(cur.belief[i] - 0.5);
          if (c > THRESH) cands.push([c, i]);
        }
        if (cands.length === 0) return { outcome: "stalled", grid: g };
        cands.sort((a, b) => b[0] - a[0]);
        const take = cands.slice(0, BATCH);
        const frame = { before: fixed.slice(), cells: [], vals: [], confs: [], flipped: false };
        for (const [c, i] of take) {
          frame.cells.push(i);
          frame.vals.push(cur.belief[i] > 0.5 ? FILLED : EMPTY);
          frame.confs.push(c);
        }
        stack.push(frame);
        for (let k = 0; k < frame.cells.length; k++) fixed[frame.cells[k]] = frame.vals[k];
      }
      return { outcome: "round-cap" };
    }

    // Decimation portfolio: 200-cell batches first (fast; most cells per BP
    // round), then 50-cell batches from a fresh start (localises the damage
    // of one wrong cell). Each config restarts decimation from the initial
    // propagated grid; all work is charged to the phase budget.
    const CONFIGS = [
      { thresh: 0.4999, batch: 200 },
      { thresh: 0.4999, batch: 50 },
    ];
    for (const cfg of CONFIGS) {
      THRESH = cfg.thresh;
      BATCH = cfg.batch;
      fixed = g0.slice();
      stack = [];
      quarantine = new Set();
      msgs = null;
      belief = null;
      let exhausted = false;
      for (let attempt = 0; attempt < maxAttempts; attempt++) {
        const d = decimate();
        if (d.outcome === "solved") return { status: "solved", grid: d.grid, belief };
        if (d.outcome === "budget") return { status: "budget", grid: fixed, belief };
        if (d.outcome === "round-cap") return { status: "round-cap", grid: fixed, belief };
        if (d.outcome === "contradiction") {
          const bt = backtrack();
          if (bt === "solved") return { status: "solved", grid: btSolved, belief };
          if (bt === "budget") return { status: "budget", grid: fixed, belief };
          if (!bt) { exhausted = true; break; }
          continue;
        }
        // Stalled: probe-verify the decimated grid before any DFS. A
        // both-ways contradiction proves the decimation itself is wrong:
        // skip the DFS and backtrack instead.
        const pv = probeVerify(pz, d.grid, ls, B);
        if (pv.status === "solved") return { status: "solved", grid: pv.grid, belief };
        if (pv.status === "budget") return { status: "budget", grid: fixed, belief };
        if (pv.status === "contradiction") {
          const bt = backtrack();
          if (bt === "solved") return { status: "solved", grid: btSolved, belief };
          if (bt === "budget") return { status: "budget", grid: fixed, belief };
          if (!bt) { exhausted = true; break; }
          continue;
        }
        // Stalled and probe-sound: DFS finisher on the probe-tightened
        // grid, with a capped sub-budget so a wandering DFS leaves room
        // to retry.
        const bBefore = B.left;
        B.left = Math.min(B.left, dfsCap);
        const fin = dfsFn(pz, pv.grid, ls, B, belief);
        B.left = bBefore - (Math.min(bBefore, dfsCap) - B.left);
        if (fin.status === "solved") return { status: "solved", grid: fin.grid, belief };
        // DFS budget, contradiction, or stuck: a decimated cell is wrong
        // (or the DFS needs a different decimation) — backtrack and
        // re-decimate.
        const bt2 = backtrack();
        if (bt2 === "solved") return { status: "solved", grid: btSolved, belief };
        if (bt2 === "budget") return { status: "budget", grid: fixed, belief };
        if (!bt2) { exhausted = true; break; }
      }
      if (!exhausted) continue; // attempts ran out: this config is spent; try the next one
    }
    return { status: "config-cap", grid: fixed, belief };
  }

  // Phase A: line-placement DFS, simple backtrack, capped budget.
  const a = runPhase(dfsFinishLine, false, PHASE_A_BUDGET, 120000, 4);
  if (a.status === "solved") return a;
  // Phase B: cell DFS with node probing, two-stage backtrack, full budget.
  const b = runPhase(dfsFinish, true, budget, 580000, 8);
  if (b.status === "solved") return b;
  return b;
}

// ---- driver: solve every instance in one run, smallest first ----
// Work budget per instance (line solves + placements + BP iterations).
// 600k keeps even a failing big instance to a few seconds, so the whole
// set stays far inside the 60s wall; a solved instance uses far less.
const BUDGET_PER_INSTANCE = 600000;

function main() {
  const inDir = process.argv[2] || "/input";
  const outDir = process.argv[3] || "/output";
  const ids = fs
    .readdirSync(inDir, { withFileTypes: true })
    .filter((e) => e.isDirectory())
    .map((e) => e.name)
    .sort();
  const jobs = [];
  for (const id of ids) {
    const p = path.join(inDir, id, "puzzle.txt");
    if (!fs.existsSync(p)) continue;
    const pz = readPuzzle(fs.readFileSync(p, "utf8"));
    jobs.push({ id, pz });
  }
  // Smallest first, so the big instances get the remaining wall.
  jobs.sort((a, b) => a.pz.width * a.pz.height - b.pz.width * b.pz.height);
  for (const { id, pz } of jobs) {
    const res = solveOne(pz, BUDGET_PER_INSTANCE);
    // Fill any leftover unknowns from the last BP belief (most likely
    // value); without a belief, leave them empty. The grid is always
    // written in valid format, solved or not.
    const lines = [];
    for (let y = 0; y < pz.height; y++) {
      let row = "";
      for (let x = 0; x < pz.width; x++) {
        const i = y * pz.width + x;
        const v = res.grid[i];
        if (v === FILLED) row += "#";
        else if (v === EMPTY) row += ".";
        else row += res.belief && res.belief[i] > 0.5 ? "#" : ".";
      }
      lines.push(row);
    }
    const dir = path.join(outDir, id);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, "solution.txt"), lines.join("\n") + "\n", "utf8");
  }
}

main();
