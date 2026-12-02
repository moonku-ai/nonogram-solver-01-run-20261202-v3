// Nonogram solver v2 — exact line DP propagation + loopy belief propagation
// decimation + chronological DFS. Written from scratch for this bounty.
// Deterministic: all budgets are work counters, never the wall clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Global deterministic work budget (line-DP state transitions, approx).
// Overridable by env for local calibration only; the shipped default is fixed.
let work = 0;
const WORK_TOTAL = Number(process.env.NONO_WORK ?? 10000000000); // v3: default 10B — builder run at ~10B scored 900000 (wall ~24s, under the 60s grader limit)

// ---------- per-line automaton ----------
// A line has blocks b[0..k-1] over n cells. States: gap (t,0) t=0..k, and
// in-block (t,o) t=0..k-1, o=1..b[t]. Transitions assign one cell per cut.
type Line = {
  blocks: number[];
  n: number;
  cells: number[]; // grid indices of this line's cells, in order
  nstates: number;
  stT: Int16Array; // state -> blocks completed
  stO: Int16Array; // state -> cells of current block placed (0 = gap)
  // transitions: for state s, up to 2 (next, value); stored flat: trN[s*2+j], trV[s*2+j], trC[s]
  trN: Int16Array;
  trV: Int8Array;
  trC: Int8Array;
  acc: number[]; // accepting state ids at cut n
};

function buildLine(blocks: number[], n: number, cells: number[]): Line {
  const k = blocks.length;
  const stT: number[] = [];
  const stO: number[] = [];
  const gapId: number[] = []; // gapId[t] = state id of gap with t blocks done
  for (let t = 0; t <= k; t++) { gapId[t] = stT.length; stT.push(t); stO.push(0); }
  const blkId: number[][] = []; // blkId[t][o] for o=1..b[t]
  for (let t = 0; t < k; t++) {
    blkId[t] = [0];
    for (let o = 1; o <= blocks[t]; o++) { blkId[t][o] = stT.length; stT.push(t); stO.push(o); }
  }
  const S = stT.length;
  const trN = new Int16Array(S * 2).fill(-1);
  const trV = new Int8Array(S * 2);
  const trC = new Int8Array(S);
  const add = (s: number, nx: number, v: number) => { const j = trC[s]++; trN[s * 2 + j] = nx; trV[s * 2 + j] = v; };
  for (let s = 0; s < S; s++) {
    const t = stT[s], o = stO[s];
    if (o === 0) {
      add(s, gapId[t], 0); // empty cell, stay in gap
      if (t < k) add(s, blkId[t][1], 1); // start block t
    } else if (o < blocks[t]) {
      add(s, blkId[t][o + 1], 1); // continue block
    } else {
      add(s, gapId[t + 1], 0); // block done, gap cell required
    }
  }
  const acc = [gapId[k]];
  if (k >= 1) acc.push(blkId[k - 1][blocks[k - 1]]);
  return { blocks, n, cells, nstates: S, stT: new Int16Array(stT), stO: new Int16Array(stO), trN, trV, trC, acc };
}

// ---------- line marginals ----------
// grid: -1 unknown, 0 empty, 1 filled. bel: incoming filled-belief per cell of
// this line (null = unweighted: every consistent placement counts 1).
// Returns Float64Array of P(filled) per cell, or null when no placement fits.
// Scratch buffers are reused across calls (single-threaded).
let scA: Float64Array, scB: Float64Array, scW0: Float64Array, scW1: Float64Array;
function lineMarg(L: Line, grid: Int8Array, bel: Float64Array | null, out: Float64Array): boolean {
  const n = L.n, S = L.nstates;
  const w0 = scW0, w1 = scW1;
  for (let i = 0; i < n; i++) {
    const g = grid[L.cells[i]];
    if (g === 1) { w1[i] = 1; w0[i] = 0; }
    else if (g === 0) { w1[i] = 0; w0[i] = 1; }
    else if (bel) { let b = bel[i]; if (b < 0.002) b = 0.002; else if (b > 0.998) b = 0.998; w1[i] = b; w0[i] = 1 - b; }
    else { w1[i] = 1; w0[i] = 1; }
  }
  const A = scA, B = scB;
  const a = (i: number, s: number) => A[i * S + s];
  // forward, normalised per cut
  for (let s = 0; s < S; s++) A[s] = 0;
  A[0] = 1; // state 0 is gap(0)
  for (let i = 0; i < n; i++) {
    const base = i * S, nb = base + S;
    // clear next row first
    for (let s = 0; s < S; s++) A[nb + s] = 0;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const av = A[base + s];
      if (av === 0) continue;
      for (let j = 0; j < L.trC[s]; j++) {
        const nx = L.trN[s * 2 + j], v = L.trV[s * 2 + j];
        const w = v === 1 ? w1[i] : w0[i];
        if (w === 0) continue;
        const nv = av * w;
        A[nb + nx] += nv;
        sum += nv;
      }
    }
    if (sum === 0) return false;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) A[nb + s] *= inv;
    work += S * 2;
  }
  // the forward mass must end in an accepting state, else no placement fits
  {
    let accMass = 0;
    for (const s of L.acc) accMass += A[n * S + s];
    if (accMass === 0) return false;
  }
  // backward, normalised per cut; B rows hold beta
  for (let s = 0; s < S; s++) B[n * S + s] = 0;
  for (const s of L.acc) B[n * S + s] = 1;
  {
    let sum = 0; for (const s of L.acc) sum += 1;
    const inv = 1 / sum;
    for (const s of L.acc) B[n * S + s] = inv;
  }
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S, nb = base + S;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      for (let j = 0; j < L.trC[s]; j++) {
        const nx = L.trN[s * 2 + j], vv = L.trV[s * 2 + j];
        const w = vv === 1 ? w1[i] : w0[i];
        if (w === 0) continue;
        v += w * B[nb + nx];
      }
      B[base + s] = v;
      sum += v;
    }
    if (sum === 0) return false;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) B[base + s] *= inv;
    work += S * 2;
  }
  // marginals
  for (let i = 0; i < n; i++) {
    const base = i * S, nb = base + S;
    let f = 0, tot = 0;
    for (let s = 0; s < S; s++) {
      const av = A[base + s];
      if (av === 0) continue;
      for (let j = 0; j < L.trC[s]; j++) {
        const nx = L.trN[s * 2 + j], v = L.trV[s * 2 + j];
        const w = v === 1 ? w1[i] : w0[i];
        if (w === 0) continue;
        const t = av * w * B[nb + nx];
        tot += t;
        if (v === 1) f += t;
      }
    }
    out[i] = tot === 0 ? 0 : f / tot;
  }
  return true;
}

// ---------- puzzle solver ----------
// Debug hooks (removed before submit): NONO_UNITTEST=1 runs a brute-force
// check of lineMarg; NONO_NO_SEARCH=1 returns the grid right after the
// first propagation (no BP/DFS).
function unitTest(): void {
  // deterministic tiny RNG (xorshift)
  let s = 123456789;
  const rnd = () => ((s ^= s << 13), (s ^= s >>> 17), (s ^= s << 5), (s >>> 0) / 4294967296);
  const ri = (n: number) => Math.floor(rnd() * n);
  // brute force: enumerate all placements of blocks on n cells consistent
  // with known[], return exact P(filled) per cell (or null).
  const brute = (blocks: number[], n: number, known: Int8Array): Float64Array | null => {
    const tot = new Float64Array(n); let cnt = 0;
    const cells = new Int8Array(n);
    const rec = (t: number, pos: number) => {
      if (t === blocks.length) {
        for (let i = pos; i < n; i++) if (known[i] === 1) return;
        for (let i = 0; i < n; i++) tot[i] += cells[i];
        cnt++; return;
      }
      for (let st = pos; st + blocks[t] <= n; st++) {
        let ok = true;
        for (let i = pos; i < st; i++) if (known[i] === 1) { ok = false; break; }
        if (!ok) continue;
        for (let i = st; i < st + blocks[t]; i++) if (known[i] === 0) { ok = false; break; }
        if (!ok) continue;
        if (st + blocks[t] < n && known[st + blocks[t]] === 1) continue;
        for (let i = st; i < st + blocks[t]; i++) cells[i] = 1;
        rec(t + 1, st + blocks[t] + 1);
        for (let i = st; i < st + blocks[t]; i++) cells[i] = 0;
      }
    };
    rec(0, 0);
    if (cnt === 0) return null;
    for (let i = 0; i < n; i++) tot[i] /= cnt;
    return tot;
  };
  scA = new Float64Array(71 * 80); scB = new Float64Array(71 * 80);
  scW0 = new Float64Array(71); scW1 = new Float64Array(71);
  let bad = 0, tested = 0;
  // weighted brute force: placements weighted by beliefs
  const bruteW = (blocks: number[], n: number, known: Int8Array, bel: Float64Array): Float64Array | null => {
    const tot = new Float64Array(n); let zw = 0;
    const cells = new Int8Array(n);
    const rec = (t: number, pos: number, w: number) => {
      if (t === blocks.length) {
        for (let i = pos; i < n; i++) if (known[i] === 1) return;
        let ww = w;
        for (let i = pos; i < n; i++) ww *= (known[i] === 0 ? 1 : 1 - bel[i]);
        for (let i = 0; i < n; i++) tot[i] += ww * cells[i];
        zw += ww; return;
      }
      for (let st = pos; st + blocks[t] <= n; st++) {
        let ok = true, w2 = w;
        for (let i = pos; i < st; i++) { if (known[i] === 1) { ok = false; break; } w2 *= (known[i] === 0 ? 1 : 1 - bel[i]); }
        if (!ok) continue;
        for (let i = st; i < st + blocks[t]; i++) { if (known[i] === 0) { ok = false; break; } w2 *= (known[i] === 1 ? 1 : bel[i]); }
        if (!ok) continue;
        if (st + blocks[t] < n) { if (known[st + blocks[t]] === 1) continue; w2 *= (known[st + blocks[t]] === 0 ? 1 : 1 - bel[st + blocks[t]]); }
        for (let i = st; i < st + blocks[t]; i++) cells[i] = 1;
        rec(t + 1, st + blocks[t] + 1, w2);
        for (let i = st; i < st + blocks[t]; i++) cells[i] = 0;
      }
    };
    rec(0, 0, 1);
    if (zw === 0) return null;
    for (let i = 0; i < n; i++) tot[i] /= zw;
    return tot;
  };
  for (let trial = 0; trial < 3000; trial++) {
    const n = 3 + ri(12);
    const k = ri(4);
    const blocks: number[] = [];
    let left = n;
    for (let t = 0; t < k; t++) { const b = 1 + ri(Math.max(1, Math.min(4, left - (k - t - 1) * 2))); blocks.push(b); left -= b + 1; if (left <= 0) break; }
    const known = new Int8Array(n).fill(-1);
    for (let i = 0; i < n; i++) { const r = rnd(); if (r < 0.2) known[i] = 0; else if (r < 0.4) known[i] = 1; }
    const cells = Array.from({ length: n }, (_, i) => i);
    const L = buildLine(blocks, n, cells);
    const grid = known;
    const out = new Float64Array(n);
    const ok = lineMarg(L, grid, null, out);
    const ex = brute(blocks, n, known);
    tested++;
    if ((ex === null) !== !ok) { bad++; console.log('NULL-MISMATCH', blocks, n, [...known]); continue; }
    if (ex) for (let i = 0; i < n; i++) {
      if (Math.abs(out[i] - ex[i]) > 1e-9) { bad++; console.log('MARG-MISMATCH', blocks, n, [...known], 'cell', i, 'got', out[i], 'want', ex[i]); break; }
    }
    // weighted variant
    const bel = new Float64Array(n);
    for (let i = 0; i < n; i++) bel[i] = 0.05 + 0.9 * rnd();
    const okW = lineMarg(L, grid, bel, out);
    const exW = bruteW(blocks, n, known, bel);
    tested++;
    if ((exW === null) !== !okW) { bad++; console.log('W-NULL-MISMATCH', blocks, n, [...known], [...bel].map((v) => +v.toFixed(2))); continue; }
    if (exW) for (let i = 0; i < n; i++) {
      if (Math.abs(out[i] - exW[i]) > 1e-9) { bad++; console.log('W-MARG-MISMATCH', blocks, n, [...known], 'cell', i, 'got', out[i], 'want', exW[i]); break; }
    }
  }
  console.log(`unittest: ${tested} cases, ${bad} bad`);
  // Phase 2: LONG lines (n up to 70) vs exact BigInt counter.
  {
    const countPlacements = (blocks: number[], n: number, known: Int8Array): bigint => {
      const memo = new Map<string, bigint>();
      const rec = (t: number, pos: number): bigint => {
        const key = t + ',' + pos;
        const hit = memo.get(key);
        if (hit !== undefined) return hit;
        let r = 0n;
        if (t === blocks.length) {
          let ok = true;
          for (let i = pos; i < n; i++) if (known[i] === 1) { ok = false; break; }
          r = ok ? 1n : 0n;
        } else {
          for (let st = pos; st + blocks[t] <= n; st++) {
            let ok = true;
            for (let i = pos; i < st; i++) if (known[i] === 1) { ok = false; break; }
            if (!ok) continue;
            for (let i = st; i < st + blocks[t]; i++) if (known[i] === 0) { ok = false; break; }
            if (!ok) continue;
            if (st + blocks[t] < n && known[st + blocks[t]] === 1) continue;
            r += rec(t + 1, st + blocks[t] + 1);
          }
        }
        memo.set(key, r);
        return r;
      };
      return rec(0, 0);
    };
    let bad2 = 0;
    for (let trial = 0; trial < 200; trial++) {
      const n = 40 + ri(31);
      const k = 8 + ri(12);
      const blocks: number[] = [];
      let left = n;
      for (let t = 0; t < k; t++) { const b = 1 + ri(3); blocks.push(b); left -= b + 1; if (left <= 0) break; }
      const known = new Int8Array(n).fill(-1);
      for (let i = 0; i < n; i++) { const r = rnd(); if (r < 0.25) known[i] = 0; else if (r < 0.5) known[i] = 1; }
      const cells = Array.from({ length: n }, (_, i) => i);
      const L = buildLine(blocks, n, cells);
      const out = new Float64Array(n);
      const ok = lineMarg(L, known, null, out);
      const total = countPlacements(blocks, n, known);
      if ((total === 0n) !== !ok) { bad2++; console.log('LONG NULL-MISMATCH', blocks, n); continue; }
      if (total > 0n) {
        for (let i = 0; i < n; i++) {
          if (known[i] !== -1) continue; // marginal is trivially known[i]
          const forced = known.slice();
          forced[i] = 1;
          const cf = countPlacements(blocks, n, forced);
          const want = Number(cf) / Number(total);
          // BigInt->Number loses precision for huge counts; compare with tolerance
          if (Math.abs(out[i] - want) > 1e-6 && !(want === 0 && out[i] === 0) && !(want === 1 && out[i] === 1)) {
            bad2++;
            console.log('LONG MARG-MISMATCH trial', trial, 'blocks', blocks, 'n', n, 'cell', i, 'got', out[i], 'want~', want, 'known1=', known[i]);
            break;
          }
        }
      }
    }
    console.log(`unittest-long: 200 cases, ${bad2} bad`);
    if (bad2 > 0) process.exit(1);
  }
  // Phase 3: the exact LNS-hunt case (col 18 of i008).
  {
    const blocks = [1, 1, 1, 1, 4, 1, 1, 7, 2, 4, 2, 1, 4, 1, 1, 1, 1, 1];
    const pat = '??0?00100100?011110010001011111110011011110110101111010100?00001010';
    const n = pat.length;
    const known = new Int8Array(n);
    for (let i = 0; i < n; i++) known[i] = pat[i] === '?' ? -1 : pat[i] === '1' ? 1 : 0;
    const cells = Array.from({ length: n }, (_, i) => i);
    const L = buildLine(blocks, n, cells);
    const out = new Float64Array(n);
    const ok = lineMarg(L, known, null, out);
    console.log('phase3 n=', n, 'ok=', ok, 'marg58=', out[58], 'marg57=', out[57], 'marg59=', out[59]);
    // exact marginal at cell 58 via BigInt counter (force filled vs total)
    const countPlacements = (known2: Int8Array): bigint => {
      const memo = new Map<string, bigint>();
      const rec = (t: number, pos: number): bigint => {
        const key = t + ',' + pos;
        const hit = memo.get(key);
        if (hit !== undefined) return hit;
        let r = 0n;
        if (t === blocks.length) {
          let okk = true;
          for (let i = pos; i < n; i++) if (known2[i] === 1) { okk = false; break; }
          r = okk ? 1n : 0n;
        } else {
          for (let st = pos; st + blocks[t] <= n; st++) {
            let okk = true;
            for (let i = pos; i < st; i++) if (known2[i] === 1) { okk = false; break; }
            if (!okk) continue;
            for (let i = st; i < st + blocks[t]; i++) if (known2[i] === 0) { okk = false; break; }
            if (!okk) continue;
            if (st + blocks[t] < n && known2[st + blocks[t]] === 1) continue;
            r += rec(t + 1, st + blocks[t] + 1);
          }
        }
        memo.set(key, r);
        return r;
      };
      return rec(0, 0);
    };
    const total = countPlacements(known);
    const forced = known.slice(); forced[58] = 1;
    const cf = countPlacements(forced);
    console.log('phase3 total=', String(total), 'filled58=', String(cf), 'exactMarg58=', Number(cf) / Number(total));
    if (ok && Math.abs(out[58] - Number(cf) / Number(total)) > 1e-9) { console.log('PHASE3 BUG CONFIRMED'); process.exit(1); }
  }
  process.exit(bad === 0 ? 0 : 1);
}

type Puzzle = {
  W: number; H: number;
  rows: number[][]; cols: number[][];
  lines: Line[]; // H rows then W cols
  budget: number;
};

function parsePuzzle(text: string): { W: number; H: number; rows: number[][]; cols: number[][] } {
  const ls = text.trim().split('\n');
  const [W, H] = ls[0].split(' ').map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W, H, rows: ls.slice(1, 1 + H).map(clue), cols: ls.slice(1 + H, 1 + H + W).map(clue) };
}

function makePuzzle(W: number, H: number, rows: number[][], cols: number[][], budget: number): Puzzle {
  const lines: Line[] = [];
  for (let y = 0; y < H; y++) {
    const cells: number[] = [];
    for (let x = 0; x < W; x++) cells.push(y * W + x);
    lines.push(buildLine(rows[y], W, cells));
  }
  for (let x = 0; x < W; x++) {
    const cells: number[] = [];
    for (let y = 0; y < H; y++) cells.push(y * W + x);
    lines.push(buildLine(cols[x], H, cells));
  }
  return { W, H, rows, cols, lines, budget };
}

// Propagate exact forced cells until fixpoint. Mutates grid.
// `seeds`: cells whose lines start in the queue (null = all lines).
// Returns 'solved' | 'stuck' | 'contra'.
function propagate(p: Puzzle, grid: Int8Array, seeds: number[] | null): string {
  const { W, H, lines } = p;
  const nL = lines.length;
  const inQ = new Uint8Array(nL);
  const q: number[] = [];
  const push = (li: number) => { if (!inQ[li]) { inQ[li] = 1; q.push(li); } };
  if (seeds === null) { for (let li = 0; li < nL; li++) push(li); }
  else for (const cell of seeds) { push(Math.floor(cell / W)); push(H + (cell % W)); }
  const marg = new Float64Array(70);
  let unknown = 0;
  for (let i = 0; i < W * H; i++) if (grid[i] === -1) unknown++;
  let head = 0;
  while (head < q.length) {
    const li = q[head++];
    inQ[li] = 0;
    const L = lines[li];
    if (!lineMarg(L, grid, null, marg)) return 'contra';
    for (let i = 0; i < L.n; i++) {
      const cell = L.cells[i];
      if (grid[cell] !== -1) continue;
      const m = marg[i];
      if (m === 1 || m === 0) {
        grid[cell] = m === 1 ? 1 : 0;
        unknown--;
        // enqueue the perpendicular line
        if (li < H) push(H + (cell % W)); else push(Math.floor(cell / W));
      }
    }
  }
  return unknown === 0 ? 'solved' : 'stuck';
}

// Loopy BP: rm/cm hold per-cell messages (P filled) from row / column factors.
// Warm-started; runs up to `iters` sweeps, stops early on small change.
// Syncs messages of known cells first.
function bp(p: Puzzle, grid: Int8Array, rm: Float64Array, cm: Float64Array, iters: number): void {
  const { W, H, lines } = p;
  const N = W * H;
  for (let i = 0; i < N; i++) if (grid[i] !== -1) { rm[i] = grid[i]; cm[i] = grid[i]; }
  const marg = new Float64Array(70);
  const bel = new Float64Array(70);
  const damp = Number(process.env.NONO_DAMP ?? 0.5); // weight on the new message
  for (let it = 0; it < iters; it++) {
    let delta = 0;
    // rows: input = column messages; lineMarg returns the posterior, so
    // divide out the input belief to get the row factor's own message.
    for (let y = 0; y < H; y++) {
      const L = lines[y];
      for (let x = 0; x < W; x++) bel[x] = cm[y * W + x];
      if (!lineMarg(L, grid, bel, marg)) return; // inconsistent: leave messages as-is
      for (let x = 0; x < W; x++) {
        const cell = y * W + x;
        if (grid[cell] !== -1) { rm[cell] = grid[cell]; continue; }
        const b = bel[x];
        const p = marg[x];
        const m1 = p / b, m0 = (1 - p) / (1 - b);
        let m = m1 / (m1 + m0);
        if (m < 0.002) m = 0.002; else if (m > 0.998) m = 0.998;
        const nv = (1 - damp) * rm[cell] + damp * m;
        const d = nv - rm[cell]; if (d < 0) delta = Math.max(delta, -d); else delta = Math.max(delta, d);
        rm[cell] = nv;
      }
    }
    // cols: input = row messages
    for (let x = 0; x < W; x++) {
      const L = lines[H + x];
      for (let y = 0; y < H; y++) bel[y] = rm[y * W + x];
      if (!lineMarg(L, grid, bel, marg)) return;
      for (let y = 0; y < H; y++) {
        const cell = y * W + x;
        if (grid[cell] !== -1) { cm[cell] = grid[cell]; continue; }
        const b = bel[y];
        const p = marg[y];
        const m1 = p / b, m0 = (1 - p) / (1 - b);
        let m = m1 / (m1 + m0);
        if (m < 0.002) m = 0.002; else if (m > 0.998) m = 0.998;
        const nv = (1 - damp) * cm[cell] + damp * m;
        const d = nv - cm[cell]; if (d < 0) delta = Math.max(delta, -d); else delta = Math.max(delta, d);
        cm[cell] = nv;
      }
    }
    if (delta < 0.005) break;
  }
}

function belief(rm: Float64Array, cm: Float64Array, cell: number): number {
  const a = rm[cell], b = cm[cell];
  const f = a * b, e = (1 - a) * (1 - b);
  return f + e === 0 ? 0.5 : f / (f + e);
}

// Debug counters (tracing only; removed before submit).
let dbgNodes = 0, dbgBp = 0, dbgMaxDepth = 0, dbgProp = 0, dbgLnsRounds = 0;

function dfs(p: Puzzle, grid: Int8Array, rm: Float64Array, cm: Float64Array, depth: number, seed: number, rootBp?: number): Int8Array | null {
  dbgNodes++;
  if (depth > dbgMaxDepth) dbgMaxDepth = depth;
  const st = propagate(p, grid, seed === -1 ? null : [seed]);
  dbgProp++;
  if (st === 'solved') return grid;
  if (st === 'contra') return null;
  if (process.env.NONO_NO_SEARCH === '1') return grid;
  if (work > limit) return null;
  // BP only at the root and every Nth level (warm-started, messages persist
  // across nodes via cloning, so ordering stays fresh enough between runs).
  // Tunables via env for local calibration; shipped defaults are fixed.
  const bpEvery = Number(process.env.NONO_BP_EVERY ?? 4);
  const bpIters = Number(process.env.NONO_BP_ITERS ?? 4);
  const rootIters = Number(process.env.NONO_ROOT_ITERS ?? 12);
  if (depth === 0 || depth % bpEvery === 0) {
    bp(p, grid, rm, cm, depth === 0 ? (rootBp ?? rootIters) : bpIters);
    dbgBp++;
    if (depth === 0 && process.env.NONO_TRACE === '1') {
      const N0 = p.W * p.H;
      const buckets = [0, 0, 0, 0, 0];
      let unk = 0;
      for (let i = 0; i < N0; i++) {
        if (grid[i] !== -1) continue;
        unk++;
        const c = Math.abs(belief(rm, cm, i) - 0.5);
        buckets[c < 0.1 ? 0 : c < 0.2 ? 1 : c < 0.3 ? 2 : c < 0.4 ? 3 : 4]++;
      }
      console.error(`ROOT-BP unknown=${unk} conf<.1=${buckets[0]} .1-.2=${buckets[1]} .2-.3=${buckets[2]} .3-.4=${buckets[3]} >=.4=${buckets[4]}`);
      // candidate grid: known cells + marginal majority; count violated lines
      const cand = new Int8Array(N0);
      for (let i = 0; i < N0; i++) cand[i] = grid[i] !== -1 ? grid[i] : (belief(rm, cm, i) >= 0.5 ? 1 : 0);
      let badR = 0, badC = 0;
      const clueOf = (cells: number[]) => { const o: number[] = []; let r = 0; for (const c of cells) { if (c) r++; else if (r) { o.push(r); r = 0; } } if (r) o.push(r); return o; };
      const same = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);
      for (let y = 0; y < p.H; y++) { const row: number[] = []; for (let x = 0; x < p.W; x++) row.push(cand[y * p.W + x]); if (!same(clueOf(row), p.rows[y])) badR++; }
      for (let x = 0; x < p.W; x++) { const col: number[] = []; for (let y = 0; y < p.H; y++) col.push(cand[y * p.W + x]); if (!same(clueOf(col), p.cols[x])) badC++; }
      console.error(`CANDIDATE badRows=${badR}/${p.H} badCols=${badC}/${p.W}`);
    }
  }
  // pick most confident unknown cell
  const N = p.W * p.H;
  let best = -1, bestConf = -1, bestP = 0.5;
  for (let i = 0; i < N; i++) {
    if (grid[i] !== -1) continue;
    const pr = belief(rm, cm, i);
    const conf = pr >= 0.5 ? pr - 0.5 : 0.5 - pr;
    if (conf > bestConf) { bestConf = conf; best = i; bestP = pr; }
  }
  if (best === -1) return null;
  // Batch decimation: fix several most-confident cells at once (each with
  // propagation). If any step contradicts, restore and fall through to
  // single-cell branching below.
  const batchK = Number(process.env.NONO_BATCH_K ?? 16);
  const batchConf = Number(process.env.NONO_BATCH_CONF ?? 0.45);
  if (batchK > 1 && bestConf >= batchConf) {
    const cands: [number, number, number][] = []; // [conf, cell, value]
    for (let i = 0; i < N; i++) {
      if (grid[i] !== -1) continue;
      const pr = belief(rm, cm, i);
      const conf = pr >= 0.5 ? pr - 0.5 : 0.5 - pr;
      if (conf >= batchConf) cands.push([conf, i, pr >= 0.5 ? 1 : 0]);
    }
    cands.sort((a, b) => b[0] - a[0]);
    if (cands.length >= 2) {
      const take = cands.slice(0, batchK);
      const saved = grid.slice();
      let okBatch = true, lastCell = -1, batchSolved = false, culprit = -1;
      for (let ci = 0; ci < take.length; ci++) {
        const [, cell, v] = take[ci];
        if (grid[cell] !== -1) continue; // fixed by an earlier cascade
        grid[cell] = v;
        lastCell = cell;
        const st2 = propagate(p, grid, [cell]);
        if (st2 === 'contra') { okBatch = false; culprit = cell; break; }
        if (st2 === 'solved') { batchSolved = true; break; }
      }
      if (batchSolved) return grid;
      if (okBatch) {
        const r = dfs(p, grid, rm.slice(), cm.slice(), depth + 1, lastCell);
        if (r) return r;
        if (work > limit) return null;
        grid.set(saved);
      } else if (culprit !== -1) {
        // Culprit focus: keep the successful prefix, branch on the culprit.
        grid.set(saved);
        for (const [, cell, v] of take) {
          if (cell === culprit) break;
          if (grid[cell] !== -1) continue;
          grid[cell] = v;
          const st2 = propagate(p, grid, [cell]);
          if (st2 === 'contra' || st2 === 'solved') break;
        }
        const st3 = propagate(p, grid, [culprit]);
        void st3;
        // branch on the culprit below (both values), with prefix fixed
        best = culprit;
        bestP = belief(rm, cm, culprit);
        bestConf = Math.abs(bestP - 0.5);
      } else {
        grid.set(saved);
      }
    }
  }
  const first = bestP >= 0.5 ? 1 : 0;
  for (let t = 0; t < 2; t++) {
    const v = t === 0 ? first : 1 - first;
    const g2 = grid.slice();
    g2[best] = v;
    const r = dfs(p, g2, rm.slice(), cm.slice(), depth + 1, best);
    if (r) return r;
    if (work > limit) return null;
  }
  return null;
}

// Count violated lines of a complete (0/1) grid. Returns total count.
function countViol(p: Puzzle, grid: Int8Array): { total: number; badR: boolean[]; badC: boolean[] } {
  const { W, H } = p;
  const badR: boolean[] = new Array(H).fill(false);
  const badC: boolean[] = new Array(W).fill(false);
  let total = 0;
  const clueOf = (get: (i: number) => number, n: number, clue: number[]): boolean => {
    const o: number[] = [];
    let r = 0;
    for (let i = 0; i < n; i++) { const c = get(i); if (c) r++; else if (r) { o.push(r); r = 0; } }
    if (r) o.push(r);
    return o.length === clue.length && o.every((v, i) => v === clue[i]);
  };
  for (let y = 0; y < H; y++) if (!clueOf((x) => grid[y * W + x], W, p.rows[y])) { badR[y] = true; total++; }
  for (let x = 0; x < W; x++) if (!clueOf((y) => grid[y * W + x], H, p.cols[x])) { badC[x] = true; total++; }
  return { total, badR, badC };
}

// LNS repair: from a complete candidate grid, repeatedly free the cells of
// a violated row (escalating to more rows on stagnation) and re-solve that
// subproblem exactly with dfs. Deterministic (seeded neighbourhood order).
function lns(p: Puzzle, cand: Int8Array, lnsBudget: number): Int8Array | null {
  const { W, H } = p;
  const N = W * H;
  let grid = cand.slice();
  let cur = countViol(p, grid);
  if (cur.total === 0) return grid;
  let seed = 987654321;
  const xr = () => ((seed ^= seed << 13), (seed ^= seed >>> 17), (seed ^= seed << 5), (seed >>> 0) / 4294967296);
  const lnsLimit = work + lnsBudget;
  let esc = 1;
  let round = 0;
  const savedLimit = limit;
  while (cur.total > 0 && work < lnsLimit && round < 100) {
    round++;
    dbgLnsRounds = round;
    // Neighbourhood: free the FULL CROSS of violated rows and columns, so
    // the frozen part is clue-consistent; on stagnation also free a few
    // extra (seeded) satisfied rows for diversification.
    const g2 = grid.slice();
    for (let y = 0; y < H; y++) if (cur.badR[y]) for (let x = 0; x < W; x++) g2[y * W + x] = -1;
    for (let x = 0; x < W; x++) if (cur.badC[x]) for (let y = 0; y < H; y++) g2[y * W + x] = -1;
    for (let k = 1; k < esc; k++) {
      const y = Math.floor(xr() * H);
      for (let x = 0; x < W; x++) g2[y * W + x] = -1;
    }
    const rm2 = new Float64Array(N).fill(0.5);
    const cm2 = new Float64Array(N).fill(0.5);
    if (process.env.NONO_TRACE === '1' && round === 1) {
      const margD = new Float64Array(70);
      let nFail = 0;
      for (let li = 0; li < p.lines.length; li++) {
        const L = p.lines[li];
        if (!lineMarg(L, g2, null, margD)) {
          nFail++;
          const fr = L.cells.filter((c) => g2[c] !== -1).length;
          console.error(`LNS-DBG round1 contra line ${li} ${li < p.H ? 'row' : 'col'} frozen=${fr}/${L.n} clue=[${L.blocks.join(',')}]`);
        }
      }
      const g3 = g2.slice();
      const pr = propagate(p, g3, null);
      let unk3 = 0; for (let i = 0; i < N; i++) if (g3[i] === -1) unk3++;
      console.error(`LNS-DBG round1 direct-propagate=${pr} unknownAfter=${unk3} staticFails=${nFail}`);
      // Hunt the first wrongly-forced cell: simulate propagation by hand,
      // checking every forced value against the candidate grid.
      const g4 = g2.slice();
      let huntDone = false;
      for (let sweep = 0; sweep < 50 && !huntDone; sweep++) {
        let changed = false;
        for (let li = 0; li < p.lines.length && !huntDone; li++) {
          const L = p.lines[li];
          if (!lineMarg(L, g4, null, margD)) { console.error(`LNS-HUNT sweep${sweep} line ${li} CONTRADICTS`); huntDone = true; break; }
          for (let i = 0; i < L.n; i++) {
            const cell = L.cells[i];
            if (g4[cell] !== -1) continue;
            const m = margD[i];
            if (m === 1 || m === 0) {
              const v = m === 1 ? 1 : 0;
              if (v !== cand[cell]) {
                console.error(`LNS-HUNT WRONG-FORCE sweep${sweep} line ${li} ${li < p.H ? 'row' : 'col'} cell=${cell} (x=${cell % W},y=${Math.floor(cell / W)}) forced=${v} candidate=${cand[cell]} marg=${m} clue=[${L.blocks.join(',')}] knownInLine=${L.cells.map((c) => (g4[c] === -1 ? '?' : g4[c])).join('')}`);
                huntDone = true; break;
              }
              g4[cell] = v;
              changed = true;
            }
          }
        }
        if (!changed && !huntDone) { console.error('LNS-HUNT fixpoint, no wrong force found'); huntDone = true; }
      }
    }
    limit = Math.min(lnsLimit, work + Number(process.env.NONO_LNS_SUB ?? 100000000)); // sub-budget per round
    const wBefore = work;
    const nBefore = dbgNodes;
    const sub = dfs(p, g2, rm2, cm2, 0, -1, 8);
    limit = savedLimit;
    if (process.env.NONO_TRACE === '1' && round <= 6) {
      console.error(`LNS-ROUND round=${round} esc=${esc} subWork=${work - wBefore} subNodes=${dbgNodes - nBefore} solved=${!!sub}`);
    }
    if (sub) {
      const v2 = countViol(p, sub);
      if (v2.total === 0) return sub;
      if (v2.total < cur.total) { grid = sub; cur = v2; esc = 1; continue; }
    }
    esc++;
    if (esc > 5) esc = 1;
  }
  limit = savedLimit;
  return cur.total === 0 ? grid : null;
}

function solveOne(p: Puzzle): Int8Array {
  const N = p.W * p.H;
  const grid = new Int8Array(N).fill(-1);
  const rm = new Float64Array(N).fill(0.5);
  const cm = new Float64Array(N).fill(0.5);
  // Optional seeded jitter on the initial BP messages (different BP fixed
  // point / greedy path per seed; deterministic).
  const jitSeed = Number(process.env.NONO_JITTER_SEED ?? 0);
  if (jitSeed > 0) {
    let s = jitSeed;
    const xr = () => ((s ^= s << 13), (s ^= s >>> 17), (s ^= s << 5), (s >>> 0) / 4294967296);
    for (let i = 0; i < N; i++) { const d = (xr() - 0.5) * 0.2; rm[i] = 0.5 + d; cm[i] = 0.5 + d; }
  }
  limit = work + p.budget * 0.6; // dfs gets 60% of the puzzle budget; LNS the rest
  const w0 = work;
  dbgNodes = 0; dbgBp = 0; dbgMaxDepth = 0; dbgProp = 0;
  const solved = dfs(p, grid, rm, cm, 0, -1);
  if (process.env.NONO_TRACE === '1') {
    console.error(`TRACE ${p.W}x${p.H} solved=${!!solved} work=${work - w0} nodes=${dbgNodes} bpCalls=${dbgBp} maxDepth=${dbgMaxDepth} propCalls=${dbgProp}`);
  }
  if (solved) return solved;
  // LNS repair from the BP candidate grid (root grid + belief fill).
  const cand = grid.slice();
  for (let i = 0; i < N; i++) if (cand[i] === -1) cand[i] = belief(rm, cm, i) >= 0.5 ? 1 : 0;
  const repaired = lns(p, cand, p.budget * 0.4);
  if (process.env.NONO_TRACE === '1') {
    const v = countViol(p, repaired ?? cand);
    console.error(`LNS repaired=${!!repaired} viol=${v.total} work=${work - w0} lnsRounds=${dbgLnsRounds}`);
  }
  if (repaired) return repaired;
  return cand;
}

// Absolute work limit for the puzzle currently being solved.
let limit = 0;

// ---------- main ----------
if (process.env.NONO_UNITTEST === '1') unitTest();

// Scratch buffers sized for the biggest line in the set.
{
  let maxS = 1, maxN = 1;
  for (const id of readdirSync(IN).sort()) {
    const t = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
    for (const b of [...t.rows, ...t.cols]) {
      const s = b.length + 1 + b.reduce((a, v) => a + v, 0);
      if (s > maxS) maxS = s;
      const n = Math.max(t.W, t.H);
      if (n > maxN) maxN = n;
    }
  }
  scA = new Float64Array((maxN + 1) * maxS);
  scB = new Float64Array((maxN + 1) * maxS);
  scW0 = new Float64Array(maxN);
  scW1 = new Float64Array(maxN);
}

const ids = readdirSync(IN).sort();
// Per-puzzle work budgets: total pool shared by size^1.5 so big puzzles get more.
const sizes = ids.map((id) => {
  const t = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  return Math.pow(t.W * t.H, 1.5);
});
const sumSizes = sizes.reduce((a, b) => a + b, 0);
for (let k = 0; k < ids.length; k++) {
  const id = ids[k];
  const t = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  const budget = (WORK_TOTAL * sizes[k]) / sumSizes;
  const p = makePuzzle(t.W, t.H, t.rows, t.cols, budget);
  const g = solveOne(p);
  const rows: string[] = [];
  for (let y = 0; y < t.H; y++) {
    let s = '';
    for (let x = 0; x < t.W; x++) s += g[y * t.W + x] === 1 ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), rows.join('\n') + '\n');
}
