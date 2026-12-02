// Verify one solution.txt against its puzzle.txt (same rule as kit checker).
import { readFileSync } from 'node:fs';
const [puzPath, solPath] = process.argv.slice(2);
const ls = readFileSync(puzPath, 'utf8').trim().split('\n');
const [W, H] = ls[0].split(' ').map(Number);
const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
const rows = ls.slice(1, 1 + H).map(clue);
const cols = ls.slice(1 + H, 1 + H + W).map(clue);
const lines = readFileSync(solPath, 'utf8').split('\n');
if (lines.at(-1) === '') lines.pop();
const clueOf = (cells) => { const o = []; let r = 0; for (const c of cells) { if (c) r++; else if (r) { o.push(r); r = 0; } } if (r) o.push(r); return o; };
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
let badR = 0, badC = 0;
for (let y = 0; y < H; y++) { const g = [...lines[y]].map((c) => c === '#'); if (!same(clueOf(g), rows[y])) badR++; }
for (let x = 0; x < W; x++) { const g = []; for (let y = 0; y < H; y++) g.push(lines[y][x] === '#'); if (!same(clueOf(g), cols[x])) badC++; }
console.log(`${badR === 0 && badC === 0 ? 'SOLVED' : 'FAIL'} badRows=${badR} badCols=${badC}`);
process.exit(badR === 0 && badC === 0 ? 0 : 1);
