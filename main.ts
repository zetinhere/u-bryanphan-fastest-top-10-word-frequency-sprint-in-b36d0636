// Fastest Top-10 Word Frequency Sprint in Node.
//
// Input:  the only file in $MAKEFUN_INPUT_DIR (fallback /input), <id>.in,
//         ASCII lowercase words (a-z) separated by whitespace.
// Output: $MAKEFUN_OUTPUT_DIR (fallback /output), <id>.out, the ten most
//         frequent words as "<word> <count>", count descending, then word
//         ascending bytewise. Fewer than ten distinct words: all of them.
//
// Counting strategy, chosen so the hot loop allocates nothing per word:
//  - Words of up to 11 letters are packed into one exact integer: digits
//    1..26 in base 27, then scaled by 27^(11-length). The packed key is
//    below 27^11 < 2^53, so a double holds it exactly, distinct words get
//    distinct keys, and numeric order of keys is exactly lexicographic
//    order of words (the zero padding makes a prefix sort first).
//  - Packed keys live in a custom open-addressing hash table over typed
//    arrays (Float64Array keys, Int32Array counts), grown at load 3/8.
//    No string is built and no Map entry is touched for a short word.
//  - Words longer than 11 letters (rare outside the long-word test) go
//    through a Map keyed by the word itself, so hash collisions between
//    different long words can never merge their counts.
//  - If a sample of the input shows very long words on average, the byte
//    loop would spend most of its time inside a few huge words; then the
//    whole text is split natively and counted in that same Map instead.
//    Both paths count exactly the same words; the sample only picks the
//    faster one for the shape of text at hand.
// Selection never sorts every distinct word: one pass finds the 10th
// highest count, a second pass keeps the words above it plus the
// lexicographically smallest words tied at it.

// require, not import: an ESM main.ts pays a reparse of the file on every
// run, which is pure CPU against the clock.
const { readdirSync, readFileSync, writeFileSync } = require('node:fs');

const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';

let inName = '';
for (const f of readdirSync(inDir)) {
  if (f.endsWith('.in')) { inName = f; break; }
}
const buf = readFileSync(inDir + '/' + inName);
const bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.length);
const n = bytes.length;

// 27^0 .. 27^10, for padding a packed word to 11 digits.
const POW27 = [1, 27, 729, 19683, 531441, 14348907, 387420489,
  10460353203, 282429536481, 7625597484987, 205891132094649];

// Hash table of packed short words.
let size = 8192;
while (size < 131072 && size * 16 < n) size *= 2;
let shift = 32 - Math.log2(size);
let keys = new Float64Array(size);
let counts = new Int32Array(size);
let occupied = new Int32Array(size); // slot indexes, in insertion order
let nOccupied = 0;

const longCounts = new Map(); // word (12+ letters) -> count

function grow() {
  const oldKeys = keys, oldCounts = counts, oldOccupied = occupied;
  size *= 2;
  shift -= 1;
  keys = new Float64Array(size);
  counts = new Int32Array(size);
  occupied = new Int32Array(size);
  for (let j = 0; j < nOccupied; j++) {
    const oldIdx = oldOccupied[j];
    const key = oldKeys[oldIdx];
    let idx = Math.imul(key | 0, 2654435761) >>> shift;
    while (keys[idx] !== 0) idx = (idx + 1) & (size - 1);
    keys[idx] = key;
    counts[idx] = oldCounts[oldIdx];
    occupied[j] = idx;
  }
}

// Record one finished word: packed `code` of `len` letters ending at `end`.
function emit(code, len, end) {
  if (len <= 11) {
    const key = code * POW27[11 - len];
    let idx = Math.imul(key | 0, 2654435761) >>> shift;
    for (;;) {
      const k = keys[idx];
      if (k === key) { counts[idx]++; return; }
      if (k === 0) {
        if (nOccupied * 8 >= size * 3) { // keep the load under 3/8
          grow();
          idx = Math.imul(key | 0, 2654435761) >>> shift;
          while (keys[idx] !== 0) idx = (idx + 1) & (size - 1);
        }
        keys[idx] = key;
        counts[idx] = 1;
        occupied[nOccupied++] = idx;
        return;
      }
      idx = (idx + 1) & (size - 1);
    }
  } else {
    const word = buf.toString('latin1', end - len, end);
    const c = longCounts.get(word);
    longCounts.set(word, c === undefined ? 1 : c + 1);
  }
}

// Sample the first bytes: if words average over 16 letters, native
// splitting beats the byte loop (which would crawl through huge words).
let longWords = false;
if (n > 65536) {
  const sample = Math.min(n, 8192);
  let letters = 0, words = 0, inWord = false;
  for (let i = 0; i < sample; i++) {
    if (((bytes[i] - 97) >>> 0) < 26) {
      letters++;
      if (!inWord) { words++; inWord = true; }
    } else {
      inWord = false;
    }
  }
  longWords = words > 0 && letters > words * 16;
}

if (longWords) {
  const parts = buf.toString('latin1').split(/[^a-z]+/);
  for (let i = 0; i < parts.length; i++) {
    const word = parts[i];
    if (word) {
      const c = longCounts.get(word);
      longCounts.set(word, c === undefined ? 1 : c + 1);
    }
  }
} else {
  // Single scan over the bytes. `code` keeps multiplying past 11 letters
  // and loses exactness there, which is fine: such words take the Map
  // path and their code is never read.
  let code = 0;
  let len = 0;
  for (let i = 0; i < n; i++) {
    const d = bytes[i] - 97; // 'a' -> 0 .. 'z' -> 25; else wraps out
    if ((d >>> 0) < 26) {
      code = code * 27 + d + 1;
      len++;
    } else if (len !== 0) {
      emit(code, len, i);
      code = 0;
      len = 0;
    }
  }
  if (len !== 0) emit(code, len, n);
}

// Decode a packed key back to its word (only done for answer candidates).
function decode(key) {
  while (key % 27 === 0) key /= 27; // strip the zero padding
  let word = '';
  while (key > 0) {
    const digit = key % 27;
    word = String.fromCharCode(96 + digit) + word;
    key = (key - digit) / 27;
  }
  return word;
}

let out = '';
const distinct = nOccupied + longCounts.size;
if (distinct > 0) {
  // Pass 1: the ten highest counts (with multiplicity per distinct word).
  const topCounts = [];
  for (let j = 0; j < nOccupied; j++) {
    const c = counts[occupied[j]];
    if (topCounts.length === 10 && c <= topCounts[9]) continue;
    let t = topCounts.length;
    while (t > 0 && topCounts[t - 1] < c) t--;
    topCounts.splice(t, 0, c);
    if (topCounts.length > 10) topCounts.length = 10;
  }
  for (const c of longCounts.values()) {
    if (topCounts.length === 10 && c <= topCounts[9]) continue;
    let t = topCounts.length;
    while (t > 0 && topCounts[t - 1] < c) t--;
    topCounts.splice(t, 0, c);
    if (topCounts.length > 10) topCounts.length = 10;
  }
  const threshold = topCounts[topCounts.length - 1];

  // Pass 2: every word above the threshold, plus the smallest tied words.
  const winners = []; // [count, word]
  const tieKeys = []; // smallest packed keys at the threshold, ascending
  const tieLong = []; // smallest long words at the threshold, ascending
  let above = 0;
  for (let j = 0; j < nOccupied; j++) {
    const idx = occupied[j];
    const c = counts[idx];
    if (c > threshold) {
      above++;
      winners.push([c, decode(keys[idx])]);
    } else if (c === threshold) {
      const key = keys[idx];
      if (tieKeys.length < 10 || key < tieKeys[tieKeys.length - 1]) {
        let t = tieKeys.length;
        while (t > 0 && tieKeys[t - 1] > key) t--;
        tieKeys.splice(t, 0, key);
        if (tieKeys.length > 10) tieKeys.length = 10;
      }
    }
  }
  for (const [word, c] of longCounts) {
    if (c > threshold) {
      above++;
      winners.push([c, word]);
    } else if (c === threshold) {
      if (tieLong.length < 10 || word < tieLong[tieLong.length - 1]) {
        let t = tieLong.length;
        while (t > 0 && tieLong[t - 1] > word) t--;
        tieLong.splice(t, 0, word);
        if (tieLong.length > 10) tieLong.length = 10;
      }
    }
  }

  // Merge the two tied lists (both ascending) and take what places remain.
  const need = Math.min(10 - above, tieKeys.length + tieLong.length);
  let a = 0, b = 0;
  for (let taken = 0; taken < need; taken++) {
    const shortWord = a < tieKeys.length ? decode(tieKeys[a]) : null;
    if (b >= tieLong.length || (shortWord !== null && shortWord < tieLong[b])) {
      winners.push([threshold, shortWord]);
      a++;
    } else {
      winners.push([threshold, tieLong[b]]);
      b++;
    }
  }

  winners.sort((x, y) => y[0] - x[0] || (x[1] < y[1] ? -1 : 1));
  out = winners.map((w) => w[1] + ' ' + w[0]).join('\n') + '\n';
}

writeFileSync(outDir + '/' + inName.slice(0, -3) + '.out', out);
