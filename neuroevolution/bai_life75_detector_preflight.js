"use strict";

const assert = require("node:assert/strict");
const profiles = ["stationary", "hotspot", "global", "partial"];
const modes = ["pooled", "breadth"];
const windows = { size: 128, step: 16, shift: 256, length: 512 };

function rng(seed) {
  let x = seed >>> 0;
  return () => {
    x = (x + 0x6d2b79f5) >>> 0;
    let z = x;
    z = Math.imul(z ^ (z >>> 15), z | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

function draws(seed) {
  const rand = rng(seed);
  const local = Array.from({ length: 15 }, (_, i) => i + 1);
  for (let i = local.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [local[i], local[j]] = [local[j], local[i]];
  }
  return {
    partial: new Set([0, ...local.slice(0, 3)]),
    tape: Array.from({ length: windows.length }, () => ({
      id: rand() < 0.5 ? 0 : 1 + Math.floor(rand() * 15),
      u: rand()
    }))
  };
}

function detect(stream) {
  const out = Object.fromEntries(modes.map(m => [m, { pre: null, post: null }]));
  for (let n = windows.size; n <= stream.length; n += windows.step) {
    const hits = Array(16).fill(0);
    const scores = Array(16).fill(0);
    for (let j = n - windows.size; j < n; j++) {
      const o = stream[j];
      hits[o.id]++;
      scores[o.id] += o.agrees ? Math.log(0.30 / 0.75) : Math.log(0.70 / 0.25);
    }
    const pooled = scores.reduce((s, v) => s + v, 0) > 8;
    const spread = scores.filter((v, i) => hits[i] >= 3 && v > 0).length;
    const part = n <= windows.shift ? "pre" : "post";
    if (pooled) out.pooled[part] ??= n;
    if (pooled && spread >= 4) out.breadth[part] ??= n;
  }
  return out;
}

function proportion(k, n) {
  const p = k / n, z2 = 1.96 ** 2, d = 1 + z2 / n;
  const center = (p + z2 / (2 * n)) / d;
  const half = 1.96 * Math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / d;
  return { k, n, p, ci95: [Math.max(0, center - half), Math.min(1, center + half)] };
}

function median(xs) {
  if (!xs.length) return null;
  const sorted = xs.slice().sort((a, b) => a - b);
  return (sorted[Math.floor((xs.length - 1) / 2)] + sorted[Math.ceil((xs.length - 1) / 2)]) / 2;
}

function fixtures() {
  const tape = Array.from({ length: 128 }, () => ({ id: 0, agrees: false }));
  assert.equal(detect(tape).pooled.pre, 128);
  assert.equal(detect(tape).breadth.pre, null);
  assert.equal(detect(tape.map((o, i) => ({ ...o, id: i % 4 }))).breadth.pre, 128);
  assert.equal(detect(tape.map(o => ({ ...o, agrees: true }))).pooled.pre, null);
  const withShift = Array.from({ length: 512 }, (_, i) => ({ id: i % 4, agrees: i < 256 }));
  assert.equal(detect(withShift).breadth.pre, null);
  assert.ok(detect(withShift).breadth.post > 256);
}

function evaluate() {
  fixtures();
  const rows = [];
  for (let seed = 53100; seed <= 53227; seed++) {
    const { tape, partial } = draws(seed);
    for (const profile of profiles) {
      const sample = tape.map((r, i) => {
        const reversed = i >= windows.shift &&
          (profile === "global" || (profile === "hotspot" && r.id === 0) ||
          (profile === "partial" && partial.has(r.id)));
        return { id: r.id, agrees: r.u < (reversed ? 0.30 : 0.75) };
      });
      rows.push({ seed, profile, ...detect(sample) });
    }
  }
  assert.equal(new Set(rows.map(r => [r.seed, r.profile].join("/"))).size, 512);
  const timely = r => r !== null && r <= windows.shift + windows.size;
  const metrics = Object.fromEntries(profiles.map(profile => {
    const selected = rows.filter(r => r.profile === profile);
    return [profile, Object.fromEntries(modes.map(mode => {
      const rs = selected.map(r => r[mode]);
      return [mode, {
        pre: proportion(rs.filter(r => r.pre !== null).length, rs.length),
        post: proportion(rs.filter(r => r.post !== null).length, rs.length),
        timely: proportion(rs.filter(r => timely(r.post)).length, rs.length),
        any: proportion(rs.filter(r => r.pre !== null || r.post !== null).length, rs.length),
        medianDelay: median(rs.filter(r => r.post !== null).map(r => r.post - windows.shift))
      }];
    }))];
  }));
  const paired = rows.filter(r => r.profile === "global" && modes.every(m => timely(r[m].post)));
  const delay = median(paired.map(r => r.breadth.post - r.pooled.post));
  const gates = {
    global: metrics.global.breadth.timely.p >= 0.90,
    stationary: metrics.stationary.breadth.any.p <= 0.05,
    hotspot: metrics.hotspot.breadth.post.p <= 0.10 &&
      metrics.hotspot.pooled.post.p - metrics.hotspot.breadth.post.p >= 0.25,
    delay: paired.length / 128 >= 0.90 && delay <= 48
  };
  return { rows, metrics, paired: paired.length, delay, gates, passed: Object.values(gates).every(Boolean) };
}

if (require.main === module) {
  if (process.argv.includes("--self-test")) { fixtures(); console.log("Fixtures passed"); }
  else console.log(JSON.stringify(evaluate(), null, 2));
}
