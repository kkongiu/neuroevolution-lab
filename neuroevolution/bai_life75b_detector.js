"use strict";

const assert = require("node:assert/strict");
const profiles = ["stationary", "hotspot", "global", "partial"];
const modes = ["pooled", "breadth", "capped", "robust"];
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

function draws(seed,skew=.5) {
  const rand = rng(seed);
  const local = Array.from({ length: 15 }, (_, i) => i + 1);
  for (let i = local.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [local[i], local[j]] = [local[j], local[i]];
  }
  return {
    partial: new Set([0, ...local.slice(0, 3)]),
    tape: Array.from({ length: windows.length }, () => ({
      id: rand() < skew ? 0 : 1 + Math.floor(rand() * 15),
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
    const balanced=scores.reduce((s,v,i)=>s+v*Math.min(1,8/Math.max(1,hits[i])),0);
    if(balanced>8)out.capped[part]??=n;
    if(pooled&&spread>=4&&scores.reduce((s,v)=>s+v,0)-Math.max(0,...scores)>8)out.robust[part]??=n;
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
  assert.equal(detect(tape).robust.pre,null);
  assert.equal(detect(tape.map((o,i)=>({...o,id:i%4}))).robust.pre,128);
  assert.equal(detect(tape.map((o, i) => ({ ...o, id: i % 4 }))).breadth.pre, 128);
  assert.equal(detect(tape.map(o => ({ ...o, agrees: true }))).pooled.pre, null);
  const withShift = Array.from({ length: 512 }, (_, i) => ({ id: i % 4, agrees: i < 256 }));
  assert.equal(detect(withShift).breadth.pre, null);
  assert.ok(detect(withShift).breadth.post > 256);
}

function sample(tape,partial,profile){
  return tape.map((r,i)=>({id:r.id,agrees:r.u<(i>=windows.shift&&(profile==="global"||(profile==="hotspot"&&r.id===0)||(profile==="partial"&&partial.has(r.id)))?.30:.75)}));
}
function evaluate(){
  fixtures();const rows=[],skews=[.25,.5,.75];
  for(let seed=53300;seed<=53427;seed++)for(const skew of skews){const {tape,partial}=draws(seed,skew);for(const profile of profiles)rows.push({seed,skew,profile,...detect(sample(tape,partial,profile))});}
  assert.equal(new Set(rows.map(r=>[r.seed,r.skew,r.profile].join("/"))).size,1536);
  const timely=r=>r!==null&&r<=windows.shift+windows.size;
  const metrics={},delays={};
  for(const skew of skews){
    metrics[skew]=Object.fromEntries(profiles.map(profile=>{const selected=rows.filter(r=>r.skew===skew&&r.profile===profile);return [profile,Object.fromEntries(modes.map(mode=>{const rs=selected.map(r=>r[mode]);return [mode,{pre:proportion(rs.filter(r=>r.pre!==null).length,rs.length),post:proportion(rs.filter(r=>r.post!==null).length,rs.length),timely:proportion(rs.filter(r=>timely(r.post)).length,rs.length),any:proportion(rs.filter(r=>r.pre!==null||r.post!==null).length,rs.length),medianDelay:median(rs.filter(r=>r.post!==null).map(r=>r.post-windows.shift))}];}))];}));
    const paired=rows.filter(r=>r.skew===skew&&r.profile==="global"&&["robust","pooled"].every(m=>timely(r[m].post)));
    delays[skew]={paired:paired.length,penalty:median(paired.map(r=>r.robust.post-r.pooled.post))};
  }
  const m=metrics[.5],d=delays[.5],gates={global:m.global.robust.timely.p>=.9,stationary:m.stationary.robust.any.p<=.05,hotspot:m.hotspot.robust.post.p<=.1&&m.hotspot.pooled.post.p-m.hotspot.robust.post.p>=.25,delay:d.paired/128>=.9&&d.penalty<=48,balanced:m.hotspot.robust.post.p<=m.hotspot.capped.post.p};
  for(const skew of [.25,.75]){gates["global_"+skew]=metrics[skew].global.robust.timely.p>=.85;gates["hotspot_"+skew]=metrics[skew].hotspot.robust.post.p<=.1;}
  return {rows,metrics,delays,gates,passed:Object.values(gates).every(Boolean),trials:rows.length,observations:rows.length*512};
}
if(require.main===module)console.log(JSON.stringify(evaluate(),null,2));
