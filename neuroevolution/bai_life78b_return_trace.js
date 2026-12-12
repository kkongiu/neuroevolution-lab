"use strict";
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const vm = require("node:vm");
const assert = require("node:assert/strict");

const runner = fs.readFileSync(path.join(__dirname, "bai_life78_persistence_preflight.js"),"utf8");
const blob = crypto.createHash("sha1").update("blob "+Buffer.byteLength(runner)+"\0").update(runner).digest("hex");
assert.equal(blob,"54409bad36b11a6b8f17f6c48147a606cfb65446");
const exports78 = "{base,wrapped,changed,edit,loadSource,env,fixtures}";
const entry = '\nif(process.argv.includes("--self-test"))';
assert.equal(runner.split(entry).length,2);
const {base,wrapped,changed,edit,loadSource,env,fixtures} = vm.runInNewContext(
  runner.split(entry)[0]+"\n;("+exports78+")", {require,__dirname,Buffer});
let traced = edit(changed,"persist=false){","persist=false, trace=null){");
traced = edit(traced,"if(explore)explores++;",
 `if(trace&&o.rareReturn&&o.j===0)trace.push({
  id:o.id,time,resident:!!b,age:b?time-b.last:null,
  counts:b?b.n.slice():null,local,contextWeight:b?w:0,
  W:W.slice(),experts:experts.map(v=>v.slice()),p:p.slice(),
  probs:o.probs.slice(),explore,pick:o.pick,tie:o.tie,action:a
 });if(explore)explores++;`);
const instrumented=loadSource(traced);
const choose=(scores,o)=>o.explore?Math.floor(o.pick*2):
  scores[0]===scores[1]?Math.floor(o.tie*2):Number(scores[1]>scores[0]);
const mix=(experts,W)=>[0,1].map(a=>experts.reduce((z,x,j)=>z+W[j]*x[a],0));
const seeds=Array.from({length:32},(_,i)=>53800+i);
const profiles=["persistent","reversal"];
let equivalent=0;
function pair(seed,profile){
 const E=env(seed,profile),T=base.tape(seed,E).map((o,i)=>({...o,rareReturn:E.stream[i].rareReturn}));
 const snapshots=[[],[]];
 for(let k=0;k<2;k++){
  const out=instrumented.run(seed,profile,"triple_selective",E,T,!!k,snapshots[k]);
  assert.equal(JSON.stringify(out),JSON.stringify(wrapped.run(seed,profile,"triple_selective",E,T,!!k)));
  equivalent++;
  assert.equal(snapshots[k].length,8);
 }
 return snapshots[0].map((r,i)=>{
  const c=snapshots[1][i];
  assert.equal(r.time,c.time); assert.equal(r.id,c.id);
  assert.deepEqual([r.probs,r.explore,r.tie,r.pick],[c.probs,c.explore,c.tie,c.pick]);
  assert.equal(choose(mix(r.experts,r.W),r),r.action);
  assert.equal(choose(mix(c.experts,c.W),c),c.action);
  const reward=(experts,W)=>r.probs[choose(mix(experts,W),r)];
  const p00=reward(r.experts,r.W),p11=reward(c.experts,c.W);
  const p10=reward(c.experts,r.W),p01=reward(r.experts,c.W);
  const predictions=.5*((p10-p00)+(p11-p01)),weights=.5*((p01-p00)+(p11-p10));
  assert.ok(Math.abs(predictions+weights-(p11-p00))<1e-12);
  return {seed,profile,baseline:r,candidate:c,p00,p11,p10,p01,predictions,weights};
 });
}
const avg=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
function ci(xs){
 const mean=avg(xs),sem=Math.sqrt(xs.reduce((s,x)=>s+(x-mean)**2,0)/(xs.length-1)/xs.length);
 return {mean,ci:[mean-2.040*sem,mean+2.040*sem]};
}
function summarize(rows){
 const out={};
 for(const profile of profiles){
  const rr=rows.filter(r=>r.profile===profile);
  out[profile]={n:rr.length,explore:rr.filter(r=>r.baseline.explore).length,table:{}};
  for(const name of ["00","01","10","11"]){
   const subset=rr.filter(r=>String(+r.baseline.resident)+String(+r.candidate.resident)===name);
   out[profile].table[name]={n:subset.length,delta:subset.length?avg(subset.map(r=>r.p11-r.p00)):null};
  }
  for(const [name,fn] of Object.entries({
   candidateMinusBaseline:r=>r.p11-r.p00,predictions:r=>r.predictions,weights:r=>r.weights,
   residency:r=>+r.candidate.resident-(+r.baseline.resident),
   contextMixture:r=>r.candidate.W[0]-r.baseline.W[0],
   baselineCorrect:r=>Number(r.baseline.probs[r.baseline.action]===Math.max(...r.baseline.probs)),
   candidateCorrect:r=>Number(r.candidate.probs[r.candidate.action]===Math.max(...r.candidate.probs))
  }))out[profile][name]=ci(seeds.map(s=>avg(rr.filter(r=>r.seed===s).map(fn))));
 }
 return out;
}
const oldFixtures=fixtures();
if(process.argv.includes("--self-test")){
 const rows=pair(seeds[0],profiles[0]);
 console.log(JSON.stringify({oldFixtures,equivalent,traceRows:rows.length}));
}else{
 const rows=seeds.flatMap(seed=>profiles.flatMap(profile=>pair(seed,profile)));
 assert.equal(equivalent,128);assert.equal(rows.length,512);
 console.log(JSON.stringify({oldFixtures,equivalent,decisions:128*12288,summary:summarize(rows),rows},null,2));
}
