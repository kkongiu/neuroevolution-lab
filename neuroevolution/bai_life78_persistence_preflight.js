"use strict";

const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const originalPath = path.join(__dirname, "bai_life77_robustness.js");
const source = fs.readFileSync(originalPath, "utf8");
const h = crypto.createHash("sha1").update("blob " + Buffer.byteLength(source) + "\0").update(source).digest("hex");
assert.equal(h, "f420cd677d9ff69bd3a11b022d1e62fed66a8c62");

function edit(s, old, updated) {
  assert.equal(s.split(old).length, 2, "pinned source hook must be unique");
  return s.replace(old, updated);
}
let changed = edit(source, "function run(seed,profile,arm,E,T){",
  "function run(seed,profile,arm,E,T,persist=false){");
changed = edit(changed, "const all=M(),early=M(),post=M(),useful=M(),shift=M();",
  "const all=M(),early=M(),post=M(),useful=M(),shift=M(),rare=M();");
changed = edit(changed, "const key=b=>utility?b.log:b.last;",
  "const key=b=>persist?b.persistence*Math.exp(-(time-b.last)/8192):utility?b.log:b.last;");
changed = edit(changed, "e:-2,log:0,last:time",
  "e:-2,log:0,persistence:0,last:time");
changed = edit(changed, "if(o.afterShift)record(shift,a,p[a],y,o);",
  "if(o.afterShift)record(shift,a,p[a],y,o);if(o.rareReturn&&o.j<8)record(rare,a,p[a],y,o);");
changed = edit(changed, "b.n[a]++;b.s[a]+=y;b.last=time;",
  "b.persistence=Math.max(-12,Math.min(12,.995*b.persistence+ll(context[a],y)-ll(G[a],y)));b.n[a]++;b.s[a]+=y;b.last=time;");
changed = edit(changed, "out.capacity=cap;return out;",
  "out.capacity=cap;if(rare.n)out.rare={n:rare.n,reward:rare.food/rare.n};return out;");

function loadSource(code) {
  return vm.runInNewContext(code + "\n;({run, robustEnv, tape, rng, shuffle})",
    Object.create(null), { filename: "pinned-life77.js" });
}

const base = loadSource(source);
const wrapped = loadSource(changed);
const arms = ["triple_selective", "cache_evidence_utility", "cache_evidence_LRU", "triple_persistence"];
const profiles = ["persistent", "reversal"];
const avg = xs => xs.reduce((a,b) => a+b,0)/xs.length;
const ids = Array.from({length:28},(_,i)=>i);
const rareBlocks = [0,1,2,3,192,193,194,195,384,385,386,387];

function fixtures() {
  let n=0;
  for (const seed of [52800,52801]) for(const p of ["tight","broad","weak","reversal"]){
    const E=base.robustEnv(seed,p), T=base.tape(seed,E);
    for(const a of arms.slice(0,3)){
      assert.equal(JSON.stringify(wrapped.run(seed,p,a,E,T)),JSON.stringify(base.run(seed,p,a,E,T)));
      n++;
    }
  }
  assert.equal(n,24);
  return n;
}
function env(seed,profile){
  const rand=base.rng(seed*2659+97);
  const rare=base.shuffle(ids.slice(24),rand);
  const stream=[];
  const schedule=new Map(rareBlocks.map((b,k)=>[b,rare[k%4]]));
  for(let block=0;block<768;block++){
    const isRare=schedule.has(block);
    const id=isRare?schedule.get(block):Math.floor(rand()*24);
    const rev=profile==="reversal"&&block>=192;
    const probs=isRare?(rev?[.85,.15]:[.15,.85]):id<8?[.45,.55]:[.75,.25];
    for(let j=0;j<16;j++) stream.push({id,u:isRare||id<8,post:block>=192,
      afterShift:rev&&((block>=192&&block<200)||(block>=384&&block<392)),
      j,probs,rareReturn:isRare&&block>=192});
  }
  return {global:[.75,.25],stream,tie:base.shuffle(ids,rand),finalUseful:rare,cap:8};
}
function execute(){
  const equivalence=fixtures(),seeds=Array.from({length:32},(_,i)=>53700+i),rows=[];
  for(const seed of seeds) for(const profile of profiles){
    const E=env(seed,profile);
    const T=base.tape(seed,E).map((o,i)=>({...o,rareReturn:E.stream[i].rareReturn}));
    assert.equal(T.filter(o=>o.rareReturn&&o.j<8).length,64);
    for(const arm of arms){
      const o=wrapped.run(seed,profile,arm==="triple_persistence"?"triple_selective":arm,E,T,arm==="triple_persistence");
      assert.equal(o.rare.n,64);
      rows.push({seed,profile,arm,actual:o.all.reward,rare:o.rare.reward,
        steps:o.all.n,rareSteps:o.rare.n,peak:o.peak,evictions:o.evictions});
    }
  }
  const lookup=new Map(rows.map(o=>[[o.seed,o.profile,o.arm].join("/"),o]));
  assert.equal(rows.length,256);
  assert.equal(lookup.size,rows.length);
  const specs=[["pooled_vs_triple","triple_selective","actual",profiles,-.005],
    ["persistent_vs_triple","triple_selective","rare",["persistent"],0],
    ["persistent_vs_lru","cache_evidence_LRU","rare",["persistent"],0],
    ["reversal_vs_triple","triple_selective","rare",["reversal"],-.02]];
  const gates={};
  for(const [key,control,m,ps,margin] of specs){
    const d=seeds.map(seed=>avg(ps.map(p=>lookup.get([seed,p,"triple_persistence"].join("/"))[m]-
      lookup.get([seed,p,control].join("/"))[m])));
    const mean=avg(d),half=2.040*Math.sqrt(d.reduce((a,b)=>a+(b-mean)**2,0)/31/32);
    gates[key]={mean,ci:[mean-half,mean+half],margin,pass:mean-half>margin};
  }
  gates.exposure={pass:rows.every(r=>r.evictions>=16&&r.peak===8)};
  return {equivalence,n:rows.length,decisions:rows.reduce((s,r)=>s+r.steps,0),gates,
    promoted:Object.values(gates).every(g=>g.pass),rows};
}
if(process.argv.includes("--self-test")) console.log(JSON.stringify({equivalence:fixtures()}));
else console.log(JSON.stringify(execute(),null,2));
