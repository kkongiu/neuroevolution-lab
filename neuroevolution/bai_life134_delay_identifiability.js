"use strict";
const fs=require("node:fs"),assert=require("node:assert/strict"),crypto=require("node:crypto");
const T95=2.0395134463964077,STEPS=3072,SEEDS=Array.from({length:32},(_,i)=>148000+i);
const ARMS=["adaptive","fixedShort","fixedLong","uniform","oracle"];
const REGIMES=["positive","null"];
const avg=x=>x.reduce((a,b)=>a+b,0)/x.length;
const clip=(x,l,h)=>Math.max(l,Math.min(h,x));
function draw(seed,t,stream){
 let x=(Math.imul(seed,0x9e3779b1)^Math.imul(t+33,0x85ebca6b)^Math.imul(stream,0xc2b2ae35))>>>0;
 x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);
 return ((x^(x>>>16))>>>0)/4294967296;
}
function makeTape(seed,steps=STEPS){
 const cue=t=>Number(draw(seed,t,1)<.5);
 let active=Number(draw(seed,0,2)<.5),block=-1,end=0,begin=0;const tape=[];
 for(let t=0;t<steps;t++){
  if(t===end){begin=t;block++;if(block>0)active=1-active;end=t+80+Math.floor(33*draw(seed,block,3));}
  const bits=[cue(t-8),cue(t-32)]; const noise=Number(draw(seed,t,4)<.12);
  tape.push({bits,active,age:t-begin,u:draw(seed,t,5),positive:bits[active]^noise,null:Number(draw(seed,t,6)<.5)});
 }
 return tape;
}
function makePolicy(arm){
 assert.ok(ARMS.includes(arm));
 let s=[.5,.5],pending=null;
 return {
  choose(bits,u,oracle){
   assert.equal(pending,null);
   assert.equal(oracle===undefined,arm!=="oracle");
   const w=arm==="adaptive"?clip(.5+(s[0]-s[1])/.7,.03,.97):arm==="fixedShort"?1:arm==="fixedLong"?0:arm==="uniform"?.5:Number(oracle===0);
   const action=bits[Number(u>=w)];
   pending={bits,action};return {action,w};
  },
  feedback(reward){
   assert.ok(pending&&(reward===0||reward===1));
   const y=reward?pending.action:1-pending.action;
   s=s.map((v,i)=>.92*v+.08*Number(pending.bits[i]===y));pending=null;
  }
 };
}
function simulate(seed,tape,signal,arm){
 const p=makePolicy(arm),counts=()=>({n:0,wins:0});
 const lag=[counts(),counts()],phase=[counts(),counts()];
 let wins=0,eligible=0,confident=0,meanWeight=0;
 for(const tick of tape){
  const {bits,u,active,age}=tick;
  const {action,w}=arm==="oracle"?p.choose(bits,u,active):p.choose(bits,u);
  const win=Number(action===tick[signal]);p.feedback(win);
  wins+=win;meanWeight+=w;lag[active].n++;lag[active].wins+=win;
  const ix=Number(age>=32);phase[ix].n++;phase[ix].wins+=win;
  if(ix&&bits[0]!==bits[1]){eligible++;if((active===0?w:1-w)>=.7)confident++;}
 }
 return {seed,signal,arm,n:tape.length,wins,lag,phase,eligible,confident,meanWeight:meanWeight/tape.length};
}
function run(){
 const rows=[],audits=[];
 for(const seed of SEEDS){
  const tape=makeTape(seed);
  audits.push({seed,sha256:crypto.createHash("sha256").update(JSON.stringify(tape)).digest("hex")});
  for(const signal of REGIMES)for(const arm of ARMS)rows.push(simulate(seed,tape,signal,arm));
 }
 return {stage:"134-A",rows,audits};
}
function combine(out){
 assert.equal(out.stage,"134-A");assert.equal(out.rows.length,320);
 assert.deepEqual(out.audits.map(x=>x.seed),SEEDS);
 assert.ok(out.audits.every(x=>/^[\da-f]{64}$/.test(x.sha256)));
 const rows=new Map();
 for(const r of out.rows){
  const k=[r.seed,r.signal,r.arm].join("/");
  assert.ok(SEEDS.includes(r.seed)&&REGIMES.includes(r.signal)&&ARMS.includes(r.arm)&&!rows.has(k));
  assert.ok(r.n===STEPS&&[r.wins,r.confident,r.eligible].every(x=>Number.isSafeInteger(x)&&x>=0));
  assert.ok(r.wins<=r.n&&r.confident<=r.eligible&&r.eligible>0&&r.eligible<=r.n);
  assert.ok(Number.isFinite(r.meanWeight)&&r.meanWeight>=0&&r.meanWeight<=1);
  for(const strat of [r.lag,r.phase]){
   assert.ok(strat.length===2&&strat.every(x=>Number.isSafeInteger(x.n)&&Number.isSafeInteger(x.wins)&&x.wins>=0&&x.wins<=x.n));
   assert.equal(strat[0].n+strat[1].n,r.n);assert.equal(strat[0].wins+strat[1].wins,r.wins);
  }
  assert.ok(r.lag.every(x=>x.n/STEPS>=.35));rows.set(k,r);
 }
 const find=(s,signal,arm)=>rows.get([s,signal,arm].join("/"));
 const acc=r=>r.wins/r.n;
 function gate(name,estimate,lo,hi){
  const values=SEEDS.map(estimate),mean=avg(values);
  const half=T95*Math.sqrt(values.reduce((n,x)=>n+(x-mean)**2,0)/31/32),ci=[mean-half,mean+half];
  return {name,mean,ci,lower:lo,upper:hi,pass:ci[0]>lo&&(hi===null||ci[1]<hi)};
 }
 const gates=["uniform","fixedShort","fixedLong"].map(a=>gate("positive/adaptive-"+a,s=>acc(find(s,"positive","adaptive"))-acc(find(s,"positive",a)),.10,null));
 gates.push(gate("null/adaptive-uniform",s=>acc(find(s,"null","adaptive"))-acc(find(s,"null","uniform")),-.025,.025));
 gates.push(gate("positive/confident-correct",s=>{const r=find(s,"positive","adaptive");return r.confident/r.eligible;},.70,null));
 gates.push(gate("positive/oracle",s=>acc(find(s,"positive","oracle")),.82,null));
 const means=Object.fromEntries(REGIMES.map(signal=>[signal,Object.fromEntries(ARMS.map(arm=>[arm,avg(SEEDS.map(s=>acc(find(s,signal,arm))))]))]));
 const strata=Object.fromEntries(REGIMES.map(signal=>[signal,Object.fromEntries(ARMS.map(arm=>[arm,Object.fromEntries([["lag8","lag",0],["lag32","lag",1],["early","phase",0],["late","phase",1]].map(([label,field,i])=>[label,avg(SEEDS.map(s=>{const r=find(s,signal,arm)[field][i];return r.wins/r.n;}))]))]))]));
 return {stage:"134-A",design:"binary feedback positive and null identifiability controls only",trials:320,decisions:STEPS*320,gates,passed:gates.every(g=>g.pass),means,strata};
}
function test(){
 const p=makePolicy("adaptive");const bits=[1,0];
 assert.equal(p.choose(bits,.45).w,.5);assert.throws(()=>p.choose(bits,.45));p.feedback(1);
 assert.ok(p.choose(bits,.45).w>.6);p.feedback(1);
 assert.throws(()=>p.choose(bits,.45,0));
 const tape=makeTape(147500,384);assert.deepEqual(tape,makeTape(147500,384));assert.notDeepEqual(tape,makeTape(147501,384));
 assert.ok(tape.some(t=>t.active===0)&&tape.some(t=>t.active===1));
 for(const signal of REGIMES)for(const arm of ARMS){const r=simulate(147500,tape,signal,arm);assert.equal(r.n,384);assert.equal(r.lag[0].n+r.lag[1].n,384);assert.ok(r.confident<=r.eligible);}
 const raw={stage:"134-A",audits:SEEDS.map(seed=>({seed,sha256:"a".repeat(64)})),rows:SEEDS.flatMap(seed=>REGIMES.flatMap(signal=>ARMS.map(arm=>{
  const wins=signal==="positive"&&["adaptive","oracle"].includes(arm)?2700:1500;
  return {seed,signal,arm,n:STEPS,wins,lag:[{n:1536,wins:wins/2},{n:1536,wins:wins/2}],phase:[{n:1536,wins:wins/2},{n:1536,wins:wins/2}],eligible:100,confident:90,meanWeight:.5};
 })))};
 assert.equal(combine(raw).passed,true);const broken=structuredClone(raw);broken.rows[0]=broken.rows[1];assert.throws(()=>combine(broken));
 const failed=structuredClone(raw);failed.rows.filter(r=>r.signal==="positive"&&r.arm==="adaptive").forEach(r=>r.confident=70);assert.equal(combine(failed).passed,false);
 console.log("LIFE134-A: decision-before-feedback, hidden regime boundary, replay determinism, gate strictness and duplicate rejection OK");
}
if(require.main===module){
 const [cmd,file]=process.argv.slice(2);
 if(cmd==="test")test();
 else if(cmd==="run")console.log(JSON.stringify(run()));
 else if(cmd==="combine")console.log(JSON.stringify(combine(JSON.parse(fs.readFileSync(file,"utf8"))),null,2));
 else throw Error("test | run | combine RAW_JSON");
}
