"use strict";
const fs=require("node:fs"),assert=require("node:assert/strict"),crypto=require("node:crypto");
const T95=2.0395134463964077,STEPS=4096,SEEDS=Array.from({length:32},(_,i)=>149000+i);
const ARMS=["adaptive","fixedShort","fixedLong","uniform","oracle"],SIGNALS=["positive","null"];
const avg=x=>x.reduce((a,b)=>a+b,0)/x.length,clip=(x,l,h)=>Math.max(l,Math.min(h,x));
function u(seed,t,stream){
 let x=(Math.imul(seed,0x9e3779b1)^Math.imul(t+33,0x85ebca6b)^Math.imul(stream,0xc2b2ae35))>>>0;
 x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);
 return ((x^(x>>>16))>>>0)/4294967296;
}
function tape(seed,n){
 let active=Number(u(seed,0,2)<.5),block=-1,end=0,begin=0;const out=[];
 for(let t=0;t<n;t++){
  if(t===end){begin=t;block++;if(block>0)active=1-active;end=t+80+Math.floor(33*u(seed,block,3));}
  const bits=[Math.floor(3*u(seed,t-8,1)),Math.floor(3*u(seed,t-32,1))];
  const draws=Array.from({length:3},(_,a)=>u(seed,t,10+a));
  out.push({bits,active,age:t-begin,draw:u(seed,t,4),
   positive:draws.map((v,a)=>Number(v<(a===bits[active]?.85:.18))),
   null:draws.map(v=>Number(v<.42))});
 }
 return out;
}
function probabilities(bits,w){
 const p=[.05,.05,.05];p[bits[0]]+=.85*w;p[bits[1]]+=.85*(1-w);return p;
}
function correction(bits,a,reward,p){return (reward-.35)*(Number(a===bits[0])-Number(a===bits[1]))/p;}
function policy(arm){
 let z=0,pending=null;
 return {
  choose(bits,draw,active){
   assert.equal(pending,null);assert.equal(active===undefined,arm!=="oracle");
   const w=arm==="adaptive"?clip(.5+z/.65,.05,.95):arm==="fixedShort"?1:arm==="fixedLong"?0:arm==="uniform"?.5:Number(active===0);
   const p=probabilities(bits,w);let a=2;
   for(let i=0;i<3;i++){draw-=p[i];if(draw<0){a=i;break;}}
   pending={bits,a,q:p[a]};return {a,w,q:p[a]};
  },
  feedback(reward){
   assert.ok(pending&&(reward===0||reward===1));const {bits,a,q}=pending;
   z=clip(.94*z+.06*correction(bits,a,reward,q),-1,1);pending=null;
  }
 };
}
function simulate(seed,T,signal,arm){
 const P=policy(arm),bucket=()=>({n:0,reward:0}),lag=[bucket(),bucket()],phase=[bucket(),bucket()];
 let reward=0,feedback=0,eligible=0,confident=0,unseenDiff=0,minPropensity=1;
 for(const t of T){
  const {a,w,q}=arm==="oracle"?P.choose(t.bits,t.draw,t.active):P.choose(t.bits,t.draw);
  const observed=t[signal][a];P.feedback(observed);
  feedback++;reward+=observed;minPropensity=Math.min(q,minPropensity);
  unseenDiff+=Number(t[signal].some((r,i)=>i!==a&&r!==observed));
  const l=lag[t.active],b=phase[Number(t.age>=32)];l.n++;l.reward+=observed;b.n++;b.reward+=observed;
  if(t.age>=32&&t.bits[0]!==t.bits[1]){eligible++;if((t.active===0?w:1-w)>=.65)confident++;}
 }
 return {seed,signal,arm,n:T.length,reward,feedback,eligible,confident,unseenDiff,minPropensity,lag,phase};
}
function run(){
 const rows=[],audits=[];
 for(const seed of SEEDS){
  const T=tape(seed,STEPS);
  audits.push({seed,sha256:crypto.createHash("sha256").update(JSON.stringify(T)).digest("hex")});
  for(const signal of SIGNALS)for(const arm of ARMS)rows.push(simulate(seed,T,signal,arm));
 }
 return {stage:"134-B",rows,audits};
}
function combine(out){
 assert.equal(out.stage,"134-B");assert.equal(out.rows.length,320);
 assert.deepEqual(out.audits.map(x=>x.seed),SEEDS);assert.ok(out.audits.every(x=>/^[\da-f]{64}$/.test(x.sha256)));
 const index=new Map(),key=(s,signal,arm)=>[s,signal,arm].join("/");
 for(const r of out.rows){
  const k=key(r.seed,r.signal,r.arm);
  assert.ok(SEEDS.includes(r.seed)&&SIGNALS.includes(r.signal)&&ARMS.includes(r.arm)&&!index.has(k));index.set(k,r);
  assert.equal(r.n,STEPS);assert.equal(r.feedback,r.n);
  assert.ok([r.reward,r.eligible,r.confident,r.unseenDiff].every(x=>Number.isSafeInteger(x)&&x>=0&&x<=r.n));
  assert.ok(Number.isFinite(r.minPropensity)&&r.minPropensity>=.05&&r.minPropensity<=1);
  assert.ok(r.eligible>0&&r.confident<=r.eligible&&r.unseenDiff>0);
  for(const S of [r.lag,r.phase]){
   assert.ok(S.length===2&&S.every(x=>Number.isSafeInteger(x.n)&&Number.isSafeInteger(x.reward)&&x.reward>=0&&x.reward<=x.n));
   assert.equal(S[0].n+S[1].n,r.n);assert.equal(S[0].reward+S[1].reward,r.reward);
  }
  assert.ok(r.lag.every(x=>x.n/STEPS>=.35));
 }
 const find=(s,signal,arm)=>index.get(key(s,signal,arm)),score=r=>r.reward/r.n;
 function gate(name,estimate,lo,hi){
  const values=SEEDS.map(estimate),mean=avg(values),half=T95*Math.sqrt(values.reduce((n,x)=>n+(x-mean)**2,0)/31/32),ci=[mean-half,mean+half];
  return {name,mean,ci,lower:lo,upper:hi,pass:ci[0]>lo&&(hi===null||ci[1]<hi)};
 }
 const gates=["uniform","fixedShort","fixedLong"].map(a=>gate("positive/adaptive-"+a,s=>score(find(s,"positive","adaptive"))-score(find(s,"positive",a)),.05,null));
 gates.push(gate("null/adaptive-uniform",s=>score(find(s,"null","adaptive"))-score(find(s,"null","uniform")),-.025,.025));
 gates.push(gate("positive/confident-correct",s=>{const r=find(s,"positive","adaptive");return r.confident/r.eligible;},.60,null));
 gates.push(gate("positive/oracle",s=>score(find(s,"positive","oracle")),.73,null));
 const means=Object.fromEntries(SIGNALS.map(signal=>[signal,Object.fromEntries(ARMS.map(arm=>[arm,avg(SEEDS.map(s=>score(find(s,signal,arm))))]))]));
 const strata=Object.fromEntries(SIGNALS.map(signal=>[signal,Object.fromEntries(ARMS.map(arm=>[arm,Object.fromEntries([["lag8","lag",0],["lag32","lag",1],["early","phase",0],["late","phase",1]].map(([label,field,i])=>[label,avg(SEEDS.map(s=>{const r=find(s,signal,arm)[field][i];return r.reward/r.n;}))]))]))]));
 return {stage:"134-B",trials:320,decisions:320*STEPS,passed:gates.every(g=>g.pass),gates,means,strata};
}
function test(){
 const p=policy("adaptive"),bits=[0,1];assert.equal(p.choose(bits,.25).w,.5);assert.throws(()=>p.choose(bits,.25));p.feedback(1);
 assert.ok(p.choose(bits,.25).w>.60);p.feedback(0);assert.throws(()=>p.choose(bits,.25,0));
 for(const w of [.05,.5,.95]){const p=probabilities(bits,w),m=[.85,.18,.18];assert.ok(p.every(v=>v>=.05));assert.ok(Math.abs(avg([p.reduce((a,b)=>a+b,0)])-1)<1e-14);
 const expect=p.reduce((z,q,i)=>z+q*(m[i]*correction(bits,i,1,q)+(1-m[i])*correction(bits,i,0,q)),0);assert.ok(Math.abs(expect-(m[0]-m[1]))<1e-14);}
 const T=tape(148500,512);assert.deepEqual(T,tape(148500,512));assert.ok(T.some(t=>t.null.includes(0)&&t.null.includes(1)));
 for(const a of ARMS){const r=simulate(148500,T,"positive",a);assert.equal(r.feedback,512);assert.ok(r.unseenDiff>0);}
 const raw={stage:"134-B",audits:SEEDS.map(seed=>({seed,sha256:"a".repeat(64)})),rows:SEEDS.flatMap(seed=>SIGNALS.flatMap(signal=>ARMS.map(arm=>{
  const reward=signal==="positive"&&["adaptive","oracle"].includes(arm)?3400:2000;
  return {seed,signal,arm,n:STEPS,reward,feedback:STEPS,eligible:100,confident:90,unseenDiff:1700,minPropensity:.05,lag:[{n:2048,reward:reward/2},{n:2048,reward:reward/2}],phase:[{n:2048,reward:reward/2},{n:2048,reward:reward/2}]};
 })))};
 assert.equal(combine(raw).passed,true);const broken=structuredClone(raw);broken.rows[0].feedback--;assert.throws(()=>combine(broken));
 const broken2=structuredClone(raw);broken2.rows[0]=broken2.rows[1];assert.throws(()=>combine(broken2));
 console.log("LIFE134-B: selected-outcome boundary, overlap, inverse propensity, deterministic replay and aggregate contracts OK");
}
if(require.main===module){
 const [cmd,file]=process.argv.slice(2);
 if(cmd==="test")test();
 else if(cmd==="run")console.log(JSON.stringify(run()));
 else if(cmd==="combine")console.log(JSON.stringify(combine(JSON.parse(fs.readFileSync(file,"utf8"))),null,2));
 else throw Error("test | run | combine RAW_JSON");
}
