"use strict";
const A=require("node:assert/strict");
const N=3072, seeds=Array.from({length:32},(_,i)=>150000+i), arms=["adaptive","uniform","fixedShort","fixedLong","failure2"];
const signals=["positive","null"], avg=x=>x.reduce((a,b)=>a+b,0)/x.length;
const clip=(x,l,h)=>Math.max(l,Math.min(x,h));
function u(seed,t,s){
 let x=(Math.imul(seed,0x9e3779b1)^Math.imul(t+33,0x85ebca6b)^Math.imul(s,0xc2b2ae35))>>>0;
 x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);
 return ((x^(x>>>16))>>>0)/4294967296;
}
function world(seed,n,signal){
 let active=Number(u(seed,0,2)<.5),block=-1,end=0;
 return Array.from({length:n},(_,t)=>{
  if(t===end){if(++block>0)active=1-active;end=t+80+Math.floor(33*u(seed,block,3));}
  const cue=[Math.floor(3*u(seed,t-8,1)),Math.floor(3*u(seed,t-32,1))];
  return {cue,draw:u(seed,t,4),refill:[0,1,2].map(i=>Number(u(seed,t,10+i)<(signal==="null"?.30:i===cue[active]?.78:.15)))};
 });
}
function policy(arm){
 let z=0,fails=0;
 return {select({cue,loc},draw){
  const w=arm==="adaptive"?clip(.5+z/.65,.05,.95):arm==="fixedShort"?1:arm==="fixedLong"?0:.5;
  const p=[.05,.05,.05];
  if(arm==="failure2")p[(loc+Number(fails>=2))%3]+=.85;
  else {p[cue[0]]+=.85*w;p[cue[1]]+=.85*(1-w);}
  const action=draw<p[0]?0:draw<p[0]+p[1]?1:2;
  return {action,q:p[action]};
 },feedback(cue,a,r,q,moved){
  if(arm==="adaptive")z=clip(.94*z+.06*(r-.35)*(Number(a===cue[0])-Number(a===cue[1]))/q,-1,1);
  if(moved)fails=0;
  fails=r?0:fails+1;
 }};
}
function run(seed,signal,arm,tape){
 const stock=[2,2,2],P=policy(arm);
 let net=0,energy=2700,steps=0,food=0,moves=0,loc=0,added=0,discard=0,live=1;
 for(const {cue,draw,refill} of tape){
  steps++;
  for(let i=0;i<3;i++){added+=refill[i];const total=stock[i]+refill[i];discard+=Math.max(0,total-4);stock[i]=Math.min(4,total);}
  const {action,q}=P.select({cue,loc},draw),moved=action!==loc;
  const reward=Number(stock[action]>0);stock[action]-=reward;food+=reward;moves+=Number(moved);
  const delta=110*reward-40-15*Number(moved);
  net+=delta;energy=Math.min(5000,energy+delta);loc=action;
  P.feedback(cue,action,reward,q,moved);
  if(energy<=0){live=0;break;}
 }
 const residual=stock.reduce((a,b)=>a+b,0);
 A.equal(6+added,discard+food+residual);
 return {seed,signal,arm,scheduled:tape.length,steps,food,moves,live,net,added,discard,residual,energy};
}
function aggregate(rows){
 const by=new Map(rows.map(r=>[[r.seed,r.signal,r.arm].join("/"),r]));
 A.equal(rows.length,320);A.equal(by.size,320);
 for(const r of rows){
  A.ok(seeds.includes(r.seed)&&signals.includes(r.signal)&&arms.includes(r.arm));
  A.equal(r.scheduled,N);A.ok(r.steps>0&&r.steps<=N&&r.food<=r.steps&&r.moves<=r.steps);
  A.equal(r.net,110*r.food-40*r.steps-15*r.moves);
  A.equal(6+r.added,r.discard+r.food+r.residual);
  A.equal(r.live,Number(r.energy>0));if(r.live)A.equal(r.steps,N);
 }
 const g=(name,signal,control,f,lo,hi=null)=>{
  const v=seeds.map(s=>f(by.get([s,signal,"adaptive"].join("/")))-f(by.get([s,signal,control].join("/"))));
  const m=avg(v),half=2.0395134463964077*Math.sqrt(v.reduce((a,x)=>a+(x-m)**2,0)/31/32);
  return {name,mean:m,ci:[m-half,m+half],lo,hi,pass:m-half>lo&&(hi===null||m+half<hi)};
 };
 const efficiency=r=>r.food/r.scheduled, survival=r=>r.live, energy=r=>r.net/100/r.scheduled;
 const gates=["uniform","fixedShort","fixedLong","failure2"].map(a=>g("food/"+a,"positive",a,efficiency,.015));
 gates.push(g("survival/failure2","positive","failure2",survival,-.05));
 gates.push(g("net-energy/failure2","positive","failure2",energy,-.025));
 gates.push(g("null-food/uniform","null","uniform",efficiency,-.03,.03));
 return {gates,passed:gates.every(g=>g.pass),samples:rows.length,scheduled:rows.length*N,steps:rows.reduce((s,r)=>s+r.steps,0),
 means:Object.fromEntries(signals.map(signal=>[signal,Object.fromEntries(arms.map(arm=>{const values=rows.filter(r=>r.arm===arm&&r.signal===signal);return [arm,{food:avg(values.map(efficiency)),survival:avg(values.map(survival)),energy:avg(values.map(energy))}];}))]))};
}
function test(){
 const hand=[{cue:[0,0],draw:0,refill:[0,0,0]},{cue:[0,0],draw:0,refill:[0,0,0]}, {cue:[0,0],draw:0,refill:[0,0,0]}];
 const r=run(0,"positive","adaptive",hand);
 A.equal(r.food,2);A.equal(r.residual,4);
 for(const arm of arms){
  const T=world(150900,512,"positive");
  A.deepEqual(T,world(150900,512,"positive"));A.deepEqual(run(150900,"positive",arm,T),run(150900,"positive",arm,T));
 }
 const fail=run(1,"positive","adaptive",Array.from({length:180},()=>hand[0]));
 A.equal(fail.live,0);A.ok(fail.steps<180);
 console.log("LIFE135: stock conservation, chosen reward, deterministic replay, stop on exhaustion OK");
}
if(require.main===module){
 const fs=require("node:fs"),[action,out]=process.argv.slice(2);
 if(action==="test")test();
 else if(action==="run"&&out){
  const rows=seeds.flatMap(s=>signals.flatMap(signal=>{const T=world(s,N,signal);return arms.map(a=>run(s,signal,a,T));}));
  fs.mkdirSync(out,{recursive:true});
  for(const [name,data] of [["worlds",rows],["summary",aggregate(rows)]])fs.writeFileSync(out+"/"+name+".json",JSON.stringify(data,null,2)+"\n");
 }else throw Error("test | run OUT");
}
