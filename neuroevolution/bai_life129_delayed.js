"use strict";
// LIFE129 protocol e644af86b0830ab2f643b634ca60e211e4c60ce6
const check=(v,m="invariant")=>{if(!v)throw Error(m);};
const range=n=>Array.from({length:n},(_,i)=>i),avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
function rng(seed){let s=seed>>>0;return ()=>{s=(s+0x6d2b79f5)>>>0;let t=s;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296;};}
function mapping(seed){const r=rng(seed*713+99),a=[0,0,1,1];for(let i=3;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
function draw(r,map,task,delay){const cue=Math.floor(r()*4),other=Number(r()<.5),explore=r()<.1,pick=Number(r()<.5),tie=Number(r()<.5),u=r();return {cue,target:task==="positive"?map[cue]:other,explore,pick,tie,u,delay};}
function model(mode){const n=range(5).map(()=>[0,0]),s=range(5).map(()=>[0,0]);return {mode,n,s};}
function key(mode,cue,delay){let register=cue,amplitude=1;for(let t=0;t<delay;t++)if(mode==="trace")amplitude*=Math.pow(.5,.25);if(mode==="memoryless"||mode==="erased"||mode==="frozen"||(mode==="trace"&&amplitude<.125))return 4;if(mode==="shifted")register=(register+1)%4;return register;}
function decide(m,mode,o,learn){const k=key(mode,o.cue,o.delay),p=m.n[k].map((n,a)=>(m.s[k][a]+1)/(n+2));const a=o.explore?o.pick:p[0]===p[1]?o.tie:Number(p[1]>p[0]),correct=Number(a===o.target),reward=Number(o.u<(correct?.85:.15));if(learn&&mode!=="frozen"){for(const k2 of new Set([k,4])){m.n[k2][a]++;m.s[k2][a]+=reward;}}return {correct,reward};}
function evaluate(){const rows=[],train=[],seeds=range(32).map(i=>132000+i),delays=[2,8,16,32,64],arms=["persistent","erased","shifted","memoryless","trace","frozen"];
for(const seed of seeds){const map=mapping(seed);check(map.reduce((a,b)=>a+b,0)===2);
for(const task of ["positive","negative"]){const models=Object.fromEntries(["persistent","memoryless","trace","frozen"].map(a=>[a,model(a)])),r=rng(seed*2579+201);
const sums=Object.fromEntries(Object.keys(models).map(a=>[a,0]));
for(let j=0;j<1024;j++){const delay=[2,8,16][Math.floor(r()*3)],o=draw(r,map,task,delay);for(const a of Object.keys(models))sums[a]+=decide(models[a],a,o,true).reward;}
for(const a of Object.keys(models))train.push({seed,task,arm:a,reward:sums[a]/1024,decisions:1024});
const before=JSON.stringify(models);
for(const delay of delays){const t=rng(seed*8117+delay*101+307),totals=Object.fromEntries(arms.map(a=>[a,{reward:0,correct:0}]));
for(let j=0;j<512;j++){const o=draw(t,map,task,delay);for(const a of arms){const m=models[a]??models.persistent,q=decide(m,a,o,false);totals[a].reward+=q.reward;totals[a].correct+=q.correct;}}
for(const a of arms)rows.push({seed,task,delay,arm:a,reward:totals[a].reward/512,accuracy:totals[a].correct/512,decisions:512});
}check(JSON.stringify(models)===before,"frozen test");}}
const lookup=new Map(rows.map(r=>[r.seed+"/"+r.task+"/"+r.delay+"/"+r.arm,r]));check(lookup.size===32*2*5*6);
const stat=(task,ds,a,b)=>{const d=seeds.map(seed=>avg(ds.map(delay=>lookup.get(seed+"/"+task+"/"+delay+"/"+a).reward-lookup.get(seed+"/"+task+"/"+delay+"/"+b).reward))),mean=avg(d),h=2.040*Math.sqrt(d.reduce((s,x)=>s+(x-mean)**2,0)/31/32);return {mean,ci:[mean-h,mean+h],differences:d};};
const means={};for(const task of ["positive","negative"])for(const delay of delays)means[task+"/"+delay]=Object.fromEntries(arms.map(a=>[a,avg(seeds.map(seed=>lookup.get(seed+"/"+task+"/"+delay+"/"+a).reward))]));
const contrasts={};for(const task of ["positive","negative"])for(const a of arms.slice(1))contrasts[task+"/"+a]=stat(task,[32,64],"persistent",a);
const gates=["erased","memoryless","shifted"].map(a=>({name:"positive/"+a,pass:contrasts["positive/"+a].ci[0]>0}));const neg=contrasts["negative/erased"].ci;gates.push({name:"negative equivalence",pass:neg[0]>-.03&&neg[1]<.03});
return {stage:129,seeds,delays,arms,rows,train,means,contrasts,gates,passed:gates.every(g=>g.pass),trainDecisions:train.reduce((s,r)=>s+r.decisions,0),testDecisions:rows.reduce((s,r)=>s+r.decisions,0)};}
if(typeof require!=="undefined"&&require.main===module)console.log(JSON.stringify(evaluate()));
