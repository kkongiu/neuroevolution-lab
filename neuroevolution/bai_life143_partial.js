"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072,seeds=Array.from({length:32},(_,i)=>158000+i),costs=[15,45],patterns=["stable","switch","null"],arms=["contextual","localFixed","localAdaptive","localUniform"];
const clip=(x,l,h)=>Math.max(l,Math.min(x,h)),avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
function load(){
 const s=fs.readFileSync(path.join(__dirname,"bai_life141_shift.js"),"utf8");
 A.equal(crypto.createHash("sha256").update(s).digest("hex"),"cabbf08355fef9b3e747681a814b2008ec62f1d42ca8a0ab51ce672fd63c1212");
 const end='\nif(process.argv[2]==="test")';A.equal(s.split(end).length,2);
 return new Function("require","__dirname",s.split(end)[0]+"\nreturn {make,w,b};")(require,__dirname);
}
function policy(){
 let z=0,previous=0;const scores=[0,0,0,0];
 return {prob(cue,loc){const ctx=2*Number(cue[0]===cue[1])+previous,w=clip(.5+z/.65,.05,.95),m=clip(.5+scores[ctx]/.65,.05,.95),cp=[0,0,0];cp[cue[0]]+=w;cp[cue[1]]+=1-w;return {ctx,cp,p:cp.map((x,i)=>.05+.85*(m*x+(1-m)*Number(i===loc)))};},
 feedback(cue,loc,a,r,q,ctx,cp,cost){z=clip(.94*z+.06*(r-.35)*(Number(a===cue[0])-Number(a===cue[1]))/q,-1,1);scores[ctx]=clip(.94*scores[ctx]+.06*((110*r-40-cost*Number(a!==loc))/100-.1)*(cp[a]-Number(a===loc))/q,-1,1);previous=r;}};
}
function run(b,seed,signal,arm,tape,cost){
 if(arm==="contextual")return b.run(seed,signal,arm,tape,1,cost);
 const P=policy(),stock=[1,1,1];let z=0,net=0,energy=2700,steps=0,food=0,moves=0,loc=0,added=0,discard=0,live=1;
 for(const {cue,draw,refill} of tape){
 steps++;for(let i=0;i<3;i++){added+=refill[i];const total=stock[i]+refill[i];discard+=Math.max(0,total-1);stock[i]=Math.min(1,total);}
 const {ctx,cp,p}=P.prob(cue,loc),u=p.map((_,i)=>i===loc?0:.5),local=stock[loc]>0,m=clip(.5+z/.65,.05,.95);
 const q=local?p.map((_,i)=>Number(i===loc)):arm==="localFixed"?p:arm==="localUniform"?u:p.map((x,i)=>m*x+(1-m)*u[i]);
 const a=draw<q[0]?0:draw<q[0]+q[1]?1:2;A.ok(q[a]>0);if(local)A.equal(a,loc);
 const r=Number(stock[a]>0),moved=a!==loc;stock[a]-=r;food+=r;moves+=Number(moved);
 const delta=110*r-40-cost*Number(moved);net+=delta;energy=Math.min(5000,energy+delta);
 if(!local&&arm==="localAdaptive")z=clip(.94*z+.06*(r-.35)*(p[a]-u[a])/q[a],-1,1);
 P.feedback(cue,loc,a,r,q[a],ctx,cp,cost);loc=a;if(energy<=0){live=0;break;}
 }
 const residual=stock.reduce((a,b)=>a+b,0);A.equal(3+added,discard+food+residual);A.equal(net,110*food-40*steps-cost*moves);
 return {seed,signal,arm,cap:1,cost,scheduled:tape.length,steps,food,moves,live,net,added,discard,residual,energy};
}
function summarize(rows){
 A.equal(rows.length,768);const map=new Map(rows.map(r=>[[r.seed,r.cost,r.signal,r.arm].join("/"),r]));A.equal(map.size,768);
 for(const r of rows){A.ok(seeds.includes(r.seed)&&costs.includes(r.cost)&&patterns.includes(r.signal)&&arms.includes(r.arm));A.equal(r.scheduled,N);A.equal(r.net,110*r.food-40*r.steps-r.cost*r.moves);A.equal(3+r.added,r.discard+r.food+r.residual);A.equal(r.live,Number(r.energy>0));if(r.live)A.equal(r.steps,N);}
 const e=r=>r.net/100/N,l=r=>r.live,get=(s,k,p,a)=>map.get([s,k,p,a].join("/"));
 const gate=(name,p,b,metric,lo)=>{const d=seeds.map(s=>metric(get(s,45,p,"localAdaptive"))-metric(get(s,45,p,b))),mean=avg(d),h=2.0395134463964077*Math.sqrt(d.reduce((s,v)=>s+(v-mean)**2,0)/31/32);return {name,mean,ci:[mean-h,mean+h],lo,pass:mean-h>lo}};
 const gates=[gate("switch survival/contextual","switch","contextual",l,0),gate("switch energy/localUniform","switch","localUniform",e,0),gate("switch energy/localFixed","switch","localFixed",e,-.025),gate("stable survival/contextual","stable","contextual",l,-.05),gate("null energy/localUniform","null","localUniform",e,-.025)];
 const means={};for(const p of patterns)for(const k of costs){means[p+"/"+k]={};for(const a of arms){const rr=seeds.map(s=>get(s,k,p,a));means[p+"/"+k][a]={energy:avg(rr.map(e)),survival:avg(rr.map(l)),deaths:rr.filter(r=>!r.live).length,food:avg(rr.map(r=>r.food/N)),moves:avg(rr.map(r=>r.moves/N))};}}
 return {stage:143,trials:rows.length,scheduled:N*rows.length,steps:rows.reduce((s,r)=>s+r.steps,0),gates,passed:gates.every(g=>g.pass),means};
}
const {make,w,b}=load();
if(process.argv[2]==="test"){
 for(const p of patterns)for(const k of costs)for(const a of arms){const t=make(w,158900,1536,p);A.deepEqual(run(b,158900,p,a,t,k),run(b,158900,p,a,t,k));}
 const t=Array.from({length:8},()=>({cue:[1,2],draw:.99,refill:[1,0,0]}));for(const a of arms.slice(1)){const r=run(b,158900,"stable",a,t,45);A.equal(r.moves,0);A.equal(r.food,8);}
 console.log("LIFE143 deterministic replay, local stay and ledger OK");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(s=>patterns.flatMap(p=>{const t=make(w,s,N,p);return costs.flatMap(k=>arms.map(a=>run(b,s,p,a,t,k)));}));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summarize(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
