"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072,seeds=Array.from({length:32},(_,i)=>151000+i),caps=[1,2,4,8],signals=["positive","null"],arms=["adaptive","uniform","fixedShort","fixedLong","failure2"];
function base(cap){
 let s=fs.readFileSync(path.join(__dirname,"bai_life135_stock_bridge.js"),"utf8");
 const hash=crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex");
 const once=(a,b)=>{A.equal(s.split(a).length,2,a);s=s.replace(a,()=>b);};
 once("const stock=[2,2,2]","const stock=Array(3).fill(Math.min(2,"+cap+"))");
 once("total-4","total-"+cap);once("Math.min(4,total)","Math.min("+cap+",total)");
 once("A.equal(6+added","A.equal(3*Math.min(2,"+cap+")+added");
 const end=s.indexOf("if(require.main===module)");A.ok(end>0);
 return {...new Function("require",s.slice(0,end)+"\n;return {world,run};")(require),hash};
}
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
function summarize(rows){
 A.equal(rows.length,1280);const map=new Map(rows.map(r=>[[r.seed,r.cap,r.signal,r.arm].join("/"),r]));A.equal(map.size,1280);
 for(const r of rows){A.ok(seeds.includes(r.seed)&&caps.includes(r.cap)&&signals.includes(r.signal)&&arms.includes(r.arm));A.equal(r.scheduled,N);A.ok(r.steps>0&&r.steps<=N&&r.food<=r.steps&&r.moves<=r.steps);A.equal(r.net,110*r.food-40*r.steps-15*r.moves);A.equal(3*Math.min(2,r.cap)+r.added,r.discard+r.food+r.residual);A.equal(r.live,Number(r.energy>0));if(r.live)A.equal(r.steps,N);}
 const f=r=>r.food/N,e=r=>r.net/100/N,l=r=>r.live;
 const delta=(seed,c,s,b,metric)=>metric(map.get([seed,c,s,"adaptive"].join("/")))-metric(map.get([seed,c,s,b].join("/")));
 const gate=(name,fn,lo,hi=null)=>{const d=seeds.map(fn),mean=avg(d),h=2.0395134463964077*Math.sqrt(d.reduce((s,v)=>s+(v-mean)**2,0)/31/32);return {name,mean,ci:[mean-h,mean+h],lo,hi,pass:mean-h>lo&&(hi===null||mean+h<hi)}};
 const gates=[gate("capacity interaction",s=>delta(s,1,"positive","uniform",f)-delta(s,4,"positive","uniform",f),.015),...["uniform","fixedShort","fixedLong"].map(a=>gate("cap1 food/"+a,s=>delta(s,1,"positive",a,f),.015)),gate("cap1 null",s=>delta(s,1,"null","uniform",f),-.03,.03),gate("cap1 survival",s=>delta(s,1,"positive","failure2",l),-.05),gate("cap1 energy",s=>delta(s,1,"positive","failure2",e),-.025)];
 const means=Object.fromEntries(caps.map(c=>[c,Object.fromEntries(signals.map(s=>[s,Object.fromEntries(arms.map(a=>{const rr=seeds.map(seed=>map.get([seed,c,s,a].join("/")));return [a,{food:avg(rr.map(f)),survival:avg(rr.map(l)),energy:avg(rr.map(e)),moves:avg(rr.map(r=>r.moves/N)),overflow:avg(rr.map(r=>r.discard/N))}]}))]))]));
 return {stage:136,trials:rows.length,scheduled:rows.length*N,steps:rows.reduce((s,r)=>s+r.steps,0),gates,passed:gates.every(g=>g.pass),means};
}
function test(){
 for(const c of caps){const b=base(c),t=b.world(151900,128,"positive");for(const a of arms){const r=b.run(151900,"positive",a,t);A.deepEqual(r,b.run(151900,"positive",a,t));A.equal(3*Math.min(2,c)+r.added,r.discard+r.food+r.residual);}}
 console.log("LIFE136 capacity, conservation, deterministic replay OK");
}
function run(out){const rows=[];for(const c of caps){const b=base(c);for(const seed of seeds)for(const signal of signals){const t=b.world(seed,N,signal);for(const arm of arms)rows.push({...b.run(seed,signal,arm,t),cap:c});}}fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summarize(rows),null,2));console.log(JSON.stringify(summarize(rows)));}
if(require.main===module){if(process.argv[2]==="test")test();else if(process.argv[2]==="run"&&process.argv[3])run(process.argv[3]);else throw Error("test|run OUT");}
