"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072,seeds=Array.from({length:32},(_,i)=>152000+i),caps=[1,4],factors=[.65,.85],signals=["positive","null"],arms=["adaptive","uniform","fixedShort","fixedLong","failure2"];
function base(cap,factor){
 let s=fs.readFileSync(path.join(__dirname,"bai_life135_stock_bridge.js"),"utf8");
 A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),"2e5e6ab828f5065cc8141c162d934b7ea0a2cc88");
 const once=(a,b)=>{A.equal(s.split(a).length,2,a);s=s.replace(a,()=>b);};
 once("const stock=[2,2,2]","const stock=Array(3).fill(Math.min(2,"+cap+"))");
 once("total-4","total-"+cap);once("Math.min(4,total)","Math.min("+cap+",total)");
 once("A.equal(6+added","A.equal(3*Math.min(2,"+cap+")+added");
 once('(signal==="null"?.30:i===cue[active]?.78:.15)','('+factor+'*(signal==="null"?.30:i===cue[active]?.78:.15))');
 const end=s.indexOf("if(require.main===module)");A.ok(end>0);
 return new Function("require",s.slice(0,end)+"\n;return {world,run};")(require);
}
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
function summarize(rows){
 A.equal(rows.length,1280);const map=new Map(rows.map(r=>[[r.seed,r.cap,r.factor,r.signal,r.arm].join("/"),r]));A.equal(map.size,1280);
 for(const r of rows){A.ok(seeds.includes(r.seed)&&caps.includes(r.cap)&&factors.includes(r.factor)&&signals.includes(r.signal)&&arms.includes(r.arm));A.equal(r.scheduled,N);A.ok(r.steps>0&&r.steps<=N&&r.food<=r.steps&&r.moves<=r.steps);A.equal(r.net,110*r.food-40*r.steps-15*r.moves);A.equal(3*Math.min(2,r.cap)+r.added,r.discard+r.food+r.residual);A.equal(r.live,Number(r.energy>0));if(r.live)A.equal(r.steps,N);}
 const f=r=>r.food/N,e=r=>r.net/100/N,l=r=>r.live;
 const delta=(seed,signal,b,metric)=>metric(map.get([seed,1,.85,signal,"adaptive"].join("/")))-metric(map.get([seed,1,.85,signal,b].join("/")));
 const gate=(name,fn,lo,hi=null)=>{const d=seeds.map(fn),mean=avg(d),h=2.0395134463964077*Math.sqrt(d.reduce((s,v)=>s+(v-mean)**2,0)/31/32);return {name,mean,ci:[mean-h,mean+h],lo,hi,pass:mean-h>lo&&(hi===null||mean+h<hi)}};
 const gates=[...["uniform","fixedShort","fixedLong"].map(a=>gate("food/"+a,s=>delta(s,"positive",a,f),0)),...["uniform","failure2"].map(a=>gate("survival/"+a,s=>delta(s,"positive",a,l),-.05)),...["uniform","failure2"].map(a=>gate("energy/"+a,s=>delta(s,"positive",a,e),-.025)),gate("null food",s=>delta(s,"null","uniform",f),-.03,.03)];
 const means=Object.fromEntries(caps.flatMap(c=>factors.map(k=>[c+"/"+k,Object.fromEntries(signals.map(s=>[s,Object.fromEntries(arms.map(a=>{const rr=seeds.map(seed=>map.get([seed,c,k,s,a].join("/")));return [a,{food:avg(rr.map(f)),survival:avg(rr.map(l)),energy:avg(rr.map(e)),moves:avg(rr.map(r=>r.moves/N)),overflow:avg(rr.map(r=>r.discard/N))}]}))]))])));
 return {stage:137,trials:rows.length,scheduled:rows.length*N,steps:rows.reduce((s,r)=>s+r.steps,0),gates,passed:gates.every(g=>g.pass),means};
}
function test(){
 for(const c of caps)for(const k of factors){const b=base(c,k),t=b.world(152900,128,"positive");A.deepEqual(t,b.world(152900,128,"positive"));for(const a of arms){const r=b.run(152900,"positive",a,t);A.deepEqual(r,b.run(152900,"positive",a,t));A.equal(3*Math.min(2,c)+r.added,r.discard+r.food+r.residual);}}
 for(const c of caps){const a=base(c,.65).world(152900,128,"positive"),b=base(c,.85).world(152900,128,"positive");for(let t=0;t<a.length;t++){A.deepEqual(a[t].cue,b[t].cue);A.equal(a[t].draw,b[t].draw);for(let z=0;z<3;z++)A.ok(a[t].refill[z]<=b[t].refill[z]);}}
 console.log("LIFE137 scarcity, paired tapes, conservation, deterministic replay OK");
}
function run(out){const rows=[];for(const c of caps)for(const k of factors){const b=base(c,k);for(const seed of seeds)for(const signal of signals){const t=b.world(seed,N,signal);for(const arm of arms)rows.push({...b.run(seed,signal,arm,t),cap:c,factor:k});}}const summary=summarize(rows);fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summary,null,2));console.log(JSON.stringify(summary));}
if(require.main===module){if(process.argv[2]==="test")test();else if(process.argv[2]==="run"&&process.argv[3])run(process.argv[3]);else throw Error("test|run OUT");}
