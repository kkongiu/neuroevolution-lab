"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072,seeds=Array.from({length:64},(_,i)=>160000+i),costs=[15,30,45],patterns=["stable","switch","null"],arms=["localFixed","localAdaptive","localUniform","costAdaptive","budgetFixed","contextual"],avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const s=fs.readFileSync(path.join(__dirname,"bai_life144_cost.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),"e317fb82421fd65db4d24dd4489b6fe5897898cf");
const end=s.indexOf("\nfunction summarize(rows)");A.ok(end>0);
const B=new Function("require","__dirname",s.slice(0,end)+"\nreturn {run,B,original};")(require,__dirname);
function summarize(rows){
 A.equal(rows.length,3456);const map=new Map(rows.map(r=>[[r.seed,r.cost,r.signal,r.arm].join("/"),r]));A.equal(map.size,3456);
 for(const r of rows){A.ok(seeds.includes(r.seed)&&costs.includes(r.cost)&&patterns.includes(r.signal)&&arms.includes(r.arm));A.equal(r.scheduled,N);A.equal(r.net,110*r.food-40*r.steps-r.cost*r.moves);A.equal(3+r.added,r.discard+r.food+r.residual);A.equal(r.live,Number(r.energy>0));if(r.live)A.equal(r.steps,N);A.equal(r.early.net,110*r.early.food-40*r.early.steps-r.cost*r.early.moves);A.equal(r.early.steps,Math.min(128,r.steps));}
 const e=r=>r.net/100/N,l=r=>r.live,get=(s,k,p,a)=>map.get([s,k,p,a].join("/"));
 const diff=(s,k,p,a,m)=>m(get(s,k,p,"costAdaptive"))-m(get(s,k,p,a));
 const gate=(name,fn,lo)=>{const d=seeds.map(fn),mean=avg(d),h=1.998340542520741*Math.sqrt(d.reduce((s,v)=>s+(v-mean)**2,0)/63/64);return {name,mean,ci:[mean-h,mean+h],lo,pass:mean-h>lo}};
 const absolute=(p,lo)=>{const mean=avg(seeds.map(s=>l(get(s,45,p,"costAdaptive"))));return {name:p+" absolute survival",mean,lo,pass:mean>=lo}};
 const gates=[gate("switch45 energy/localAdaptive",s=>diff(s,45,"switch","localAdaptive",e),0),gate("switch45 energy/localFixed",s=>diff(s,45,"switch","localFixed",e),-.025),gate("switch45 survival/localFixed",s=>diff(s,45,"switch","localFixed",l),-.05),gate("switch30 energy/budgetFixed",s=>diff(s,30,"switch","budgetFixed",e),-.025),gate("informative energy/localUniform",s=>avg(["stable","switch"].flatMap(p=>costs.map(k=>diff(s,k,p,"localUniform",e)))),0),gate("null energy/localFixed",s=>avg(costs.map(k=>diff(s,k,"null","localFixed",e))),-.025),absolute("switch",.9),absolute("null",.5)];
 const means={};for(const p of patterns)for(const k of costs){means[p+"/"+k]={};for(const a of arms){const rr=seeds.map(s=>get(s,k,p,a));means[p+"/"+k][a]={energy:avg(rr.map(e)),survival:avg(rr.map(l)),deaths:rr.filter(r=>!r.live).length,food:avg(rr.map(r=>r.food/N)),moves:avg(rr.map(r=>r.moves/N)),early:Object.fromEntries(["steps","moves","food","net"].map(x=>[x,avg(rr.map(r=>r.early[x]))]))};}}
 return {stage:145,trials:rows.length,scheduled:N*rows.length,steps:rows.reduce((s,r)=>s+r.steps,0),gates,passed:gates.every(g=>g.pass),means};
}
function test(){
 for(const p of patterns)for(const k of costs){const t=B.B.make(B.B.w,160900,1536,p);for(const a of arms){const r=B.run(160900,p,a,t,k);A.deepEqual(r,B.run(160900,p,a,t,k));if(["localFixed","localAdaptive","localUniform","contextual"].includes(a)){const {early,...rest}=r;A.deepEqual(rest,B.original.run(B.original.b,160900,p,a,t,k));}}}
 console.log("LIFE145 frozen comparator equivalence, deterministic replay and ledger OK");
}
if(process.argv[2]==="test")test();
else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(s=>patterns.flatMap(p=>{const t=B.B.make(B.B.w,s,N,p);return costs.flatMap(k=>arms.map(a=>B.run(s,p,a,t,k)));}));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summarize(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
