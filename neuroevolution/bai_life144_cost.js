"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072,seeds=Array.from({length:32},(_,i)=>159000+i),costs=[15,45],patterns=["stable","switch","null"],arms=["localFixed","localAdaptive","localUniform","costAdaptive","budgetFixed"],avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const s=fs.readFileSync(path.join(__dirname,"bai_life143_partial.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),"073cfc0303a3065bf1cf2b2b808ce69256d4d2fe");
const end=s.indexOf("\nfunction summarize(rows)");A.ok(end>0);
const src=s.slice(0,end),load=x=>new Function("require","__dirname",x+"\nreturn {run,...load()};")(require,__dirname);
const original=load(src);
let mod=src;
function once(a,b){A.equal(mod.split(a).length,2,a);mod=mod.replace(a,()=>b);}
once('arm==="localUniform"?u:p.map','arm==="localUniform"?u:arm==="budgetFixed"?p.map((x,i)=>(1-cost/110)*x+cost/110*Number(i===loc)):p.map');
once('if(!local&&arm==="localAdaptive")z=clip(.94*z+.06*(r-.35)', 'if(!local&&(arm==="localAdaptive"||arm==="costAdaptive"))z=clip(.94*z+.06*(arm==="costAdaptive"?delta/100-.1:r-.35)');
const B=load(mod);
function run(seed,p,a,t,k){const r=B.run(B.b,seed,p,a,t,k),early=B.run(B.b,seed,p,a,t.slice(0,128),k);return {...r,early:{steps:early.steps,moves:early.moves,food:early.food,net:early.net}};}
function summarize(rows){
 A.equal(rows.length,960);const map=new Map(rows.map(r=>[[r.seed,r.cost,r.signal,r.arm].join("/"),r]));A.equal(map.size,960);
 for(const r of rows){A.ok(seeds.includes(r.seed)&&costs.includes(r.cost)&&patterns.includes(r.signal)&&arms.includes(r.arm));A.equal(r.scheduled,N);A.equal(r.net,110*r.food-40*r.steps-r.cost*r.moves);A.equal(3+r.added,r.discard+r.food+r.residual);A.equal(r.live,Number(r.energy>0));if(r.live)A.equal(r.steps,N);A.equal(r.early.net,110*r.early.food-40*r.early.steps-r.cost*r.early.moves);A.equal(r.early.steps,Math.min(128,r.steps));}
 const e=r=>r.net/100/N,l=r=>r.live,get=(s,k,p,a)=>map.get([s,k,p,a].join("/"));
 const gate=(name,p,b,metric,lo)=>{const d=seeds.map(s=>metric(get(s,45,p,"costAdaptive"))-metric(get(s,45,p,b))),mean=avg(d),h=2.0395134463964077*Math.sqrt(d.reduce((s,v)=>s+(v-mean)**2,0)/31/32);return {name,mean,ci:[mean-h,mean+h],lo,pass:mean-h>lo}};
 const gates=[gate("switch energy/localAdaptive","switch","localAdaptive",e,0),gate("switch energy/localFixed","switch","localFixed",e,-.025),gate("switch energy/budgetFixed","switch","budgetFixed",e,-.025),gate("switch survival/localFixed","switch","localFixed",l,-.05),gate("null energy/localUniform","null","localUniform",e,-.025)];
 const means={};for(const p of patterns)for(const k of costs){means[p+"/"+k]={};for(const a of arms){const rr=seeds.map(s=>get(s,k,p,a));means[p+"/"+k][a]={energy:avg(rr.map(e)),survival:avg(rr.map(l)),deaths:rr.filter(r=>!r.live).length,food:avg(rr.map(r=>r.food/N)),moves:avg(rr.map(r=>r.moves/N)),early:Object.fromEntries(["steps","moves","food","net"].map(x=>[x,avg(rr.map(r=>r.early[x]))]))};}}
 return {stage:144,trials:rows.length,scheduled:N*rows.length,steps:rows.reduce((s,r)=>s+r.steps,0),gates,passed:gates.every(g=>g.pass),means};
}
if(process.argv[2]==="test"){
 for(const p of patterns)for(const k of costs){const t=B.make(B.w,159900,1536,p);for(const a of arms){const r=run(159900,p,a,t,k);A.deepEqual(r,run(159900,p,a,t,k));if(["localFixed","localAdaptive","localUniform"].includes(a)){const {early,...rest}=r;A.deepEqual(rest,original.run(original.b,159900,p,a,t,k));}}}
 const t=Array.from({length:8},()=>({cue:[1,2],draw:.99,refill:[1,0,0]}));for(const a of arms){const r=run(159900,"stable",a,t,45);A.equal(r.moves,0);A.equal(r.food,8);}
 console.log("LIFE144 deterministic replay, local stay, ledger and 18 frozen comparator fixtures OK");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(s=>patterns.flatMap(p=>{const t=B.make(B.w,s,N,p);return costs.flatMap(k=>arms.map(a=>run(s,p,a,t,k)));}));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summarize(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
