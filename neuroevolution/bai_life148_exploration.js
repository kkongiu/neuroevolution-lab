"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072,seeds=Array.from({length:64},(_,i)=>163000+i),costs=[15,45],patterns=["stable","switch","null"],arms=["localFixed","costAdaptive","sharedResidual","residualLow","residualEnergy","residualStress"],avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const src=fs.readFileSync(path.join(__dirname,"bai_life147_shared.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"9c5c17ff76497c2bdddeae5c538c54f9f09f979c");
const end=src.indexOf("\nfunction summarize(rows)");A.ok(end>0);
const prefix=src.slice(0,end),load=x=>new Function("require","__dirname",x+"\nreturn {run,B};")(require,__dirname),original=load(prefix);
let mod=prefix;
function once(a,b){A.equal(mod.split(a).length,2,a);mod=mod.replace(a,()=>b);}
once('let energy=2700','let stress=.5,epsilonSum=0,energy=2700');
once('arm==="sharedResidual"?','(arm==="sharedResidual"||arm.startsWith("residual"))?');
once('eps=.15;','eps=arm==="residualLow"?.05:arm==="residualEnergy"?.05+.20*energy/5000:arm==="residualStress"?.05+.20*stress:.15; A.ok(eps>=.05&&eps<=.250000000000001);epsilonSum+=eps;');
once('if(arm==="sharedResidual")R','if(arm==="sharedResidual"||arm.startsWith("residual"))R');
once('stock[a]-=r;','stress=.95*stress+.05*Number(delta<0);stock[a]-=r;');
once('visited:Q.size','visited:Q.size,epsilonSum');
const M=load(mod),W=original.B.B.B;
function run(seed,p,a,t,k){
 if(a==="localFixed"||a==="costAdaptive")return original.B.run(seed,p,a,t,k);
 return M.run(seed,p,a,t,k);
}
function ledger(r){original.B.ledger(r);if(r.occupancy){A.equal(r.occupancy.reduce((s,v)=>s+v,0),r.steps);A.equal(r.updates,r.steps);A.ok(r.epsilonSum/r.steps>=.05-1e-12&&r.epsilonSum/r.steps<=.25+1e-12);}}
function summarize(rows){
 A.equal(rows.length,2304);const map=new Map(rows.map(r=>[[r.seed,r.cost,r.signal,r.arm].join("/"),r]));A.equal(map.size,rows.length);
 for(const r of rows){A.ok(seeds.includes(r.seed)&&costs.includes(r.cost)&&patterns.includes(r.signal)&&arms.includes(r.arm));A.equal(r.scheduled,N);ledger(r);}
 const get=(s,k,p,a)=>map.get([s,k,p,a].join("/")),e=r=>r.net/100/N,l=r=>r.live;
 const gate=(name,k,a,b,m,lo)=>{const d=seeds.map(s=>m(get(s,k,"switch",a))-m(get(s,k,"switch",b))),mean=avg(d),h=1.998340542520741*Math.sqrt(d.reduce((s,v)=>s+(v-mean)**2,0)/63/64);return {name,mean,ci:[mean-h,mean+h],lo,pass:mean-h>lo}};
 const absolute=avg(seeds.map(s=>l(get(s,45,"null","residualEnergy"))));
 const gates=[gate("energy/base net",45,"residualEnergy","sharedResidual",e,0),gate("energy/low net",45,"residualEnergy","residualLow",e,0),gate("energy/base survival",45,"residualEnergy","sharedResidual",l,-.05),gate("energy/low net cost15",15,"residualEnergy","residualLow",e,0),gate("stress/base net",45,"residualStress","sharedResidual",e,0),{name:"null45 energy absolute survival",mean:absolute,lo:.5,pass:absolute>=.5}];
 const means={};for(const p of patterns)for(const k of costs){means[p+"/"+k]={};for(const a of arms){const rr=seeds.map(s=>get(s,k,p,a));means[p+"/"+k][a]={energy:avg(rr.map(e)),survival:avg(rr.map(l)),deaths:rr.filter(r=>!r.live).length,food:avg(rr.map(r=>r.food/N)),moves:avg(rr.map(r=>r.moves/N)),early:Object.fromEntries(["steps","moves","food","net"].map(x=>[x,avg(rr.map(r=>r.early[x]))])),...(rr[0].epsilonSum!==undefined?{epsilon:avg(rr.map(r=>r.epsilonSum/r.steps))}:{})};}}
 return {stage:148,trials:rows.length,scheduled:N*rows.length,steps:rows.reduce((s,r)=>s+r.steps,0),gates,passed:gates.every(g=>g.pass),means};
}
if(process.argv[2]==="test"){
 for(const p of patterns)for(const k of costs){const t=W.make(W.w,163900,1536,p);for(const a of arms){const r=run(163900,p,a,t,k);ledger(r);A.deepEqual(r,run(163900,p,a,t,k));if(a==="sharedResidual"){const {epsilonSum,...rest}=r;A.deepEqual(rest,original.run(163900,p,a,t,k));}if(a==="residualLow")A.ok(Math.abs(r.epsilonSum/r.steps-.05)<1e-12);}}
 console.log("LIFE148 replay, frozen residual equivalence, epsilon bounds and ledgers OK");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(s=>patterns.flatMap(p=>{const t=W.make(W.w,s,N,p);return costs.flatMap(k=>arms.map(a=>run(s,p,a,t,k)));}));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summarize(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
