"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072,seeds=Array.from({length:64},(_,i)=>165000+i),costs=[15,45],patterns=["stable","switch","null"],arms=["localFixed","residualZero","residualMinimal","residualLow","sharedResidual","residualUncertainty","residualPrediction","residualDecay"],avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const src=fs.readFileSync(path.join(__dirname,"bai_life148_exploration.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"8bab156f3618e7be332c7732ba104a7122648a30");
const end=src.indexOf("\nfunction summarize(rows)");A.ok(end>0);
const prefix=src.slice(0,end),load=x=>new Function("require","__dirname",x+"\nreturn {run,W,ledger};")(require,__dirname),original=load(prefix);
let mod=prefix;
function once(a,b){A.equal(mod.split(a).length,2,a);mod=mod.replace(a,()=>b);}
once('const M=load(mod),W=original.B.B.B;',`const base148=mod;
function patch(a,b){A.equal(mod.split(a).length,2,a);mod=mod.replace(a,()=>b);}
patch('let stress=.5,epsilonSum=0,energy=2700','let stress=.5,epsilonSum=0,energy=2700,errorEMA=.5,fast=0,slow=0,firstSum=0,lastSum=0,firstCount=0,lastCount=0;const visits=new Map();let recentEps=[]');
patch('const q=Q.get(k),v=','const q=Q.get(k);if(!visits.has(k))visits.set(k,[0,0,0]);const counts=visits.get(k),v=');
patch('eps=arm==="residualLow"?.05:', 'eps=arm==="residualZero"?0:arm==="residualMinimal"?.01:arm==="residualUncertainty"?.01+.14*counts.reduce((s,n)=>s+1/Math.sqrt(1+n),0)/3:arm==="residualPrediction"?.01+.14*Math.min(1,errorEMA):arm==="residualDecay"?.01+.14*Math.min(1,Math.max(0,slow-fast)):arm==="residualLow"?.05:');
patch('A.ok(eps>=.05&&eps<=.250000000000001);epsilonSum+=eps;', 'A.ok(eps>=0&&eps<=.250000000000001);epsilonSum+=eps;if(steps<=512){firstSum+=eps;firstCount++;}recentEps.push(eps);if(recentEps.length>512)recentEps.shift();');
patch('const err=delta/100-v[rel];','const err=delta/100-v[rel];counts[rel]++;errorEMA=.95*errorEMA+.05*Math.abs(err);fast=.90*fast+.10*delta/100;slow=.99*slow+.01*delta/100;');
patch('visited:Q.size,epsilonSum','visited:Q.size,epsilonSum,epsilonFirst:firstSum/firstCount,epsilonLast:recentEps.reduce((s,v)=>s+v,0)/recentEps.length');
const M=load(mod),W=original.B.B.B;`);
once('r.epsilonSum/r.steps>=.05-1e-12','r.epsilonSum/r.steps>=-1e-12');
const engine=load(mod);
function run(seed,p,a,t,k){return engine.run(seed,p,a,t,k);}
function summarize(rows){
 A.equal(rows.length,3072);const map=new Map(rows.map(r=>[[r.seed,r.cost,r.signal,r.arm].join("/"),r]));A.equal(map.size,rows.length);
 for(const r of rows){A.ok(seeds.includes(r.seed)&&costs.includes(r.cost)&&patterns.includes(r.signal)&&arms.includes(r.arm));A.equal(r.scheduled,N);engine.ledger(r);if(r.epsilonSum!==undefined){for(const x of [r.epsilonSum/r.steps,r.epsilonFirst,r.epsilonLast])A.ok(Number.isFinite(x)&&x>=-1e-12&&x<=.15+1e-12);}}
 const get=(s,k,p,a)=>map.get([s,k,p,a].join("/")),e=r=>r.net/100/N,l=r=>r.live;
 const gate=(name,k,a,b,m,lo)=>{const d=seeds.map(s=>m(get(s,k,"switch",a))-m(get(s,k,"switch",b))),mean=avg(d),h=1.998340542520741*Math.sqrt(d.reduce((s,v)=>s+(v-mean)**2,0)/63/64);return {name,mean,ci:[mean-h,mean+h],lo,pass:mean-h>lo}};
 const absolute=avg(seeds.map(s=>l(get(s,45,"null","residualDecay"))));
 const gates=[gate("low/base energy",45,"residualLow","sharedResidual",e,0),gate("decay/low energy",45,"residualDecay","residualLow",e,0),gate("decay/low survival",45,"residualDecay","residualLow",l,-.05),gate("decay/low energy cost15",15,"residualDecay","residualLow",e,-.025),gate("decay/fixed survival",45,"residualDecay","localFixed",l,-.05),{name:"null45 decay absolute survival",mean:absolute,lo:.5,pass:absolute>=.5}];
 const means={};for(const p of patterns)for(const k of costs){means[p+"/"+k]={};for(const a of arms){const rr=seeds.map(s=>get(s,k,p,a));means[p+"/"+k][a]={energy:avg(rr.map(e)),survival:avg(rr.map(l)),deaths:rr.filter(r=>!r.live).length,food:avg(rr.map(r=>r.food/N)),moves:avg(rr.map(r=>r.moves/N)),early:Object.fromEntries(["steps","moves","food","net"].map(x=>[x,avg(rr.map(r=>r.early[x]))])),...(rr[0].epsilonSum!==undefined?{epsilon:avg(rr.map(r=>r.epsilonSum/r.steps)),epsilonFirst:avg(rr.map(r=>r.epsilonFirst)),epsilonLast:avg(rr.map(r=>r.epsilonLast))}:{})};}}
 return {stage:149,trials:rows.length,scheduled:N*rows.length,steps:rows.reduce((s,r)=>s+r.steps,0),gates,passed:gates.every(g=>g.pass),means};
}
if(process.argv[2]==="test"){
 for(const p of patterns)for(const k of costs){const t=engine.W.make(engine.W.w,165900,1536,p);for(const a of arms){const r=run(165900,p,a,t,k);engine.ledger(r);A.deepEqual(r,run(165900,p,a,t,k));if(["localFixed","residualLow","sharedResidual"].includes(a)){const {epsilonFirst,epsilonLast,...rest}=r;A.deepEqual(rest,original.run(165900,p,a,t,k));}if(a==="residualZero")A.equal(r.epsilonSum,0);if(a==="residualMinimal")A.ok(Math.abs(r.epsilonSum/r.steps-.01)<1e-12);}}
 console.log("LIFE149 replay, exact frozen references, exploration controls and ledgers OK");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(s=>patterns.flatMap(p=>{const t=engine.W.make(engine.W.w,s,N,p);return costs.flatMap(k=>arms.map(a=>run(s,p,a,t,k)));}));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summarize(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
