"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072,seeds=Array.from({length:64},(_,i)=>170000+i),profiles=["stable","switch","null","burst"],costs=[15,45];
const arms=["localFixed","residualZero","residualZeroForecast","residualZeroRate","trustExperience","timeRamp","clockPooled","clockFrozen"];
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const src=fs.readFileSync(path.join(__dirname,"bai_life153_reliance.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"7a34856e553b03eca83a6cd4a799122e1c65a384");
const end=src.indexOf("\nfunction summarize(rows)");A.ok(end>0);
const prefix=src.slice(0,end), load=s=>new Function("require","__dirname",s+"\nreturn {run,ledger,predictor,W:base.engine.W};")(require,__dirname);
const old=load(prefix);
let modified=prefix;
function patch(a,b){A.equal(modified.split(a).length,2,a);modified=modified.replace(a,()=>b);}
patch('arm==="residualZeroRate"?pooledYes/pooledTotal:', 'arm==="clockFrozen"?.5:(arm==="residualZeroRate"||arm==="clockPooled")?pooledYes/pooledTotal:');
patch('arm==="timeRamp"?ticks/(ticks+64)', '(arm==="timeRamp"||arm==="clockPooled"||arm==="clockFrozen")?ticks/(ticks+64)');
const {run,ledger,predictor,W}=load(modified);
const count=v=>v.reduce((s,x)=>s+x,0);
function compact(tape){
 return Array.from({length:Math.ceil(tape.length/16)},(_,j)=>{
  const block=tape.slice(16*j,16*j+16);
  const vectors=block.map(row=>row.refill).sort((a,b)=>count(b)-count(a));
  // Alternate which edge receives compacted refill; no change to the original action draws/cues.
  if(j%2)vectors.reverse();
  return block.map((row,i)=>({...row,refill:vectors[i]}));
 }).flat();
}
function generate(seed,profile,n=N){
 const tape=W.make(W.w,seed,n,profile==="burst"?"null":profile);
 return profile==="burst"?compact(tape):tape;
}
function summarize(rows){
 const map=new Map(rows.map(r=>[[r.seed,r.cost,r.signal,r.arm].join("/"),r]));
 A.equal(rows.length,seeds.length*profiles.length*costs.length*arms.length);A.equal(map.size,rows.length);
 for(const r of rows){A.equal(r.scheduled,N);ledger(r);}
 const get=(s,p,k,a)=>map.get([s,k,p,a].join("/")),e=r=>r.net/(100*N),l=r=>r.live,c="timeRamp";
 const gate=(name,p,k,a,b,m,lo)=>{
  const d=seeds.map(s=>m(get(s,p,k,a))-m(get(s,p,k,b))),mean=avg(d);
  const hw=1.998340542520741*Math.sqrt(d.reduce((s,v)=>s+(v-mean)**2,0)/63/64);
  return {name,mean,ci:[mean-hw,mean+hw],lo,pass:mean-hw>lo};
 };
 const absolute=(p,min)=>{const mean=avg(seeds.map(s=>l(get(s,p,45,c))));return {name:p+"45 absolute survival",mean,lo:min,pass:mean>=min};};
 const gates=[
  absolute("null",.5),
  gate("null45 clock age vs pooled clock energy","null",45,c,"clockPooled",e,0),
  gate("null45 clock age vs frozen clock energy","null",45,c,"clockFrozen",e,0),
  gate("burst45 clock age vs pooled clock energy","burst",45,c,"clockPooled",e,0),
  gate("burst45 clock age vs pooled clock survival NI","burst",45,c,"clockPooled",l,-.05),
  gate("switch45 clock age vs fixed .5 survival NI","switch",45,c,"residualZeroForecast",l,-.05),
  gate("switch45 clock age vs fixed .5 energy NI","switch",45,c,"residualZeroForecast",e,-.005),
 ];
 const means={};for(const p of profiles)for(const k of costs){
  means[p+"/"+k]={};
  for(const a of arms){const rr=seeds.map(s=>get(s,p,k,a));means[p+"/"+k][a]={energy:avg(rr.map(e)),survival:avg(rr.map(l)),food:avg(rr.map(r=>r.food/N)),moves:avg(rr.map(r=>r.moves/N)),refillDiscarded:avg(rr.map(r=>r.discard/N)),...(rr[0].forecast?{brier:rr.reduce((s,r)=>s+r.forecast.brier,0)/Math.max(1,rr.reduce((s,r)=>s+r.forecast.scored,0)),observations:avg(rr.map(r=>r.forecast.observations))}:{})};}
 }
 return {stage:154,trials:rows.length,scheduled:N*rows.length,steps:rows.reduce((s,r)=>s+r.steps,0),gates,passed:gates.every(g=>g.pass),means};
}
if(process.argv[2]==="test"){
 const n=257,seed=170900,x=generate(seed,"null",n),y=generate(seed,"burst",n);
 A.equal(x.length,y.length);A.ok(x.some((r,i)=>r.refill.some((v,z)=>v!==y[i].refill[z])));
 const vectors=x=>x.map(r=>JSON.stringify(r.refill)).sort();
 for(let i=0;i<n;i+=16) A.deepEqual(vectors(x.slice(i,i+16)),vectors(y.slice(i,i+16)));
 for(let i=0;i<n;i++){A.equal(x[i].draw,y[i].draw);A.deepEqual(x[i].cue,y[i].cue);}
 const predictors=["timeRamp","clockPooled","clockFrozen"].map(predictor);
 for(const p of predictors){p.tick();A.equal(p.weight(2700),1/65);A.equal(p.prob(1),1);p.chosen(1,0,1,1);p.tick();p.chosen(1,0,1,.5);p.tick();A.equal(p.weight(2700),3/67);}
 A.deepEqual(predictors.map(p=>p.prob(1)),[2/3,2/3,.5]);
 for(const p of profiles)for(const k of costs){const t=generate(seed,p,n);for(const a of arms){const r=run(seed,p,a,t,k);ledger(r);A.deepEqual(r,run(seed,p,a,t,k));if(!a.startsWith("clock"))A.deepEqual(r,old.run(seed,p,a,t,k));}}
 console.log("LIFE154 matched predictor ramps, refill-vector conservation, six pinned references and ledgers OK");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(s=>profiles.flatMap(p=>{const t=generate(s,p);return costs.flatMap(k=>arms.map(a=>run(s,p,a,t,k)));}));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summarize(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
