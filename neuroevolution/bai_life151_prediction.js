"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072,seeds=Array.from({length:64},(_,i)=>167000+i),patterns=["stable","switch","null"],costs=[15,45],arms=["localFixed","residualZero","residualZeroForecast","residualZeroForecastFrozen","residualZeroForecastPassive","residualZeroRate"],avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const src=fs.readFileSync(path.join(__dirname,"bai_life150_zero.js"),"utf8");A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"f357fbc67dfecf3aea67ab9a06d0a4e7062d7fc5");
const base=new Function("require","__dirname",src.slice(0,src.indexOf("\nfunction summarize(rows)"))+"\nreturn {run,engine};")(require,__dirname);
function predictor(arm){
 const age=[0,0,0],full=[true,true,true],yes=Array(6).fill(1),total=Array(6).fill(2);let pooledYes=1,pooledTotal=2,observations=0,brier=0,scored=0;
 const bucket=n=>n<=1?0:n===2?1:n<=4?2:n<=8?3:n<=16?4:5;
 const prob=i=>full[i]?1:arm==="residualZeroForecastFrozen"?.5:arm==="residualZeroRate"?pooledYes/pooledTotal:yes[bucket(age[i])]/total[bucket(age[i])];
 function learn(i,r){if(!full[i]&&arm!=="residualZeroForecastFrozen"){const b=bucket(age[i]);yes[b]+=r;total[b]++;pooledYes+=r;pooledTotal++;observations++;}}
 return {tick(){for(let i=0;i<3;i++)if(!full[i])age[i]++;},prob,local(i,r){learn(i,r);full[i]=Boolean(r);age[i]=0;},chosen(i,loc,r,p){if(i!==loc){brier+=(p-r)**2;scored++;learn(i,r);}full[i]=false;age[i]=0;},report(){return {observations,brier,scored};}};
}
function run(seed,signal,arm,tape,cost){
 if(arm==="localFixed"||arm==="residualZero")return base.run(seed,signal,arm,tape,cost);
 const P=predictor(arm),stock=[1,1,1],Q=new Map(),R=Array.from({length:3},()=>[0,0,0]),occupancy=[0,0,0];
 let energy=2700,loc=0,net=0,steps=0,food=0,moves=0,added=0,discard=0,live=1;
 const early={steps:0,moves:0,food:0,net:0};
 for(const {cue,draw,refill} of tape){
  steps++;P.tick();for(let i=0;i<3;i++){added+=refill[i];const total=stock[i]+refill[i];discard+=Math.max(0,total-1);stock[i]=Math.min(1,total);}
  const local=Number(stock[loc]>0);P.local(loc,local);
  const k=[local,Number(cue[0]===cue[1]),(cue[0]-loc+3)%3,(cue[1]-loc+3)%3].join("/");
  const bin=energy<1500?0:energy<3500?1:2;occupancy[bin]++;
  if(!Q.has(k))Q.set(k,[0,0,0]);const q=Q.get(k),v=q.map((x,i)=>x+R[bin][i]),pred=[0,1,2].map(i=>P.prob((loc+i)%3));
  const score=v.map((x,i)=>i===0||arm==="residualZeroForecastPassive"?x:x+.5*(pred[i]-.5));
  const best=Math.max(...score),ties=score.filter(x=>x===best).length,p=score.map(x=>x===best?1/ties:0);
  const rel=draw<p[0]?0:draw<p[0]+p[1]?1:2,a=(loc+rel)%3;
  const r=Number(stock[a]>0),m=Number(a!==loc),delta=110*r-40-cost*m,err=delta/100-v[rel];
  q[rel]+=.08*err;R[bin][rel]+=.02*err;P.chosen(a,loc,r,pred[rel]);
  stock[a]-=r;food+=r;moves+=m;net+=delta;energy=Math.min(5000,energy+delta);loc=a;
  if(steps<=128){early.steps++;early.moves+=m;early.food+=r;early.net+=delta;}
  if(energy<=0){live=0;break;}
 }
 return {seed,signal,arm,cap:1,cost,scheduled:tape.length,steps,food,moves,live,net,added,discard,residual:stock.reduce((a,b)=>a+b,0),energy,early,occupancy,updates:steps,visited:Q.size,forecast:P.report()};
}
function ledger(r){A.equal(r.net,110*r.food-40*r.steps-r.cost*r.moves);A.equal(3+r.added,r.discard+r.food+r.residual);A.equal(r.live,Number(r.energy>0));if(r.live)A.equal(r.steps,r.scheduled);A.equal(r.early.net,110*r.early.food-40*r.early.steps-r.cost*r.early.moves);if(r.forecast){A.equal(r.forecast.scored,r.moves);A.ok(r.forecast.brier>=0&&r.forecast.brier<=r.moves);if(r.arm==="residualZeroForecastFrozen")A.equal(r.forecast.observations,0);}}
function summarize(rows){
 A.equal(rows.length,2304);const map=new Map(rows.map(r=>[[r.seed,r.cost,r.signal,r.arm].join("/"),r]));A.equal(map.size,rows.length);for(const r of rows)ledger(r);
 const get=(s,k,p,a)=>map.get([s,k,p,a].join("/")),e=r=>r.net/100/N,l=r=>r.live,c="residualZeroForecast";
 const gate=(name,p,k,a,b,m,lo)=>{const d=seeds.map(s=>m(get(s,k,p,a))-m(get(s,k,p,b))),mean=avg(d),h=1.998340542520741*Math.sqrt(d.reduce((s,v)=>s+(v-mean)**2,0)/63/64);return {name,mean,ci:[mean-h,mean+h],lo,pass:mean-h>lo};};
 const absolute=avg(seeds.map(s=>l(get(s,45,"null",c))));
 const gates=[gate("null forecast/zero energy","null",45,c,"residualZero",e,0),gate("null forecast/frozen energy","null",45,c,"residualZeroForecastFrozen",e,0),gate("null forecast/rate energy","null",45,c,"residualZeroRate",e,0),{name:"null absolute survival",mean:absolute,lo:.5,pass:absolute>=.5},gate("switch forecast/zero survival","switch",45,c,"residualZero",l,-.05),gate("switch forecast/zero energy","switch",45,c,"residualZero",e,-.025)];
 const means={};for(const p of patterns)for(const k of costs){means[p+"/"+k]={};for(const a of arms){const rr=seeds.map(s=>get(s,k,p,a));means[p+"/"+k][a]={energy:avg(rr.map(e)),survival:avg(rr.map(l)),food:avg(rr.map(r=>r.food/N)),moves:avg(rr.map(r=>r.moves/N)),...(rr[0].forecast?{brier:rr.reduce((s,r)=>s+r.forecast.brier,0)/Math.max(1,rr.reduce((s,r)=>s+r.forecast.scored,0)),observations:avg(rr.map(r=>r.forecast.observations))}:{})};}}
 return {stage:151,trials:rows.length,scheduled:N*rows.length,steps:rows.reduce((s,r)=>s+r.steps,0),gates,passed:gates.every(g=>g.pass),means};
}
const W=base.engine.W;
if(process.argv[2]==="test"){
 const P=predictor("residualZeroForecast");A.equal(P.prob(1),1);P.tick();P.local(0,1);P.chosen(0,0,1,1);P.tick();A.equal(P.prob(0),.5);P.local(0,0);P.chosen(0,0,0,0);P.tick();A.equal(P.prob(0),1/3);
 for(const p of patterns)for(const k of costs){const t=W.make(W.w,167900,1536,p);for(const a of arms){const r=run(167900,p,a,t,k);ledger(r);A.deepEqual(r,run(167900,p,a,t,k));if(a==="residualZeroForecastPassive"){const b=base.run(167900,p,"residualZero",t,k);for(const key of ["steps","food","moves","net","energy","live","added","discard","residual","early","occupancy","visited"])A.deepEqual(r[key],b[key]);}}}
 console.log("LIFE151 predictor fixtures, passive equivalence, deterministic replay and ledgers OK");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(s=>patterns.flatMap(p=>{const t=W.make(W.w,s,N,p);return costs.flatMap(k=>arms.map(a=>run(s,p,a,t,k)));}));fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summarize(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
