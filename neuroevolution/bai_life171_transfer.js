"use strict";
const A=require("node:assert/strict"),crypto=require("node:crypto"),fs=require("node:fs"),path=require("node:path");
const src=fs.readFileSync(path.join(__dirname,"bai_life167_maturation_shift.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"b4f1d0792f4776b157f02282408d710f3645b9f7");
const {tape,execute,known,learner,list,avg,ci}=new Function("require","__dirname",src.slice(0,src.indexOf("\nif(process.argv[2]"))+"\nreturn {tape,execute,known,learner,list,avg,ci};")(require,__dirname);
const N=256,domains={high:.65,low:.35},arms=["coldModel","coldDirect","fastModel","slowModel","fastDirect","slowDirect","fastFrozen","safe","regimeOracle","hindsight"],windows={early:[0,64],middle:[64,128],late:[128,256],all:[0,256]};
const learned=arms.slice(0,7),hash=()=>crypto.createHash("sha256"),addHash=(h,v)=>h.update(JSON.stringify(v)+"\n");
function target(seed,t){
 const o=tape(seed,t),b=hash().update("life171-target/"+seed+"/"+t).digest();
 return {...o,delay:3+b[0]%3,cost:[30,60][b[1]&1],price:[20,100,180,260,340][b[2]%5]};
}
function create(){
 const models=Object.fromEntries(learned.map(a=>[a,learner(a.endsWith("Direct"))]));
 const sourceCount=Object.fromEntries(learned.map(a=>[a,0])),targetCount={...sourceCount};
 return {models,sourceCount,targetCount};
}
function pretrain(seed,M){
 const streams={fast:hash(),slow:hash()},probes=hash();
 for(let t=0;t<N;t++){
  const o=tape(seed+100000,t);addHash(probes,[o,t]);
  for(const [donor,p] of [["fast",.75],["slow",.25]]){
   const profile=o.p<p?"short":"long",e=execute(o,profile,o.probe);
   addHash(streams[donor],[t,o,profile,e]);
   for(const a of learned.filter(a=>a.startsWith(donor))){M.models[a].learn(o,t,o.probe,e);M.sourceCount[a]++;}
  }
 }
 return {fast:streams.fast.digest("hex"),slow:streams.slow.digest("hex"),probes:probes.digest("hex")};
}
const zeros=()=>Object.fromEntries(arms.map(a=>[a,0]));
function simulate(seed,k,trace=false){
 const M=create(),sourceHashes=pretrain(seed,M),h=hash(),events=[],p=domains[k];
 const win=Object.fromEntries(Object.keys(windows).map(w=>[w,{n:0,net:zeros(),regret:zeros(),invested:zeros(),losses:zeros(),missed:zeros()}]));
 let accounting=0;
 for(let t=0;t<N;t++){
  const o=target(seed,t),clock=N+t,profile=o.p<p?"short":"long",scores=Object.fromEntries(learned.map(a=>[a,M.models[a].score(o,a==="fastFrozen"?N:clock)]));
  const c=Object.fromEntries(learned.map(a=>[a,+(scores[a][1]>scores[a][0])]));
  c.safe=0;c.regimeOracle=+(known(o,1)-known(o,0)-o.price+260*p>0);
  const pair=[0,1].map(a=>execute(o,profile,a)),rr=pair.map((e,a)=>e.net-a*o.price),edge=rr[1]-rr[0];
  A.equal(pair[1].crop,profile==="short"?260:0);
  A.ok(pair.every((e,a)=>e.net-e.crop===known(o,a)&&2700+e.min-a*o.price>0));accounting+=2;
  c.hindsight=+(edge>0);
  const e=pair[o.probe];
  addHash(h,[t,o,profile,pair]);
  for(const [w,[l,r]] of Object.entries(windows))if(t>=l&&t<r){
   const z=win[w];z.n++;
   for(const a of arms){z.net[a]+=rr[c[a]];z.invested[a]+=c[a];z.regret[a]+=Math.max(...rr)-rr[c[a]];z.losses[a]+=c[a]*Math.max(0,-edge);z.missed[a]+=(1-c[a])*Math.max(0,edge);}
  }
  if(trace)events.push({t,o,profile,scores,c,rr});
  for(const a of learned)if(a!=="fastFrozen"){M.models[a].learn(o,clock,o.probe,e);M.targetCount[a]++;}
 }
 for(const z of Object.values(win))for(const a of arms)A.equal(z.regret[a],z.losses[a]+z.missed[a]);
 return {seed,domain:k,sourceHashes,targetHash:h.digest("hex"),sourceCount:M.sourceCount,targetCount:M.targetCount,accounting,windows:win,...(trace?{events}:{})};
}
function summary(rows){
 A.equal(rows.length,128);A.equal(new Set(rows.map(r=>r.seed+"/"+r.domain)).size,128);
 const groups={};
 for(const k of Object.keys(domains)){
  const rr=rows.filter(r=>r.domain===k);A.equal(rr.length,64);groups[k]={};
  for(const w of Object.keys(windows)){
   const z=rr.map(r=>r.windows[w]),mean=Object.fromEntries(arms.map(a=>[a,avg(z.map(x=>x.net[a]/x.n))]));
   const diff=(a,b)=>ci(z.map(x=>(x.net[a]-x.net[b])/x.n));
   groups[k][w]={offers:z.reduce((s,x)=>s+x.n,0),mean,regret:Object.fromEntries(arms.map(a=>[a,avg(z.map(x=>x.regret[a]/x.n))])),
    fastVsCold:diff("fastModel","coldModel"),slowVsCold:diff("slowModel","coldModel"),fastVsDirect:diff("fastModel","fastDirect"),slowVsDirect:diff("slowModel","slowDirect"),fastDirectVsCold:diff("fastDirect","coldDirect"),slowDirectVsCold:diff("slowDirect","coldDirect"),fastVsFrozen:diff("fastModel","fastFrozen"),oracleVsSafe:diff("regimeOracle","safe")};
  }
 }
 const h=groups.high,l=groups.low;
 const gates={earlyTransfer:h.early.fastVsCold.lo>0,directNI:h.early.fastVsDirect.lo>-1,allNI:h.all.fastVsCold.lo>-1,recoveryNI:l.late.fastVsCold.lo>-1,headroom:h.early.oracleVsSafe.lo>0,
 accounting:rows.every(r=>r.accounting===2*N&&learned.every(a=>r.sourceCount[a]===(a.startsWith("cold")?0:N)&&r.targetCount[a]===(a==="fastFrozen"?0:N))&&Object.values(r.windows).every(z=>arms.every(a=>z.regret[a]===z.losses[a]+z.missed[a])))};
 return {stage:171,worlds:rows.length,targetOffers:rows.length*N,sourceOffers:64*2*N,gates,passed:Object.values(gates).every(Boolean),promotion:false,groups};
}
if(process.argv[2]==="test"){
 for(const seed of [194900,194901]){
  const h=simulate(seed,"high",true),l=simulate(seed,"low",true);A.deepEqual(h,simulate(seed,"high",true));A.deepEqual(h.sourceHashes,l.sourceHashes);
  A.deepEqual(h.events.map(e=>e.o),l.events.map(e=>e.o));A.deepEqual(h.events[0].scores,l.events[0].scores);
  A.equal(h.sourceCount.coldModel,0);A.equal(h.targetCount.fastFrozen,0);A.equal(h.sourceCount.fastModel,h.sourceCount.slowModel);
  A.deepEqual(h.events[0].scores.fastModel,h.events[0].scores.fastFrozen);
  for(const e of h.events)for(const a of learned)A.equal(e.c[a],+(e.scores[a][1]>e.scores[a][0]));
 }
 const fixture=list(194000,64).flatMap(seed=>Object.keys(domains).map(k=>({...simulate(194900,k),seed})));A.ok(summary(fixture).gates.accounting);
 console.log("LIFE171 pass: matched probes, independent donor/target tapes, pre-feedback scoring, freeze and regret ledger");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=list(194000,64).flatMap(seed=>Object.keys(domains).map(k=>simulate(seed,k)));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"world-ledgers.json"),JSON.stringify(rows));const report=JSON.stringify(summary(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
