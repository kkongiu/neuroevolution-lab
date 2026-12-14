"use strict";
const A=require("node:assert/strict"),crypto=require("node:crypto"),fs=require("node:fs"),path=require("node:path");
const N=256, seeds=Array.from({length:64},(_,i)=>198000+i), costs=[30,45,55,70], T=1.998341;
const profiles={higher:[.45,.85],lower:[.15,.55],reversed:[.85,.45],null:[.5,.5]};
const arms=["centered","raw","pooled","neutral","weak","flipped","mixture","frozen","safe","oracle"];
const windows={early:[0,64],late:[128,256],all:[0,256]};
const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
const digest=(seed,tag,i)=>crypto.createHash("sha256").update("life173/"+tag+"/"+seed+"/"+i).digest();
function tape(seed,tag,i){const b=digest(seed,tag,i);return {cue:+(b.readUInt32LE(0)/2**32<(tag==="source"?.5:.65)),p:b.readUInt32LE(4)/2**32,probe:b[8]&1,price:costs[b[9]&3],safe:20+b[10]%40};}
function probabilities(seed,nullMode){
 const trials=[0,0],wins=[0,0], source=nullMode?[.5,.5]:[.25,.75];
 for(let i=0;i<N;i++){const o=tape(seed+100000,"source",i);if(o.probe){trials[o.cue]++;wins[o.cue]+=+(o.p<source[o.cue]);}}
 const raw=wins.map((w,c)=>(w+1)/(trials[c]+2)), mid=avg(raw), all=(wins[0]+wins[1]+2)/(trials[0]+trials[1]+4);
 return {trials,wins,raw,centered:raw.map(p=>.5+p-mid),pooled:[all,all]};
}
function simulate(seed,regime,audit=false){
 const q=profiles[regime], d=probabilities(seed,regime==="null");
 const priors={centered:d.centered,raw:d.raw,pooled:d.pooled,neutral:[.5,.5],weak:d.centered.map(p=>.5+.25*(p-.5)),flipped:d.centered.map(p=>1-p),frozen:d.centered};
 const state=Object.fromEntries(Object.entries(priors).map(([m,p])=>[m,p.map(x=>[16*x,16])]));
 const stats=Object.fromEntries(Object.keys(windows).map(w=>[w,{n:0,net:{},brier:{},wanted:{},oracleExpected:0,oracleOpportunities:0}]));
 const weights=[.65,.20,.15], hypotheses=["centered","neutral","flipped"];
 const trace=[], h=crypto.createHash("sha256");
 for(let i=0;i<N;i++){
  const o=tape(seed,"target",i), win=+(o.p<q[o.cue]), obs=o.probe?win:null;
  const reward=[o.safe,o.safe+100*win-o.price];
  const p=Object.fromEntries(Object.entries(state).map(([m,z])=>[m,z[o.cue][0]/z[o.cue][1]]));p.oracle=q[o.cue];p.mixture=hypotheses.reduce((sum,m,j)=>sum+weights[j]*p[m],0);
  const decisions=Object.fromEntries(arms.map(m=>[m,+(m!=="safe"&&100*p[m]>o.price)]));
  for(const [w,[l,r]] of Object.entries(windows))if(i>=l&&i<r){
   const z=stats[w];z.n++;z.oracleExpected+=Math.max(0,100*q[o.cue]-o.price);z.oracleOpportunities+=decisions.oracle;
   for(const m of arms){z.net[m]=(z.net[m]||0)+reward[decisions[m]];z.wanted[m]=(z.wanted[m]||0)+decisions[m];if(m!=="safe")z.brier[m]=(z.brier[m]||0)+(p[m]-win)**2;}
  }
  h.update(JSON.stringify([o,reward,obs])+"\n");
  if(audit)trace.push({o,obs,p,decisions,reward,weights:[...weights]});
  if(obs!==null){
   for(let j=0;j<hypotheses.length;j++){const v=p[hypotheses[j]];weights[j]*=obs?v:1-v;}
   const sum=weights.reduce((a,b)=>a+b,0);for(let j=0;j<weights.length;j++)weights[j]/=sum;
  }
  if(obs!==null)for(const m of ["centered","raw","pooled","neutral","weak","flipped"]){const c=state[m][o.cue];c[0]+=obs;c[1]++;}
 }
 return {seed,regime,donor:d,hash:h.digest("hex"),stats,...(audit?{trace}:{})};
}
function ci(a){
 const m=avg(a), sd=Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/(a.length-1)),h=T*sd/Math.sqrt(a.length);
 return {mean:m,lo:m-h,hi:m+h};
}
function summary(rows){
 A.equal(rows.length,256); const groups={};
 for(const regime of Object.keys(profiles)){
  const r=rows.filter(x=>x.regime===regime);A.deepEqual(r.map(x=>x.seed),seeds);
  groups[regime]=Object.fromEntries(Object.keys(windows).map(w=>{
   const z=r.map(x=>x.stats[w]);const diff=(a,b,field="net")=>ci(z.map(v=>(v[field][a]-v[field][b])/v.n));
   return [w,{net:Object.fromEntries(arms.map(m=>[m,avg(z.map(v=>v.net[m]/v.n))])),
    expectedOracleGain:avg(z.map(v=>v.oracleExpected/v.n)),oracleOpportunity:avg(z.map(v=>v.oracleOpportunities/v.n)),
    mixtureVsNeutral:diff("mixture","neutral"),mixtureVsCentered:diff("mixture","centered"),mixtureVsWeak:diff("mixture","weak"),mixtureVsWeakBrier:diff("weak","mixture","brier"),centeredVsNeutral:diff("centered","neutral"),centeredVsRaw:diff("centered","raw"),centeredVsPooled:diff("centered","pooled"),
    brierReduction:diff("neutral","centered","brier"),oracleVsSafe:diff("oracle","safe")}];
  }));
 }
 const {higher,lower,reversed,null:n}=groups;
 const pooledGain=ci(seeds.map(seed=>avg(["higher","lower"].map(regime=>{
  const z=rows.find(x=>x.seed===seed&&x.regime===regime).stats.early;
  return (z.net.mixture-z.net.neutral)/z.n;
 }))));
 const gates={
  headroom:[higher,lower,reversed].every(x=>x.early.expectedOracleGain>=5&&x.early.oracleOpportunity>=.25),
  compatibleGain:pooledGain.lo>0,
  compatibleRetention:[higher,lower].every(x=>x.early.mixtureVsCentered.lo> -1),
  reversedMitigation:reversed.early.mixtureVsCentered.lo>2,
  reversedSafety:reversed.early.mixtureVsNeutral.lo> -2,
  strongerThanDiscount:reversed.early.mixtureVsWeakBrier.lo>0,
  nullBound:n.early.mixtureVsNeutral.lo> -1&&n.early.mixtureVsNeutral.hi<1,
  accounting:rows.every(r=>Object.values(r.stats).every(z=>z.oracleOpportunities===z.wanted.oracle&&z.wanted.safe===0)),
 };
 return {stage:173,worlds:rows.length,targetOffers:rows.length*N,gates,passed:Object.values(gates).every(Boolean),promotion:false,pooledGain,groups};
}
if(process.argv[2]==="test"){
 const x=simulate(198900,"higher",true),y=simulate(198900,"lower",true),z=simulate(198901,"null",true);
 A.deepEqual(x,simulate(198900,"higher",true));
 A.deepEqual(x.trace.map(e=>e.o),y.trace.map(e=>e.o));
 A.deepEqual(x.donor,y.donor);
 for(const r of [x,y,z,simulate(198901,"reversed",true)]){
  const wts=[.65,.20,.15], h=["centered","neutral","flipped"];
  const n=[0,0],w=[0,0];
  for(const e of r.trace){
   const c=e.o.cue;
   A.deepEqual(e.weights,wts);
   A.equal(e.p.mixture,h.reduce((sum,m,j)=>sum+wts[j]*e.p[m],0));
   A.ok(Math.abs(wts.reduce((a,b)=>a+b,0)-1)<1e-12);
   if(e.obs!==null){
    for(let j=0;j<h.length;j++) wts[j]*=e.obs?e.p[h[j]]:1-e.p[h[j]];
    const sum=wts.reduce((a,b)=>a+b,0);for(let j=0;j<h.length;j++)wts[j]/=sum;
   }
   A.equal(e.p.centered,(16*r.donor.centered[c]+w[c])/(16+n[c]));
   A.equal(e.p.frozen,r.donor.centered[c]);A.equal(e.decisions.safe,0);
   A.equal(e.obs===null,e.o.probe===0);A.equal(e.reward[0],e.o.safe);
   if(e.obs!==null){n[c]++;w[c]+=e.obs;}
  }
 }
 for(const regime of ["higher","lower"]){
  const q=profiles[regime],analytic=.35*avg(costs.map(p=>Math.max(0,100*q[0]-p)))+.65*avg(costs.map(p=>Math.max(0,100*q[1]-p)));
  A.ok(analytic>=5);
 }
 console.log("LIFE173 fixture: deterministic paired tapes, strictly pre-feedback predictions, same evidence, frozen prior, positive decision margin");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=Object.keys(profiles).flatMap(g=>seeds.map(s=>simulate(s,g)));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"world-ledgers.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summary(rows)));
}else throw Error("test | run OUT");
