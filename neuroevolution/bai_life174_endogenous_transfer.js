"use strict";
const A=require("node:assert/strict"),crypto=require("node:crypto"),fs=require("node:fs"),path=require("node:path");
const profiles={higher:[.45,.85],lower:[.15,.55],reversed:[.85,.45],null:[.5,.5]};
const arms=["adaptive","fixed","neutral","centered","safe","oracle"];
const costs=[30,45,55,70], T=1.998341, N=256, seeds=Array.from({length:64},(_,i)=>200000+i);
const windows={early:[0,64],late:[128,256],all:[0,256]};
const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
const sum=a=>a.reduce((x,y)=>x+y,0);
function tape(seed,tag,i){
 const b=crypto.createHash("sha256").update("life174/"+tag+"/"+seed+"/"+i).digest();
 return {cue:+(b.readUInt32LE(0)/2**32<(tag==="donor"?.5:.65)),
  u:b.readUInt32LE(4)/2**32,probe:b.readUInt32LE(8)/2**32,price:costs[b[12]&3],safe:20+b[13]%40};
}
function donor(seed,isNull){
 const trials=[0,0], wins=[0,0], p=isNull?[.5,.5]:[.25,.75];
 for(let i=0;i<N;i++){const o=tape(seed+100000,"donor",i);if(o.probe<.5){trials[o.cue]++;wins[o.cue]+=+(o.u<p[o.cue]);}}
 const raw=wins.map((w,c)=>(w+1)/(trials[c]+2)),mid=avg(raw);
 return raw.map(v=>.5+v-mid);
}
const W=[.65,.20,.15];
function state(prior){
 return {banks:[prior,[.5,.5],prior.map(p=>1-p)].map(b=>b.map(p=>[16*p,16])), w:[...W]};
}
function forecast(s,c){return s.banks.map(b=>b[c][0]/b[c][1]);}
function scores(s,p){return {posterior:sum(p.map((v,j)=>v*s.w[j])),fixed:sum(p.map((v,j)=>v*W[j])),centered:p[0],neutral:p[1]};}
function update(s,c,win,p){
 for(let j=0;j<p.length;j++){s.w[j]*=win?p[j]:1-p[j];s.banks[j][c][0]+=win;s.banks[j][c][1]++;}
 const denom=sum(s.w);s.w=s.w.map(w=>w/denom);
}
function simulate(seed,regime,audit=false){
 const q=profiles[regime],prior=donor(seed,regime==="null"), active=arms.slice(0,4);
 const states=Object.fromEntries(active.map(a=>[a,state(prior)]));
 const stats=Object.fromEntries(Object.keys(windows).map(w=>[w,{n:0,expectedHeadroom:0,oracleOpportunities:0,net:{},brier:{},wanted:{},forced:{},observed:{}}]));
 const hash=crypto.createHash("sha256"),trace=[];
 for(let i=0;i<N;i++){
  const o=tape(seed,"target",i), win=+(o.u<q[o.cue]),force=o.probe<.20;
  const vec=Object.fromEntries(active.map(a=>[a,forecast(states[a],o.cue)]));
  const all=Object.fromEntries(active.map(a=>[a,scores(states[a],vec[a])]));
  const p={adaptive:all.adaptive.posterior,fixed:all.fixed.fixed,neutral:all.neutral.neutral,centered:all.centered.centered,oracle:q[o.cue]};
  const chosen=Object.fromEntries(arms.map(a=>[a,+(a!=="safe"&&(100*p[a]>o.price||(active.includes(a)&&force)))]));
  for(const [w,[l,r]] of Object.entries(windows))if(i>=l&&i<r){
   const z=stats[w];z.n++;z.expectedHeadroom+=Math.max(0,100*q[o.cue]-o.price);z.oracleOpportunities+=chosen.oracle;
   for(const a of arms){
    z.net[a]=(z.net[a]||0)+o.safe+chosen[a]*(100*win-o.price);
    z.wanted[a]=(z.wanted[a]||0)+chosen[a];
    if(a!=="safe")z.brier[a]=(z.brier[a]||0)+(p[a]-win)**2;
    if(active.includes(a)){z.forced[a]=(z.forced[a]||0)+(+force);z.observed[a]=(z.observed[a]||0)+chosen[a];}
   }
  }
  hash.update(JSON.stringify([o,win])+"\n");
  if(audit)trace.push({o,win,force,chosen,p,banks:Object.fromEntries(active.map(a=>[a,structuredClone(states[a])]))});
  for(const a of active)if(chosen[a])update(states[a],o.cue,win,vec[a]);
 }
 return {seed,regime,hash:hash.digest("hex"),stats,...(audit?{trace}:{})};
}
function ci(a){
 const m=avg(a),sd=Math.sqrt(sum(a.map(x=>(x-m)**2))/(a.length-1)),h=T*sd/Math.sqrt(a.length);
 return {mean:m,lo:m-h,hi:m+h};
}
function summary(rows){
 A.equal(rows.length,256);
 const groups={};
 for(const regime in profiles){
  const rs=rows.filter(x=>x.regime===regime);A.deepEqual(rs.map(x=>x.seed),seeds);
  groups[regime]=Object.fromEntries(Object.keys(windows).map(w=>{
   const zs=rs.map(r=>r.stats[w]);const diff=(a,b,key="net")=>ci(zs.map(z=>(z[key][a]-z[key][b])/z.n));
   return [w,{net:Object.fromEntries(arms.map(a=>[a,avg(zs.map(z=>z.net[a]/z.n))])),headroom:avg(zs.map(z=>z.expectedHeadroom/z.n)),oracleOpportunity:avg(zs.map(z=>z.oracleOpportunities/z.n)),
    adaptiveVsNeutral:diff("adaptive","neutral"),adaptiveVsCentered:diff("adaptive","centered"),adaptiveVsFixed:diff("adaptive","fixed"),adaptiveVsFixedBrier:diff("fixed","adaptive","brier")}];
  }));
 }
 const {higher,lower,reversed,null:n}=groups;
 const pooledGain=ci(seeds.map(s=>avg(["higher","lower"].map(g=>{const z=rows.find(x=>x.seed===s&&x.regime===g).stats.early;return(z.net.adaptive-z.net.neutral)/z.n;}))));
 const gates={
  headroom:[higher,lower,reversed].every(x=>x.early.headroom>=5&&x.early.oracleOpportunity>=.25),
  compatibleGain:pooledGain.lo>0,
  compatibleRetention:[higher,lower].every(x=>x.early.adaptiveVsCentered.lo> -1),
  reversedMitigation:reversed.early.adaptiveVsCentered.lo>2,
  reversedSafety:reversed.early.adaptiveVsNeutral.lo> -2,
  matchedControl:reversed.early.adaptiveVsFixed.lo>0,
  nullBound:n.early.adaptiveVsNeutral.lo> -1&&n.early.adaptiveVsNeutral.hi<1,
  ledger:rows.every(r=>Object.values(r.stats).every(z=>z.wanted.oracle===z.oracleOpportunities&&z.wanted.safe===0&&arms.slice(0,4).every(a=>z.observed[a]===z.wanted[a]&&z.forced[a]===z.forced.adaptive&&z.observed[a]>=z.forced[a]&&z.observed[a]<=z.n)))
 };
 return {stage:174,worlds:rows.length,targetOffers:rows.length*N,gates,passed:Object.values(gates).every(Boolean),promotion:false,pooledGain,groups};
}
if(process.argv[2]==="test"){
 let differs=0;
 for(const regime in profiles){
  const r=simulate(200900,regime,true);A.deepEqual(r,simulate(200900,regime,true));
  for(let i=0;i<r.trace.length-1;i++){
   const e=r.trace[i], next=r.trace[i+1];
   if(e.chosen.adaptive!==e.chosen.fixed)differs++;
   for(const a of arms.slice(0,4)){
    const c=e.o.cue,b=e.banks[a], after=structuredClone(b);
    if(e.chosen[a])update(after,c,e.win,forecast(b,c));
    A.deepEqual(after,next.banks[a]);if(e.force)A.equal(e.chosen[a],1);
   }
  }
 }
 A.ok(differs>0);
 console.log("LIFE174 fixtures: deterministic, same exploration, outcomes only after local investment, matched predictor paths");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=Object.keys(profiles).flatMap(g=>seeds.map(s=>simulate(s,g)));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"world-ledgers.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summary(rows)));
}else throw Error("test | run OUT");
