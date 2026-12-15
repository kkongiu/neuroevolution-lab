"use strict";
const A=require("node:assert/strict"),crypto=require("node:crypto"),fs=require("node:fs"),path=require("node:path");
const profiles={forwardReverse:[[.45,.85],[.85,.45]],reverseForward:[[.85,.45],[.45,.85]],stable:[[.45,.85],[.45,.85]],null:[[.5,.5],[.5,.5]]};
const PIVOT=128, DECAY=.98;
const arms=["adaptive","fixed","neutral","centered","discountAdaptive","discountFixed","discountNeutral","safe","oracle"];
const costs=[30,45,55,70], T=1.998341, N=256, seeds=Array.from({length:64},(_,i)=>202000+i);
const windows={early:[0,64],after:[128,192],recovered:[192,256],all:[0,256]};
const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
const sum=a=>a.reduce((x,y)=>x+y,0);
function tape(seed,tag,i){
 const b=crypto.createHash("sha256").update("life175/"+tag+"/"+seed+"/"+i).digest();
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
function decay(s,d){
 for(const b of s.banks)for(const z of b){z[0]=1+d*(z[0]-1);z[1]=2+d*(z[1]-2);}
 s.w=s.w.map(x=>Math.max(1e-100,x)**d);const total=sum(s.w);s.w=s.w.map(x=>x/total);
}
const active=arms.slice(0,-2), retention=a=>a.startsWith("discount")?DECAY:1;
function simulate(seed,regime,audit=false){
 const prior=donor(seed,regime==="null");
 const states=Object.fromEntries(active.map(a=>[a,state(prior)]));
 const stats=Object.fromEntries(Object.keys(windows).map(w=>[w,{n:0,expectedHeadroom:0,oracleOpportunities:0,net:{},brier:{},wanted:{},forced:{},observed:{}}]));
 const hash=crypto.createHash("sha256"),trace=[];
 for(let i=0;i<N;i++){
  const q=profiles[regime][+(i>=PIVOT)];
  const o=tape(seed,"target",i), win=+(o.u<q[o.cue]),force=o.probe<.20;
  const vec=Object.fromEntries(active.map(a=>[a,forecast(states[a],o.cue)]));
  const all=Object.fromEntries(active.map(a=>[a,scores(states[a],vec[a])]));
  const p={adaptive:all.adaptive.posterior,fixed:all.fixed.fixed,neutral:all.neutral.neutral,centered:all.centered.centered,discountAdaptive:all.discountAdaptive.posterior,discountFixed:all.discountFixed.fixed,discountNeutral:all.discountNeutral.neutral,oracle:q[o.cue]};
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
  for(const a of active){if(chosen[a])update(states[a],o.cue,win,vec[a]);decay(states[a],retention(a));}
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
    adaptiveVsNeutral:diff("adaptive","neutral"),adaptiveVsCentered:diff("adaptive","centered"),adaptiveVsFixed:diff("adaptive","fixed"),discountVsCumulative:diff("discountAdaptive","adaptive"),discountVsMatchedFixed:diff("discountAdaptive","discountFixed"),discountVsMatchedNeutral:diff("discountAdaptive","discountNeutral"),brierVsCumulative:diff("adaptive","discountAdaptive","brier")}];
  }));
 }
 const {forwardReverse,reverseForward,stable,null:n}=groups;
 const changes=["forwardReverse","reverseForward"];
 const pooledGain=ci(seeds.map(seed=>avg(changes.map(regime=>{
  const z=rows.find(x=>x.seed===seed&&x.regime===regime).stats.after;return (z.net.discountAdaptive-z.net.adaptive)/z.n;
 }))));
 const gates={
  headroom:[forwardReverse,reverseForward].every(x=>x.after.headroom>=5&&x.after.oracleOpportunity>=.25),
  recovery:pooledGain.lo>0,
  directionalSafety:[forwardReverse,reverseForward].every(x=>x.after.discountVsCumulative.lo> -1),
  matchedFixed:[forwardReverse,reverseForward].every(x=>x.after.discountVsMatchedFixed.lo> -1),
  matchedNeutral:[forwardReverse,reverseForward].every(x=>x.after.discountVsMatchedNeutral.lo> -2),
  stationary:stable.all.discountVsCumulative.lo> -1,
  nullBound:n.all.discountVsMatchedNeutral.lo> -1&&n.all.discountVsMatchedNeutral.hi<1,
  ledger:rows.every(r=>Object.values(r.stats).every(z=>z.wanted.oracle===z.oracleOpportunities&&z.wanted.safe===0&&active.every(a=>z.observed[a]===z.wanted[a]&&z.forced[a]===z.forced.adaptive&&z.observed[a]>=z.forced[a]&&z.observed[a]<=z.n)))
 };
 return {stage:175,worlds:rows.length,targetOffers:rows.length*N,gates,passed:Object.values(gates).every(Boolean),promotion:false,pooledGain,groups};
}
if(process.argv[2]==="test"){
 let differs=0;
 for(const regime in profiles){
  const r=simulate(202900,regime,true);A.deepEqual(r,simulate(202900,regime,true));
  for(let i=0;i<r.trace.length-1;i++){
   const e=r.trace[i], next=r.trace[i+1];
   if(e.chosen.adaptive!==e.chosen.fixed)differs++;
   for(const a of active){
    const c=e.o.cue,b=e.banks[a], after=structuredClone(b);
    if(e.chosen[a])update(after,c,e.win,forecast(b,c));decay(after,retention(a));
    A.deepEqual(after,next.banks[a]);if(e.force)A.equal(e.chosen[a],1);
   }
  }
 }
 const a=simulate(202901,"forwardReverse",true),b=simulate(202901,"stable",true);
 A.deepEqual(a.trace.slice(0,PIVOT),b.trace.slice(0,PIVOT));
 A.ok(a.trace.slice(PIVOT).some((z,i)=>z.win!==b.trace[i+PIVOT].win));
 A.ok(differs>0);
 console.log("LIFE175 fixtures: deterministic, same exploration, outcomes only after local investment, matched predictor paths");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=Object.keys(profiles).flatMap(g=>seeds.map(s=>simulate(s,g)));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"world-ledgers.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summary(rows)));
}else throw Error("test | run OUT");
