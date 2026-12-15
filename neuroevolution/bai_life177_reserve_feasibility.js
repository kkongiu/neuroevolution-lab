"use strict";
const A=require("node:assert/strict"),crypto=require("node:crypto"),fs=require("node:fs"),path=require("node:path");
const N=256,PIVOT=128,T=1.998341,COST=[30,45,55,70],FLOOR=24;
const profiles={forwardReverse:[[.45,.85],[.85,.45]],reverseForward:[[.85,.45],[.45,.85]],stable:[[.45,.85],[.45,.85]],null:[[.5,.5],[.5,.5]]};
const envs={regular:{initial:180,cap:320,upkeep:6},tight:{initial:130,cap:230,upkeep:10}};
const seeds=Array.from({length:64},(_,i)=>206000+i),avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
const prob=p=>Math.ceil(p*2**32)/2**32, FORCE=prob(.20), CUE=prob(.65);
const mass=Array(7).fill(0);
for(let u=0;u<256;u++)mass[(u%40)%7]+=1/256;
function clip(x,cap){return Math.max(0,Math.min(cap,x));}
function available(r,inc,price,e){return r>0&&r+inc-e.upkeep-price>=FLOOR;}
function next(r,inc,price,win,e){return r===0?0:clip(r+inc-e.upkeep-price+win*100,e.cap);}
function tape(seed,t){
 const b=crypto.createHash("sha256").update("life177/target/"+seed+"/"+t).digest();
 return {cue:+(b.readUInt32LE(0)/2**32<.65),u:b.readUInt32LE(4)/2**32,force:b.readUInt32LE(8)/2**32<.20,inc:2+((b[13]%40)%7),price:COST[b[12]&3]};
}
// The upper bounds are on survival probability, not average reward.
// At each observed offer both policies see cue, price, replenishment and reserve before choosing.
function value(e,profiles,forced,h=N,pivot=PIVOT){
 const v=Array.from({length:h+1},()=>new Float64Array(e.cap+1));
 v[h].fill(1,1);
 for(let t=h-1;t>=0;t--){
  const q=profiles[+(t>=pivot)].map(prob),dest=v[t],future=v[t+1];
  for(let r=1;r<=e.cap;r++){
   let total=0;
   for(let c=0;c<2;c++)for(let j=0;j<7;j++)for(const p of COST){
    const inc=j+2, a=future[next(r,inc,0,0,e)];
    let x=a;
    if(available(r,inc,p,e)){
     const b=(1-q[c])*future[next(r,inc,p,0,e)]+q[c]*future[next(r,inc,p,1,e)];
     x=forced?FORCE*b+(1-FORCE)*Math.max(a,b):Math.max(a,b);
    }
    total+=x*mass[j]*(c===1?CUE:1-CUE)/4;
   }
   dest[r]=total;
  }
 }
 return v;
}
function simulate(seed,e,profile,values,forcedValues){
 const modes=["wait","greedy","greedyForced","dp","dpForced","clairvoyant"];
 const r=Object.fromEntries(modes.map(m=>[m,e.initial])),invest=Object.fromEntries(modes.map(m=>[m,0]));
 const death={},hash=crypto.createHash("sha256");
 for(let t=0;t<N;t++){
  const o=tape(seed,t),q=prob(profile[+(t>=PIVOT)][o.cue]),win=+(o.u<q);
  hash.update(JSON.stringify([o,win])+"\n");
  for(const m of modes){
   if(!r[m])continue;
   const before=r[m],afford=available(before,o.inc,o.price,e),wait=next(before,o.inc,0,0,e);
   const p=m==="dpForced"?forcedValues:values;
   let want=false;
   if(m==="clairvoyant")want=next(before,o.inc,o.price,win,e)>wait;
   else if(m==="dp"||m==="dpForced"){
    const f=p[t+1],take=(1-q)*f[next(before,o.inc,o.price,0,e)]+q*f[next(before,o.inc,o.price,1,e)];
    // If both actions give the same survival, break ties by immediate expected return.
    want=take>f[wait]+1e-14||(Math.abs(take-f[wait])<=1e-14&&q*100>o.price);
   }else if(m!=="wait")want=q*100>o.price;
   if((m==="dpForced"||m==="greedyForced")&&o.force)want=true;
   const spend=+(afford&&want);
   r[m]=spend?next(before,o.inc,o.price,win,e):wait;
   invest[m]+=spend;if(r[m]===0)death[m]=t;
  }
  for(const m of modes)A.ok(r.clairvoyant>=r[m],"pathwise reserve upper bound");
 }
 return {seed,hash:hash.digest("hex"),reserve:r,invest,death};
}
function ci(a){
 const m=avg(a),sd=Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/(a.length-1)),h=T*sd/Math.sqrt(a.length);
 return {mean:m,lo:m-h,hi:m+h};
}
function run(){
 const groups={}, rows=[];
 for(const [stress,e] of Object.entries(envs)){
  groups[stress]={};
  for(const [regime,profile] of Object.entries(profiles)){
   const v=value(e,profile,false),f=value(e,profile,true);
   const rs=seeds.map(seed=>simulate(seed,e,profile,v,f));
   rows.push(...rs.map(r=>({...r,stress,regime})));
   const modes=Object.keys(rs[0].reserve),survival=Object.fromEntries(modes.map(m=>[m,avg(rs.map(r=>+(r.reserve[m]>0)))]));
   const contrast=(a,b)=>ci(rs.map(r=>+(r.reserve[a]>0)-+(r.reserve[b]>0)));
   groups[stress][regime]={exactUnforced:v[0][e.initial],exactForced:f[0][e.initial],survival,planVsGreedy:contrast("dp","greedy"),forcedVsUnforced:contrast("dpForced","dp"),upperGap:contrast("clairvoyant","dp")};
  }
 }
 const tight=Object.entries(groups.tight).filter(([r])=>r!=="null").map(([,g])=>g);
 const tests={
  regularPositive:Object.entries(groups.regular).filter(([r])=>r!=="null").every(([,g])=>g.exactUnforced>=.75),
  tightFeasible:tight.every(g=>g.exactUnforced>=.75),
  forcedFeasible:tight.every(g=>g.exactForced>=.75),
  planningGain:tight.some(g=>g.planVsGreedy.lo>0),
  explorationPenalty:tight.some(g=>g.exactUnforced-g.exactForced>=.10),
  audited:rows.length===512&&Object.values(groups).every(g=>Object.values(g).every(x=>x.exactUnforced+1e-12>=x.exactForced))
 };
 return {rows,summary:{stage:177,worlds:rows.length,scheduledOpportunities:rows.length*N,tests,promotion:false,groups}};
}
if(process.argv[2]==="test"){
 A.ok(Math.abs(mass.reduce((a,b)=>a+b,0)-1)<1e-12);
 const e={initial:50,cap:80,upkeep:7}, p=[[.3,.7],[.7,.3]];
 for(let h of [1,2,4]){
  const a=value(e,p,false,h,2),b=value(e,p,true,h,2);
  function brute(t,r,forced){
   if(r===0)return 0;if(t===h)return 1;
   let total=0;
   for(let c=0;c<2;c++)for(let j=0;j<7;j++)for(let price of COST){
    let sa=brute(t+1,next(r,j+2,0,0,e),forced),va=sa;
    if(available(r,j+2,price,e)){
     const q=prob(p[+(t>=2)][c]),sb=(1-q)*brute(t+1,next(r,j+2,price,0,e),forced)+q*brute(t+1,next(r,j+2,price,1,e),forced);
     va=forced?FORCE*sb+(1-FORCE)*Math.max(sa,sb):Math.max(sa,sb);
    }
    total+=va*mass[j]*(c?CUE:1-CUE)/4;
   }
   return total;
  }
  for(let r of [0,5,20,50]){A.ok(Math.abs(a[0][r]-brute(0,r,false))<1e-12);A.ok(Math.abs(b[0][r]-brute(0,r,true))<1e-12);A.ok(a[0][r]+1e-12>=b[0][r]);}
 }
 const e2=envs.tight,p2=profiles.reverseForward,v=value(e2,p2,false),f=value(e2,p2,true);
 A.deepEqual(simulate(206900,e2,p2,v,f),simulate(206900,e2,p2,v,f));
 console.log("LIFE177: Bellman recursion checked against brute force, probability mass and deterministic pathwise dominance verified");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],{rows,summary}=run();fs.mkdirSync(out,{recursive:true});
 fs.writeFileSync(path.join(out,"world-ledgers.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summary));
}else throw Error("test | run OUT");
