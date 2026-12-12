"use strict";
// LIFE76 chosen-feedback bridge. See docs/BAI_LIFE76_PROTOCOL.md.
const ARMS=["global_static","global_fast","global_dual","cache_LRU_raw","cache_utility_raw","cache_evidence_LRU","cache_evidence_utility","triple_selective"];
const CAP=8;
function rng(seed){let x=seed>>>0;return ()=>{x=(x+0x6D2B79F5)>>>0;let z=x;z=Math.imul(z^(z>>>15),z|1);z^=z+Math.imul(z^(z>>>7),z|61);return ((z^(z>>>14))>>>0)/4294967296;};}
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
const range=n=>Array.from({length:n},(_,i)=>i);
const avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
const prob=(u,a)=>u?(a===0?.25:.75):(a===0?.75:.25);
const ll=(p,y)=>Math.log(y?p:1-p);
function robustEnv(seed,profile){
 const r=rng(seed*7919+191), bg=[{n:0,s:0},{n:0,s:0}];
 for(const a of shuffle(Array.from({length:512},(_,i)=>i%2),r)){bg[a].n++;bg[a].s+=Number(r()<prob(false,a));}
 const global=bg.map(b=>(b.s+1)/(b.n+2)),ids=range(32),useful=new Set(shuffle(ids,r).slice(0,8)),hot=shuffle(ids,r).slice(0,8),stream=[];
 const lengths=profile==="rapid"?[8,24]:profile==="long"?[48,96]:[16,48];
 let order=[],t=0,block=0;
 while(t<5760){
   if(t===2880){const old=shuffle([...useful],r).slice(0,4),fresh=shuffle(ids.filter(i=>!useful.has(i)),r).slice(0,4);for(const i of old)useful.delete(i);for(const i of fresh)useful.add(i);}
   if(!order.length)order=shuffle(ids,r);
   const id=profile==="long"||profile==="drift"?(r()<.6?hot[Math.floor(r()*8)]:ids[Math.floor(r()*32)]):order.shift();
   const n=Math.min((t<2880?2880:5760)-t,lengths[0]+Math.floor(r()*(lengths[1]-lengths[0]+1))),u=useful.has(id);
   const probs=profile==="drift"&&t>=2880?(u?[.70,.30]:[.30,.70]):profile==="weak"&&u?[.42,.58]:u?[.25,.75]:[.75,.25];
   for(let j=0;j<n;j++){const a=Math.floor(r()*2);stream.push({id,a,y:Number(r()<probs[a]),u,kind:"online",block,j,post:t>=2880,probs});}
   t+=n;block++;
 }
 return {global,stream,test:[],tie:shuffle(ids,r),finalUseful:[...useful]};
}

const PROFILES=["rapid","long","weak","drift"];
const sigmoid=x=>1/(1+Math.exp(-x));
const softmax=r=>{const m=Math.max(...r);const a=r.map(x=>Math.exp(3*(x-m))),z=a.reduce((s,x)=>s+x,0);return a.map(x=>x/z);};
const beta=(n,s)=>(s+1)/(n+2);
function tape(seed,E){const r=rng(seed*9817+31);return E.stream.map(o=>({id:o.id,u:o.u,post:o.post,j:o.j,probs:o.probs,y:o.probs.map(p=>Number(r()<p)),explore:r(),pick:r(),tie:r()}));}
function run(seed,profile,arm,E,T){
 const cacheArm=arm.startsWith("cache_")||arm==="triple_selective",evidence=arm.includes("evidence")||arm==="triple_selective",utility=arm.includes("utility")||arm==="triple_selective",dual=arm==="global_dual",triple=arm==="triple_selective";
 const G=E.global.slice(),gn=[32,32],gs=G.map(p=>p*32),sn=gn.slice(),ss=gs.slice(),R=Array(triple?3:2).fill(0),cache=new Map(),rank=new Map(E.tie.map((id,i)=>[id,i]));
 let time=0,evictions=0,explores=0,peak=0,weightSums=Array(R.length).fill(0),actionCounts=[0,0],outcomeCounts=[0,0];
 const M=()=>({n:0,food:0,brier:0,expected:0,regret:0});
 const all=M(),early=M(),post=M(),useful=M();
 function admit(id){if(cache.has(id))return cache.get(id);if(cache.size>=8){const key=b=>utility?b.log:b.last;const b=[...cache.values()].sort((a,b)=>key(a)-key(b)||rank.get(a.id)-rank.get(b.id))[0];cache.delete(b.id);evictions++;}const b={id,n:[0,0],s:[0,0],e:-2,log:0,last:time};cache.set(id,b);peak=Math.max(peak,cache.size);return b;}
 function record(m,a,p,y,o){m.n++;m.food+=y;m.brier+=(p-y)**2;m.expected+=o.probs[a];m.regret+=Math.max(...o.probs)-o.probs[a];}
 for(const o of T){
  time++;
  let b=cacheArm?cache.get(o.id):null;
  if(evidence&&b)for(let a=0;a<2;a++){b.n[a]*=.995;b.s[a]*=.995;}
  const local=b?b.n.map((n,a)=>beta(n,b.s[a])):[.5,.5],w=b&&evidence?sigmoid(b.e):1,context=b?local.map((p,a)=>w*p+(1-w)*G[a]):G.slice();
  for(let a=0;a<2;a++){gn[a]*=.998;gs[a]*=.998;}
  const fast=gn.map((n,a)=>beta(n,gs[a])),slow=sn.map((n,a)=>beta(n,ss[a])),experts=triple?[context,fast,slow]:[fast,slow],W=softmax(R);
  let p=arm==="global_static"?G:arm==="global_fast"?fast:dual||triple?G.map((_,a)=>experts.reduce((z,x,j)=>z+W[j]*x[a],0)):context;
  if(!p.every(v=>Number.isFinite(v)&&v>0&&v<1))throw Error("prediction bounds");
  const explore=o.explore<.10,a=explore?Math.floor(o.pick*2):p[0]===p[1]?Math.floor(o.tie*2):Number(p[1]>p[0]),y=o.y[a];
  if(explore)explores++;
  actionCounts[a]++;outcomeCounts[a]+=y;
  record(all,a,p[a],y,o);if(o.j<8)record(early,a,p[a],y,o);if(o.post)record(post,a,p[a],y,o);if(o.u)record(useful,a,p[a],y,o);
  if(cacheArm){b=admit(o.id);b.log=.95*b.log+.05*(ll(context[a],y)-ll(G[a],y));if(evidence)b.e=Math.max(-12,Math.min(12,.98*b.e+ll(local[a],y)-ll(G[a],y)));b.n[a]++;b.s[a]+=y;b.last=time;}
  if(dual||triple)for(let j=0;j<R.length;j++){weightSums[j]+=W[j];R[j]=.95*R[j]+ll(experts[j][a],y);}
  gn[a]++;gs[a]+=y;sn[a]++;ss[a]+=y;
 }
 if(all.n!==5760||post.n!==2880||early.n!==T.filter(o=>o.j<8).length||useful.n!==T.filter(o=>o.u).length||actionCounts.reduce((s,v)=>s+v,0)!==all.n||outcomeCounts.reduce((s,v)=>s+v,0)!==all.food||cacheArm&&(peak!==8||evictions<16))throw Error("coverage/ledger");
 const out={seed,profile,arm,evictions,peak,explores,actionCounts,outcomeCounts,retained:[...cache.keys()].filter(id=>E.finalUseful.includes(id)).length,weights:dual||triple?weightSums.map(x=>x/all.n):null};
 for(const [k,m] of [["all",all],["early",early],["post",post],["useful",useful]])out[k]={...m,reward:m.food/m.n,brier:m.brier/m.n,expected:m.expected/m.n,regret:m.regret/m.n};
 return out;
}
function fixtures(){if(beta(0,0)!==.5||Math.abs(sigmoid(-2)-.11920292202211755)>1e-12||softmax([0,0,0]).some(x=>Math.abs(x-1/3)>1e-12)||Math.abs(softmax([-1000,-1000]).reduce((a,b)=>a+b,0)-1)>1e-12)throw Error("fixture");}
function evaluate(){
 fixtures();const seeds=range(32).map(i=>52700+i),rows=[];
 for(const seed of seeds)for(const profile of PROFILES){const E=robustEnv(seed,profile),T=tape(seed,E);for(const arm of ARMS)rows.push(run(seed,profile,arm,E,T));}
 const lookup=new Map(rows.map(r=>[r.seed+"/"+r.profile+"/"+r.arm,r]));if(rows.length!==1024||lookup.size!==1024)throw Error("trial coverage");
 const metric={reward:r=>r.all.reward,brier:r=>-r.all.brier,post:r=>r.post.reward,early:r=>r.early.reward,useful:r=>r.useful.reward};
 function paired(a,b,m,rs=PROFILES){const differences=seeds.map(seed=>avg(rs.map(p=>metric[m](lookup.get(seed+"/"+p+"/"+a))-metric[m](lookup.get(seed+"/"+p+"/"+b))))),mean=avg(differences),se=Math.sqrt(differences.reduce((z,d)=>z+(d-mean)**2,0)/31/32);return {a,b,m,profiles:rs,mean,ci:[mean-2.040*se,mean+2.040*se],differences};}
 const specs=[["global_fast","reward",0],["global_dual","reward",0],["cache_evidence_utility","reward",-.005],["cache_evidence_utility","reward",-.005,["rapid","long","weak"]],["cache_evidence_utility","post",0,["drift"]],["cache_evidence_utility","brier",-.003],["cache_evidence_utility","early",-.005],["cache_evidence_LRU","useful",0]];
 const gates=specs.map(([b,m,margin,rs])=>{const q=paired("triple_selective",b,m,rs);return {...q,margin,pass:q.ci[0]>margin};});
 const secondary=[paired("cache_evidence_utility","cache_evidence_LRU","reward"),paired("cache_evidence_utility","cache_utility_raw","reward"),paired("cache_utility_raw","cache_LRU_raw","reward"),paired("triple_selective","cache_evidence_utility","reward"),paired("triple_selective","cache_evidence_utility","useful")];
 const means={};for(const profile of [...PROFILES,"all"])means[profile]=Object.fromEntries(ARMS.map(arm=>{const rr=rows.filter(r=>r.arm===arm&&(profile==="all"||r.profile===profile)),m=f=>avg(rr.map(f));return [arm,{reward:m(r=>r.all.reward),brier:m(r=>r.all.brier),expected:m(r=>r.all.expected),regret:m(r=>r.all.regret),post:m(r=>r.post.reward),early:m(r=>r.early.reward),useful:m(r=>r.useful.reward),evictions:m(r=>r.evictions),retained:m(r=>r.retained),explore:m(r=>r.explores/r.all.n),weights:rr[0].weights?rr[0].weights.map((_,j)=>m(r=>r.weights[j])):null}];}));
 return {rows,means,gates,secondary,passed:gates.filter(g=>g.pass).length,total:gates.length,promote:gates.every(g=>g.pass),trials:rows.length,decisions:rows.reduce((z,r)=>z+r.all.n,0)};
}
if(typeof require!=="undefined"&&require.main===module)console.log(JSON.stringify(evaluate()));
