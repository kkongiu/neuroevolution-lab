"use strict";
// LIFE75C: detector-triggered global reference, docs/BAI_LIFE75C_PROTOCOL.md
const ARMS=["LRU","evidence_utility","evidence_globalfast","evidence_globaladaptive","evidence_trigger_pooled","evidence_trigger_capped","evidence_trigger_robust"];
const CAP=8;
function rng(seed){let x=seed>>>0;return ()=>{x=(x+0x6D2B79F5)>>>0;let z=x;z=Math.imul(z^(z>>>15),z|1);z^=z+Math.imul(z^(z>>>7),z|61);return ((z^(z>>>14))>>>0)/4294967296;};}
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
const range=n=>Array.from({length:n},(_,i)=>i);
const avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
const prob=(u,a)=>u?(a===0?.25:.75):(a===0?.75:.25);
const ll=(p,y)=>Math.log(y?p:1-p);
function environment(seed,stage,regime){
 const r=rng(seed*7919+191), bg=[{n:0,s:0},{n:0,s:0}];
 for(const a of shuffle(Array.from({length:512},(_,i)=>i%2),r)){bg[a].n++;bg[a].s+=Number(r()<prob(false,a));}
 const global=bg.map(b=>(b.s+1)/(b.n+2));
 const ids=range(stage===69?8:24),classes=shuffle(ids,r), useful=new Set(classes.slice(0,stage===69?4:8));
 const stream=[],test=[],add=(id,kind,arr=stream)=>{const a=Math.floor(r()*2),u=useful.has(id);arr.push({id,a,y:Number(r()<prob(u,a)),u,kind});};
 if(stage===69){
  for(let i=0;i<160;i++)for(const id of shuffle(ids,r))add(id,i<96?"train":"score");
  for(let id=8;id<12;id++)for(let i=0;i<32;i++)add(id,"distract");
  for(let i=0;i<128;i++)for(const id of shuffle(ids,r))add(id,"test",test);
 }else{
  const hot=shuffle(ids,r).slice(0,8);let order=[];
  for(let b=0;b<180;b++){
   if(b===90){const old=shuffle([...useful],r).slice(0,4),fresh=shuffle(ids.filter(i=>!useful.has(i)),r).slice(0,4);for(const i of old)useful.delete(i);for(const i of fresh)useful.add(i);}
   if(!order.length)order=shuffle(ids,r);
   const id=regime==="equal"?order.shift():r()<.6?hot[Math.floor(r()*8)]:ids[Math.floor(r()*24)];
   for(let j=0;j<32;j++){add(id,"online");Object.assign(stream[stream.length-1],{block:b,j});}
  }
 }
 const tie=shuffle(range(stage===69?12:24),r);return {global,stream,test,tie,finalUseful:[...useful]};
}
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
function run(seed,stage,regime,arm,E){
 const r=rng(seed*4357+37),cache=new Map(), rank=new Map(E.tie.map((id,i)=>[id,i])),shrink=arm.startsWith("shrink_")||arm.startsWith("decay_"),decay=arm.startsWith("decay_"),frequency=arm==="decay_frequency",evidence=arm.startsWith("evidence_");
 let clock=0,evictions=0,hit=0,admissions=0,peak=0;const evicted=[];
 const trigger=arm.startsWith("evidence_trigger_"),globalNew=arm.startsWith("evidence_global")||trigger,adaptive=arm.startsWith("evidence_globaladaptive");
 const tape=[];let firstTrigger=null;
 let global=E.global.slice(),gn=[32,32],gs=E.global.map(p=>32*p),gr=0,gfast=global.slice(),gw=0,gws=0,gwp=0,gpn=0;
 const measures=()=>({n:0,brier:0,loss:0,reward:0,usefulN:0,usefulBrier:0,usefulReward:0});
 const all=measures(),early=measures(),post=measures();
 function entry(id,kind){
  if(cache.has(id)){hit++;return cache.get(id);}
  if(arm!=="unbounded"&&cache.size>=CAP){
   let choices=[...cache.values()].filter(b=>stage!==69||b.id<8);
   if(!choices.length)throw Error("no eligible");
   const key=b=>arm==="LRU"||arm.endsWith("_LRU")?b.last:arm==="LFU"?b.count:frequency?Math.max(0,b.log)*Math.sqrt(1+b.visits*.995**(clock-b.last))+Math.min(0,b.log):b.log;
   let b;
   if(arm==="random")b=choices[Math.floor(r()*choices.length)];
   else b=choices.sort((a,b)=>key(a)-key(b)||(arm==="LFU"||frequency?a.last-b.last:0)||rank.get(a.id)-rank.get(b.id))[0];
   cache.delete(b.id);evictions++;evicted.push(b.id);
  }
  const b={id,n:[0,0],s:[0,0],last:clock,count:0,visits:0,log:0,brier:0,e:-2};cache.set(id,b);admissions++;peak=Math.max(peak,cache.size);return b;
 }
 function local(b){return b?b.n.map((n,a)=>(b.s[a]+1)/(n+2)):[.5,.5];}
 function predictions(b){if(!b)return global;if(evidence){const w=arm.endsWith("_static_mix")?.5:arm==="evidence_raw_utility"?1:1/(1+Math.exp(-b.e));return local(b).map((p,a)=>w*p+(1-w)*global[a]);}return b.n.map((n,a)=>shrink?(b.s[a]+8*global[a])/(n+8):(b.s[a]+1)/(n+2));}
 function measure(m,o,p){
  const greedy=p[0]===p[1]?(o.probs?avg(o.probs):.5):(o.probs?o.probs[p[0]>p[1]?0:1]:prob(o.u,p[0]>p[1]?0:1)),sq=(p[o.a]-o.y)**2;
  m.n++;m.brier+=sq;m.loss-=ll(p[o.a],o.y);m.reward+=greedy;
  if(o.u){m.usefulN++;m.usefulBrier+=sq;m.usefulReward+=greedy;}
 }
 for(const o of E.stream){
  clock++;
  if(globalNew){for(let a=0;a<2;a++){gn[a]*=.998;gs[a]*=.998;}gfast=gn.map((n,a)=>(gs[a]+1)/(n+2));gw=trigger?Number(firstTrigger!==null):adaptive?1/(1+Math.exp(-(2*gr-2))):1;global=gfast.map((p,a)=>gw*p+(1-gw)*E.global[a]);gws+=gw;if(o.post){gwp+=gw;gpn++;}}
  // On cache miss, use the common frozen background estimate for the first prediction;
  // the admitted slot learns that outcome, and uses its own posterior thereafter.
  const prior=cache.get(o.id);if((decay||evidence)&&prior){const f=evidence?.995:.98;for(let a=0;a<2;a++){prior.n[a]*=f;prior.s[a]*=f;}}const p=predictions(prior),lp=local(prior)[o.a],b=entry(o.id,o.kind),g=global[o.a];
  if(stage>=70){measure(all,o,p);if(o.j<8)measure(early,o,p);if(o.post??(o.block>=90))measure(post,o,p);}
  if(o.kind!=="train"){b.log=.95*b.log+.05*(ll(p[o.a],o.y)-ll(g,o.y));b.brier=.95*b.brier+.05*((g-o.y)**2-(p[o.a]-o.y)**2);}
  if(evidence)b.e=Math.max(-12,Math.min(12,.98*b.e+ll(lp,o.y)-ll(g,o.y)));b.n[o.a]++;b.s[o.a]+=o.y;b.count++;b.visits=b.visits*.995**(clock-b.last)+1;b.last=clock;
  if(globalNew){if(adaptive)gr=Math.max(-12,Math.min(12,.99*gr+ll(gfast[o.a],o.y)-ll(E.global[o.a],o.y)));gn[o.a]++;gs[o.a]+=o.y;}
  if(trigger){tape.push({id:o.id,agree:o.a===0?o.y===1:o.y===0});if(tape.length>128)tape.shift();if(firstTrigger===null&&clock>=128&&clock%16===0){const hits=Array(32).fill(0),scores=Array(32).fill(0);for(const q of tape){hits[q.id]++;scores[q.id]+=q.agree?Math.log(.30/.75):Math.log(.70/.25);}const total=scores.reduce((a,b)=>a+b,0),balanced=scores.reduce((a,b,i)=>a+b*Math.min(1,8/Math.max(1,hits[i])),0),spread=scores.filter((v,i)=>hits[i]>=3&&v>0).length;const yes=arm.endsWith("_pooled")?total>8:arm.endsWith("_capped")?balanced>8:total>8&&spread>=4&&total-Math.max(0,...scores)>8;if(yes)firstTrigger=clock;}}
 }
 if(stage===69){
  if(arm!=="unbounded"&&(evictions!==4||peak!==8))throw Error("matched turnover");
  for(const o of E.test)measure(all,o,predictions(cache.get(o.id)));
  const seen=new Map();for(const o of E.stream.filter(x=>x.id<8))seen.set(o.id,(seen.get(o.id)||0)+1);
  if(seen.size!==8||[...seen.values()].some(n=>n!==160))throw Error("exposure");
 }else if(arm!=="unbounded"&&(evictions<16||peak>CAP))throw Error("online exposure");
 const usefulIds=new Set(E.finalUseful);
 const out={seed,stage,regime,arm,evictions,admissions,peak,hits:hit,hitRate:hit/E.stream.length,usefulRetained:[...cache.keys()].filter(id=>usefulIds.has(id)).length,redundantRetained:[...cache.keys()].filter(id=>!usefulIds.has(id)).length,evicted};
 for(const [name,m] of [["all",all],["early",early],["post",post]]){out[name]={n:m.n,brier:m.n?m.brier/m.n:null,loss:m.n?m.loss/m.n:null,reward:m.n?m.reward/m.n:null,usefulBrier:m.usefulN?m.usefulBrier/m.usefulN:null,usefulReward:m.usefulN?m.usefulReward/m.usefulN:null};}
 if(globalNew){out.globalWeight=gws/clock;out.postGlobalWeight=gpn?gwp/gpn:null;}if(trigger)out.firstTrigger=firstTrigger;return out;
}
function stageRun(stage){
 const seeds=range(32).map(i=>52600+i),regimes=["rapid","long","weak","drift"],rows=[];
 for(const seed of seeds)for(const regime of regimes){const E=robustEnv(seed,regime);for(const arm of ARMS){const row=run(seed,stage,regime,arm,E);if(row.all.n!==E.stream.length||row.post.n!==E.stream.filter(o=>o.post).length||row.early.n!==E.stream.filter(o=>o.j<8).length)throw Error("profile metric coverage");rows.push(row);}}
 if(rows.some(r=>r.all.n!==5760||r.post.n!==2880||r.early.n<=0||!Number.isFinite(r.all.brier)||r.all.brier<=0))throw Error("metric coverage");
 const lookup=new Map(rows.map(r=>[r.seed+"/"+r.regime+"/"+r.arm,r]));if(lookup.size!==seeds.length*regimes.length*ARMS.length)throw Error("coverage");
 const metric={ret:r=>r.usefulRetained,brier:r=>-r.all.brier,post:r=>-r.post.brier,reward:r=>r.all.reward};
 const primary="evidence_trigger_robust";
 const specs=[["evidence_utility","post",0,["drift"]],["LRU","post",0,["drift"]],["evidence_utility","brier",-.003,["rapid","long","weak"]],["LRU","brier",0],["evidence_utility","reward",-.005],["evidence_trigger_capped","brier",-.001]];
 const gates=specs.map(([b,m,margin,rs=regimes])=>{const ds=seeds.map(seed=>avg(rs.map(reg=>metric[m](lookup.get(seed+"/"+reg+"/"+primary))-metric[m](lookup.get(seed+"/"+reg+"/"+b))))),mean=avg(ds),se=Math.sqrt(ds.reduce((s,x)=>s+(x-mean)**2,0)/31/32),ci=[mean-2.040*se,mean+2.040*se];return {b,m,margin,regimes:rs,mean,ci,pass:ci[0]>margin,differences:ds};});
 const detector={};
 for(const arm of ARMS.filter(a=>a.startsWith("evidence_trigger_"))){const rr=rows.filter(r=>r.arm===arm),ordinary=rr.filter(r=>r.regime!=="drift"),drift=rr.filter(r=>r.regime==="drift");detector[arm]={falseAlerts:ordinary.filter(r=>r.firstTrigger!==null).length,ordinaryN:ordinary.length,preAlerts:drift.filter(r=>r.firstTrigger!==null&&r.firstTrigger<=2880).length,timely:drift.filter(r=>r.firstTrigger!==null&&r.firstTrigger>2880&&r.firstTrigger<=3008).length,driftN:drift.length,postAlerts:drift.filter(r=>r.firstTrigger!==null&&r.firstTrigger>2880).length,byProfile:Object.fromEntries(regimes.map(reg=>[reg,rr.filter(r=>r.regime===reg&&r.firstTrigger!==null).length]))};}
 const d=detector[primary];gates.push({m:"ordinary_false_alert_rate",rate:d.falseAlerts/d.ordinaryN,limit:.10,pass:d.falseAlerts/d.ordinaryN<=.10},{m:"drift_timely_rate",rate:d.timely/d.driftN,limit:.85,pass:d.timely/d.driftN>=.85});
 const means={};
 for(const reg of [...regimes,"all"])means[reg]=Object.fromEntries(ARMS.map(arm=>{const rr=rows.filter(x=>x.arm===arm&&(reg==="all"||x.regime===reg));const mean=f=>avg(rr.map(f));return [arm,{brier:mean(r=>r.all.brier),loss:mean(r=>r.all.loss),reward:mean(r=>r.all.reward),usefulBrier:mean(r=>r.all.usefulBrier),usefulReward:mean(r=>r.all.usefulReward),post:stage>=70?mean(r=>r.post.brier):null,early:stage>=70?mean(r=>r.early.brier):null,retained:mean(r=>r.usefulRetained),evictions:mean(r=>r.evictions),hitRate:mean(r=>r.hitRate),minEvictions:Math.min(...rr.map(r=>r.evictions)),globalWeight:rr[0].globalWeight===undefined?null:mean(r=>r.globalWeight),postGlobalWeight:rr[0].postGlobalWeight===undefined?null:mean(r=>r.postGlobalWeight)}];}));
 return {stage,rows,means,gates,detector,passed:gates.filter(g=>g.pass).length,total:gates.length,promote:gates.every(g=>g.pass),trials:rows.length,predictions:rows.reduce((s,r)=>s+r.all.n,0)};
}
if(typeof module!=="undefined")module.exports={stageRun};
if(typeof require!=="undefined"&&require.main===module)console.log(JSON.stringify(stageRun(75)));
