"use strict";
const A=require("node:assert/strict"),crypto=require("node:crypto"),fs=require("node:fs"),path=require("node:path");
const profiles={forwardReverse:[[.45,.85],[.85,.45]],reverseForward:[[.85,.45],[.45,.85]],stable:[[.45,.85],[.45,.85]],null:[[.5,.5],[.5,.5]]};
const PIVOT=128, DECAY=.98;
const arms=["adaptive","fixed","neutral","risk","safe","oracle"];
const costs=[30,45,55,70], T=1.998341, N=256, seeds=Array.from({length:64},(_,i)=>204000+i);
const windows={early:[0,64],after:[128,192],recovered:[192,256],all:[0,256]};
const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
const sum=a=>a.reduce((x,y)=>x+y,0);
function tape(seed,tag,i){
 const b=crypto.createHash("sha256").update("life176/"+tag+"/"+seed+"/"+i).digest();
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
const active=arms.slice(0,4), levels={regular:{initial:180,cap:320,upkeep:6},tight:{initial:130,cap:230,upkeep:10}};
function simulate(seed,regime,stress,audit=false){
 const env=levels[stress], prior=donor(seed,regime==="null");
 const states=Object.fromEntries(active.map(a=>[a,state(prior)]));
 const ledger=Object.fromEntries(arms.map(a=>[a,{reserve:env.initial,alive:true,survivalTicks:0,deathTick:null,income:0,upkeep:0,spent:0,reward:0,overflow:0,shortfall:0,invest:0,observed:0,forced:0,blocked:0,postNet:0}]));
 const trace=[], hash=crypto.createHash("sha256");
 for(let i=0;i<N;i++){
  const q=profiles[regime][+(i>=PIVOT)],o=tape(seed,"target",i), win=+(o.u<q[o.cue]),force=o.probe<.20;
  const income=2+o.safe%7;
  const vec=Object.fromEntries(active.map(a=>[a,forecast(states[a],o.cue)]));
  const all=Object.fromEntries(active.map(a=>[a,scores(states[a],vec[a])]));
  const risk=all.risk.neutral,riskMass=states.risk.banks[1][o.cue][1];
  const pred={adaptive:all.adaptive.posterior,fixed:all.fixed.fixed,neutral:all.neutral.neutral,
   risk:risk-.60*Math.sqrt(risk*(1-risk)/(riskMass+1)),safe:0,oracle:q[o.cue]};
  const actions={};
  if(audit)trace.push({i,o,income,win,force,actions,before:structuredClone(ledger),models:structuredClone(states)});
  for(const a of arms){
   const z=ledger[a];if(!z.alive)continue;
   const before=z.reserve+income-env.upkeep;
   const candidate=a!=="safe"&&(100*pred[a]>o.price||(active.includes(a)&&force));
   const affordable=before-o.price>=24;
   const spend=+(candidate&&affordable);
   if(candidate&&!affordable)z.blocked++;
   const reward=spend*100*win;
   const after=before-spend*o.price+reward;
   z.income+=income;z.upkeep+=env.upkeep;z.spent+=spend*o.price;z.reward+=reward;z.invest+=spend;
   if(active.includes(a)&&force&&spend)z.forced++;
   z.overflow+=Math.max(0,after-env.cap);z.shortfall+=Math.max(0,-after);
   z.reserve=Math.max(0,Math.min(env.cap,after));z.alive=z.reserve>0;
   if(i>=PIVOT)z.postNet+=income-env.upkeep-spend*o.price+reward;
   if(z.alive)z.survivalTicks++;else z.deathTick=i;
   if(active.includes(a)){if(spend){update(states[a],o.cue,win,vec[a]);z.observed++;}decay(states[a],DECAY);}
   actions[a]={spend,after,received:active.includes(a)&&spend?win:null};
  }
  hash.update(JSON.stringify([o,win])+"\n");
 }
 return {seed,regime,stress,hash:hash.digest("hex"),ledger,...(audit?{trace}:{})};
}
function ci(a){
 const m=avg(a),sd=Math.sqrt(sum(a.map(x=>(x-m)**2))/(a.length-1)),h=T*sd/Math.sqrt(a.length);
 return {mean:m,lo:m-h,hi:m+h};
}
function accounting(row){
 const e=levels[row.stress];return arms.every(a=>{
  const z=row.ledger[a];return e.initial+z.income-z.upkeep-z.spent+z.reward-z.overflow+z.shortfall===z.reserve&&
   z.reserve>=0&&z.reserve<=e.cap&&z.alive===(z.reserve>0)&&z.alive===(z.deathTick===null)&&
   z.survivalTicks===(z.alive?N:z.deathTick)&&z.invest<=(z.deathTick??N)&&z.forced<=z.invest&&
   z.observed===(active.includes(a)?z.invest:0)&&(a!=="safe"||z.invest===0);
 });
}
function summary(rows){
 A.equal(rows.length,512);
 const groups={},group=(stress,regime)=>rows.filter(r=>r.regime===regime&&r.stress===stress);
 const refs=["fixed","neutral","risk"], changes=["forwardReverse","reverseForward"];
 for(const stress in levels){
  groups[stress]={};
  for(const regime in profiles){
   const r=group(stress,regime);A.deepEqual(r.map(x=>x.seed),seeds);
   const comp=(a,b,f)=>ci(r.map(x=>f(x.ledger[a])-f(x.ledger[b])));
   groups[stress][regime]={arms:Object.fromEntries(arms.map(a=>[a,Object.fromEntries(["alive","reserve","invest","blocked","postNet"].map(k=>[k,avg(r.map(x=>+x.ledger[a][k]))]))])),
    refs:Object.fromEntries(refs.map(b=>[b,{survival:comp("adaptive",b,z=>+z.alive),reserve:comp("adaptive",b,z=>z.reserve),postNet:comp("adaptive",b,z=>z.postNet/128)}]))};
  }
 }
 const pooled=Object.fromEntries(refs.map(b=>[b,ci(seeds.map((_,j)=>avg(Object.keys(levels).flatMap(stress=>changes.map(regime=>{
  const z=group(stress,regime)[j].ledger;return (z.adaptive.postNet-z[b].postNet)/128;
 })))))]));
 const informative=Object.values(groups).flatMap(g=>Object.entries(g).filter(([k])=>k!=="null").map(([,v])=>v));
 const shifted=Object.values(groups).flatMap(g=>changes.map(k=>g[k]));
 const comfort=Object.values(groups).map(g=>g.stable);
 const nulls=Object.values(groups).map(g=>g.null);
 const gates={
  viableHeadroom:informative.every(g=>g.arms.oracle.alive>=.75)&&shifted.some(g=>g.arms.oracle.alive>g.arms.safe.alive+.15),
  matchedFixedGain:pooled.fixed.lo>0,
  conventionalGain:pooled.neutral.lo>0&&pooled.risk.lo>0,
  survivalNoRegression:informative.every(g=>refs.every(b=>g.refs[b].survival.lo>-.05)),
  terminalReserve:shifted.every(g=>refs.every(b=>g.refs[b].reserve.lo> -15)),
  stationary:comfort.every(g=>g.refs.neutral.postNet.lo> -1),
  null: nulls.every(g=>g.refs.neutral.postNet.lo> -1&&g.refs.neutral.postNet.hi<1),
  ledger:rows.every(accounting)
 };
 return {stage:176,worlds:rows.length,scheduledOpportunities:rows.length*N,gates,passed:Object.values(gates).every(Boolean),promotion:false,groups,pooled};
}
if(process.argv[2]==="test"){
 for(const stress in levels)for(const regime in profiles){
  const r=simulate(204900,regime,stress,true);A.deepEqual(r,simulate(204900,regime,stress,true));A.ok(accounting(r));
  for(let i=0;i<N-1;i++){
   const t=r.trace[i], next=r.trace[i+1];
   for(const a of arms){
    const pre=t.before[a], v=t.actions[a];
    if(!pre.alive){A.equal(v,undefined);A.deepEqual(next.before[a],pre);continue;}
    if(v.spend)A.ok(pre.reserve+t.income-levels[stress].upkeep-t.o.price>=24);
    if(active.includes(a)){const expect=structuredClone(t.models[a]);if(v.spend)update(expect,t.o.cue,t.win,forecast(expect,t.o.cue));decay(expect,DECAY);A.deepEqual(next.models[a],expect);A.equal(v.received,v.spend?t.win:null);}
   }
  }
 }
 console.log("LIFE176 fixtures: deterministic, reserve bounded, affordability, no side-channel feedback, exact reserve ledger");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=Object.keys(levels).flatMap(stress=>Object.keys(profiles).flatMap(regime=>seeds.map(s=>simulate(s,regime,stress))));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"world-ledgers.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summary(rows)));
}else throw Error("test | run OUT");
