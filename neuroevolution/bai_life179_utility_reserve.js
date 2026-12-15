"use strict";
const A=require("node:assert/strict"),crypto=require("node:crypto"),fs=require("node:fs"),path=require("node:path");
const profiles={forwardReverse:[[.45,.85],[.85,.45]],reverseForward:[[.85,.45],[.45,.85]],stable:[[.45,.85],[.45,.85]],null:[[.5,.5],[.5,.5]]};
const PIVOT=128, DECAY=.98;
const arms=["adaptive","fixed","neutral","risk","utilityAdaptive","utilityNeutral","utilityFixed","safe","oracle"];
const costs=[30,45,55,70], T=1.998341, N=256, seeds=Array.from({length:64},(_,i)=>210000+i);
const windows={early:[0,64],after:[128,192],recovered:[192,256],all:[0,256]};
const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
const sum=a=>a.reduce((x,y)=>x+y,0);
function tape(seed,tag,i){
 const b=crypto.createHash("sha256").update("life179/"+tag+"/"+seed+"/"+i).digest();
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
const active=arms.slice(0,-2), levels={regular:{initial:180,cap:320,upkeep:6},tight:{initial:130,cap:230,upkeep:10}};
function utilityChoice(r, price, p, cap){
 const u=x=>Math.log1p(Math.max(0,Math.min(cap,x))/24);
 return p*u(r-price+100)+(1-p)*u(r-price)>u(r)+1e-14;
}
function simulate(seed,regime,stress,audit=false){
 const env=levels[stress], prior=donor(seed,regime==="null");
 const states=Object.fromEntries(active.map(a=>[a,state(prior)]));
 const ledger=Object.fromEntries(arms.map(a=>[a,{reserve:env.initial,alive:true,survivalTicks:0,deathTick:null,income:0,upkeep:0,spent:0,reward:0,overflow:0,shortfall:0,invest:0,observed:0,forced:0,blocked:0,postNet:0,observedCue:[0,0],extraInvest:0,forcedNet:0}]));
 const trace=[], hash=crypto.createHash("sha256");
 for(let i=0;i<N;i++){
  const q=profiles[regime][+(i>=PIVOT)],o=tape(seed,"target",i), win=+(o.u<q[o.cue]);
  const income=2+o.safe%7;
  const vec=Object.fromEntries(active.map(a=>[a,forecast(states[a],o.cue)]));
  const all=Object.fromEntries(active.map(a=>[a,scores(states[a],vec[a])]));
  const risk=all.risk.neutral,riskMass=states.risk.banks[1][o.cue][1];
  const pred={adaptive:all.adaptive.posterior,fixed:all.fixed.fixed,neutral:all.neutral.neutral,
   risk:risk-.60*Math.sqrt(risk*(1-risk)/(riskMass+1)),utilityAdaptive:all.utilityAdaptive.posterior,utilityNeutral:all.utilityNeutral.neutral,utilityFixed:all.utilityFixed.fixed,safe:0,oracle:q[o.cue]};
  const actions={};
  if(audit)trace.push({i,o,income,win,actions,before:structuredClone(ledger),models:structuredClone(states)});
  for(const a of arms){
   const z=ledger[a];if(!z.alive)continue;
   const before=z.reserve+income-env.upkeep;
   const force=false;
   const prefer=a!=="safe"&&(a.startsWith("utility")?utilityChoice(before,o.price,pred[a],env.cap):100*pred[a]>o.price);
   const candidate=prefer||force;
   const affordable=before-o.price>=24;
   const spend=+(candidate&&affordable);
   if(candidate&&!affordable)z.blocked++;
   const reward=spend*100*win;
   const after=before-spend*o.price+reward;
   z.income+=income;z.upkeep+=env.upkeep;z.spent+=spend*o.price;z.reward+=reward;z.invest+=spend;
   if(force&&spend){z.forced++;if(!prefer){z.extraInvest++;z.forcedNet+=100*win-o.price;}}
   z.overflow+=Math.max(0,after-env.cap);z.shortfall+=Math.max(0,-after);
   z.reserve=Math.max(0,Math.min(env.cap,after));z.alive=z.reserve>0;
   if(i>=PIVOT)z.postNet+=income-env.upkeep-spend*o.price+reward;
   if(z.alive)z.survivalTicks++;else z.deathTick=i;
   if(active.includes(a)){if(spend){update(states[a],o.cue,win,vec[a]);z.observed++;z.observedCue[o.cue]++;}decay(states[a],DECAY);}
   actions[a]={spend,after,force,prefer,received:active.includes(a)&&spend?win:null};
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
   z.observed===sum(z.observedCue)&&z.extraInvest<=z.forced&&z.observed===(active.includes(a)?z.invest:0)&&(a!=="safe"||z.invest===0);
 });
}
function summary(rows){
 A.equal(rows.length,512);
 const groups={},where=(stress,regime)=>rows.filter(r=>r.regime===regime&&r.stress===stress);
 const shifts=["forwardReverse","reverseForward"], refs=["adaptive","utilityNeutral","utilityFixed","risk"];
 for(const stress in levels){
  groups[stress]={};
  for(const regime in profiles){
   const rr=where(stress,regime);A.deepEqual(rr.map(r=>r.seed),seeds);
   const paired=(ref,k,scale=1)=>ci(rr.map(r=>(+r.ledger.utilityAdaptive[k]-+r.ledger[ref][k])/scale));
   groups[stress][regime]={arms:Object.fromEntries(arms.map(a=>[a,Object.fromEntries(["alive","reserve","invest","blocked","postNet"].map(k=>[k,avg(rr.map(r=>+r.ledger[a][k]))]))])),
    refs:Object.fromEntries(refs.map(a=>[a,{survival:paired(a,"alive"),reserve:paired(a,"reserve"),postNet:paired(a,"postNet",128)}]))};
  }
 }
 const regular=groups.regular,cells=shifts.map(k=>regular[k]);
 const pooled=ci(seeds.map((_,j)=>avg(shifts.map(g=>{const z=where("regular",g)[j].ledger;return +z.utilityAdaptive.alive-+z.adaptive.alive;}))));
 const gates={
  sameBeliefsBenefit:pooled.lo>0,
  directionalNI:cells.every(g=>g.refs.adaptive.survival.lo>-.05),
  matchedLearningNI:cells.every(g=>["utilityNeutral","utilityFixed"].every(a=>g.refs[a].survival.lo>-.05)),
  conventionalNI:cells.every(g=>g.refs.risk.survival.lo>-.05),
  terminalEnergy:cells.every(g=>g.refs.adaptive.reserve.lo> -15),
  stableSafety:regular.stable.refs.adaptive.survival.lo>-.05,
  nullSafety:regular.null.refs.utilityNeutral.survival.lo>-.05,
  ledger:rows.every(r=>accounting(r)&&arms.every(a=>r.ledger[a].extraInvest===0&&r.ledger[a].forced===0))
 };
 return {stage:179,worlds:rows.length,scheduledOpportunities:rows.length*N,gates,passed:Object.values(gates).every(Boolean),promotion:false,groups,pooled};
}
if(process.argv[2]==="test"){
 A.equal(utilityChoice(100,50,.51,320),false);
 A.equal(utilityChoice(200,45,.8,320),true);
 A.equal(utilityChoice(320,30,.8,320),false);
 A.equal(utilityChoice(100,50,0,320),false);
 A.equal(utilityChoice(100,50,1,320),true);
 for(const level in levels)for(const regime in profiles){
  const r=simulate(210900,regime,level,true);A.ok(accounting(r));A.deepEqual(r,simulate(210900,regime,level,true));
  for(const t of r.trace)for(const a of active){
   const action=t.actions[a];if(!action)continue;
   A.equal(action.force,false);A.equal(action.received,action.spend?t.win:null);
   if(action.spend){const z=t.before[a];A.ok(z.reserve+t.income-levels[level].upkeep-t.o.price>=24);}
  }
 }
 console.log("LIFE179: utility including capacity and downside, exact reserve ledger, no forced investment or side-channel feedback");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=Object.keys(levels).flatMap(stress=>Object.keys(profiles).flatMap(regime=>seeds.map(s=>simulate(s,regime,stress))));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"world-ledgers.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summary(rows)));
}else throw Error("test | run OUT");
