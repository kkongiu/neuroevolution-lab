"use strict";
const A=require("node:assert/strict"),crypto=require("node:crypto"),fs=require("node:fs"),path=require("node:path");
const profiles={forwardReverse:[[.45,.85],[.85,.45]],reverseForward:[[.85,.45],[.45,.85]],stable:[[.45,.85],[.45,.85]],null:[[.5,.5],[.5,.5]]};
const PIVOT=128, DECAY=.98;
const arms=["adaptive","fixed","neutral","risk","utilityAdaptive","utilityNeutral","utilityFixed","delayAwareAdaptive","delayAwareNeutral","safe","oracle"];
const costs=[30,45,55,70], T=1.998341, N=256, seeds=Array.from({length:64},(_,i)=>212000+i);
const windows={early:[0,64],after:[128,192],recovered:[192,256],all:[0,256]};
const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
const sum=a=>a.reduce((x,y)=>x+y,0);
function tape(seed,tag,i){
 const b=crypto.createHash("sha256").update("life180/"+tag+"/"+seed+"/"+i).digest();
 return {cue:+(b.readUInt32LE(0)/2**32<(tag==="donor"?.5:.65)),
  u:b.readUInt32LE(4)/2**32,probe:b.readUInt32LE(8)/2**32,price:costs[b[12]&3],safe:20+b[13]%40,delayDraw:b[14]};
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
const delayModes=["immediate","commitment"];
function simulate(seed,regime,stress,mode,audit=false){
 const env=levels[stress], prior=donor(seed,regime==="null");
 const states=Object.fromEntries(active.map(a=>[a,state(prior)]));
 const ledger=Object.fromEntries(arms.map(a=>[a,{reserve:env.initial,alive:true,survivalTicks:0,deathTick:null,income:0,upkeep:0,spent:0,reward:0,overflow:0,shortfall:0,invest:0,observed:0,matured:0,aborted:0,blocked:0,lockedTicks:0,pending:null}]));
 const trace=[], hash=crypto.createHash("sha256");
 for(let i=0;i<N;i++){
  const q=profiles[regime][+(i>=PIVOT)],o=tape(seed,"target",i), win=+(o.u<q[o.cue]),income=2+o.safe%7;
  const delay=mode==="immediate"?0:[0,2,5,8][o.delayDraw&3];
  const vec=Object.fromEntries(active.map(a=>[a,forecast(states[a],o.cue)]));
  const all=Object.fromEntries(active.map(a=>[a,scores(states[a],vec[a])]));
  const risk=all.risk.neutral,riskMass=states.risk.banks[1][o.cue][1];
  const pred={adaptive:all.adaptive.posterior,fixed:all.fixed.fixed,neutral:all.neutral.neutral,
   risk:risk-.60*Math.sqrt(risk*(1-risk)/(riskMass+1)),utilityAdaptive:all.utilityAdaptive.posterior,utilityNeutral:all.utilityNeutral.neutral,utilityFixed:all.utilityFixed.fixed,
   delayAwareAdaptive:all.delayAwareAdaptive.posterior,delayAwareNeutral:all.delayAwareNeutral.neutral,safe:0,oracle:q[o.cue]};
  const actions={};
  if(audit)trace.push({i,o,income,delay,win,actions,before:structuredClone(ledger),models:structuredClone(states)});
  for(const a of arms){
   const z=ledger[a];if(!z.alive)continue;
   const before=z.reserve+income-env.upkeep;
   let spend=0,reward=0,received=null;
   const locked=z.pending!==null;
   if(locked){
    z.lockedTicks++;
    if(before>0&&i===z.pending.due){
     const x=z.pending; z.pending=null; z.matured++;reward=100*x.win;
     if(active.includes(a)){update(states[a],x.cue,x.win,forecast(states[a],x.cue));z.observed++;received={cue:x.cue,win:x.win};}
    }
   }else{
    const fullCost=o.price+(a.startsWith("delayAware")?delay*Math.max(0,env.upkeep-5):0);
    const prefer=a!=="safe"&&((a.startsWith("utility")||a.startsWith("delayAware"))?utilityChoice(before,fullCost,pred[a],env.cap):100*pred[a]>o.price);
    const affordable=before-o.price>=24;
    spend=+(prefer&&affordable);
    if(prefer&&!affordable)z.blocked++;
    if(spend){
     if(delay){z.pending={due:i+delay,cue:o.cue,win};}
     else{z.matured++;reward=100*win;
      if(active.includes(a)){update(states[a],o.cue,win,vec[a]);z.observed++;received={cue:o.cue,win};}}
    }
   }
   const after=before-spend*o.price+reward;
   z.income+=income;z.upkeep+=env.upkeep;z.spent+=spend*o.price;z.reward+=reward;z.invest+=spend;
   z.overflow+=Math.max(0,after-env.cap);z.shortfall+=Math.max(0,-after);
   z.reserve=Math.max(0,Math.min(env.cap,after));z.alive=z.reserve>0;
   if(z.alive)z.survivalTicks++;else{z.deathTick=i;if(z.pending!==null){z.aborted++;z.pending=null;}}
   actions[a]={spend,received,locked};
   if(active.includes(a))decay(states[a],DECAY);
  }
  hash.update(JSON.stringify([o,win])+"\n");
 }
 for(const z of Object.values(ledger)){z.pendingAtEnd=+(z.pending!==null);delete z.pending;}
 return {seed,regime,stress,mode,hash:hash.digest("hex"),ledger,...(audit?{trace}:{})};
}
function ci(a){
 const m=avg(a),sd=Math.sqrt(sum(a.map(x=>(x-m)**2))/(a.length-1)),h=T*sd/Math.sqrt(a.length);
 return {mean:m,lo:m-h,hi:m+h};
}
function accounting(row){
 const e=levels[row.stress];return arms.every(a=>{
  const z=row.ledger[a];return e.initial+z.income-z.upkeep-z.spent+z.reward-z.overflow+z.shortfall===z.reserve&&
   z.reserve>=0&&z.reserve<=e.cap&&z.alive===(z.reserve>0)&&z.alive===(z.deathTick===null)&&z.survivalTicks===(z.deathTick??N)&&
   z.invest===z.matured+z.aborted+z.pendingAtEnd&&z.observed===(active.includes(a)?z.matured:0)&&
   z.invest+z.lockedTicks<=(z.deathTick===null?N:z.deathTick+1)&&(a!=="safe"||z.invest===0);
 });
}
function summary(rows){
 A.equal(rows.length,1024);const groups={},idx=(stress,regime,mode)=>rows.filter(r=>r.regime===regime&&r.stress===stress&&r.mode===mode);
 const shifts=["forwardReverse","reverseForward"],refs=["adaptive","utilityAdaptive","utilityNeutral","delayAwareNeutral","risk"];
 for(const stress in levels){
  groups[stress]={};
  for(const regime in profiles){
   groups[stress][regime]={};
   for(const mode of delayModes){
    const rr=idx(stress,regime,mode);A.deepEqual(rr.map(r=>r.seed),seeds);
    const paired=(ref,k)=>ci(rr.map(r=>+r.ledger.delayAwareAdaptive[k]-+r.ledger[ref][k]));
    groups[stress][regime][mode]={arms:Object.fromEntries(arms.map(a=>[a,Object.fromEntries(["alive","reserve","invest","matured","lockedTicks","aborted","pendingAtEnd"].map(k=>[k,avg(rr.map(r=>+r.ledger[a][k]))]))])),
     refs:Object.fromEntries(refs.map(a=>[a,{survival:paired(a,"alive"),reserve:paired(a,"reserve")}]))};
   }
  }
 }
 const regular=groups.regular,cells=shifts.map(k=>regular[k].commitment);
 const by=(mode,ref)=>ci(seeds.map((_,j)=>avg(shifts.map(g=>{const z=idx("regular",g,mode)[j].ledger;return +z.delayAwareAdaptive.alive-+z[ref].alive;}))));
 const pooled=by("commitment","adaptive");
 const gates={
  immediatePositive:by("immediate","adaptive").lo>0,
  commitmentViable:cells.every(g=>g.arms.oracle.alive>=.75),
  commitmentBenefit:pooled.lo>0,
  reserveCostNI:cells.every(g=>g.refs.utilityAdaptive.survival.lo>-.05),
  matchedLearningNI:cells.every(g=>g.refs.delayAwareNeutral.survival.lo>-.05),
  noLargeConventionalLoss:cells.every(g=>g.refs.risk.survival.lo>-.05),
  terminalEnergy:cells.every(g=>g.refs.adaptive.reserve.lo> -15),
  ledger:rows.every(r=>accounting(r)&&idx(r.stress,r.regime,"immediate")[seeds.indexOf(r.seed)].hash===r.hash)
 };
 return {stage:180,worlds:rows.length,scheduledOpportunities:rows.length*N,gates,passed:Object.values(gates).every(Boolean),promotion:false,groups,pooled};
}
if(process.argv[2]==="test"){
 for(const stress in levels){
  const a=simulate(212900,"forwardReverse",stress,"immediate"), b=simulate(212900,"forwardReverse",stress,"commitment",true);
  A.equal(a.hash,b.hash);A.deepEqual(a.ledger.delayAwareAdaptive,a.ledger.utilityAdaptive);A.deepEqual(a.ledger.delayAwareNeutral,a.ledger.utilityNeutral);
  A.ok(accounting(a)&&accounting(b));
  let later=0;
  for(const t of b.trace)for(const x of active){
   const act=t.actions[x],prev=t.before[x];if(!act)continue;
   if(prev.pending!==null){
    A.equal(act.spend,0);
    if(act.received!==null){A.equal(t.i,prev.pending.due);A.equal(act.received.cue,prev.pending.cue);A.equal(act.received.win,prev.pending.win);later++;}
   }else if(act.spend&&t.delay>0)A.equal(act.received,null);
   else if(act.spend)A.deepEqual(act.received,{cue:t.o.cue,win:t.win});
  }
  A.ok(later>0);
 }
 console.log("LIFE180: matched immediate arms, escrow and deferred labels, no overlapping investment, exact conservation");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=Object.keys(levels).flatMap(stress=>Object.keys(profiles).flatMap(regime=>delayModes.flatMap(mode=>seeds.map(s=>simulate(s,regime,stress,mode)))));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"world-ledgers.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summary(rows)));
}else throw Error("test | run OUT");
