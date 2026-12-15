"use strict";
const A=require("node:assert/strict"),crypto=require("node:crypto"),fs=require("node:fs"),path=require("node:path");
const profiles={forwardReverse:[[.45,.85],[.85,.45]],reverseForward:[[.85,.45],[.45,.85]],stable:[[.45,.85],[.45,.85]],null:[[.5,.5],[.5,.5]]};
const PIVOT=128, DECAY=.98;
const arms=["adaptive","fixed","neutral","risk","safe","oracle"];
const costs=[30,45,55,70], T=1.998341, N=256, seeds=Array.from({length:64},(_,i)=>208000+i);
const windows={early:[0,64],after:[128,192],recovered:[192,256],all:[0,256]};
const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
const sum=a=>a.reduce((x,y)=>x+y,0);
function tape(seed,tag,i){
 const b=crypto.createHash("sha256").update("life178/"+tag+"/"+seed+"/"+i).digest();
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
const exploration=["mandatory20","uniform8","gated20","none"];
function forcedOpportunity(mode,o,before,env){
 if(mode==="mandatory20")return o.probe<.20;
 if(mode==="uniform8")return o.probe<.08;
 if(mode==="gated20")return o.probe<.20&&o.price<=45&&before-o.price>=Math.ceil(env.cap/2);
 if(mode==="none")return false;
 throw Error("unknown mode");
}
function simulate(seed,regime,stress,mode,audit=false){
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
   risk:risk-.60*Math.sqrt(risk*(1-risk)/(riskMass+1)),safe:0,oracle:q[o.cue]};
  const actions={};
  if(audit)trace.push({i,o,income,win,actions,before:structuredClone(ledger),models:structuredClone(states)});
  for(const a of arms){
   const z=ledger[a];if(!z.alive)continue;
   const before=z.reserve+income-env.upkeep;
   const force=active.includes(a)&&forcedOpportunity(mode,o,before,env);
   const prefer=a!=="safe"&&100*pred[a]>o.price;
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
 return {seed,regime,stress,mode,hash:hash.digest("hex"),ledger,...(audit?{trace}:{})};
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
 A.equal(rows.length,2048);
 const groups={}, contrast=(a,b,f)=>ci(a.map((x,j)=>{A.equal(x.seed,b[j].seed);return f(x)-f(b[j]);}));
 const changes=["forwardReverse","reverseForward"], primary={};
 for(const stress in levels){
  groups[stress]={};
  for(const regime in profiles){
   const panels=Object.fromEntries(exploration.map(mode=>[mode,rows.filter(r=>r.regime===regime&&r.stress===stress&&r.mode===mode)]));
   for(const p of Object.values(panels))A.deepEqual(p.map(x=>x.seed),seeds);
   for(let j=0;j<seeds.length;j++)A.ok(exploration.every(m=>panels[m][j].hash===panels.none[j].hash));
   const get=(mode,a,k)=>panels[mode].map(x=>+x.ledger[a][k]);
   const report=Object.fromEntries(exploration.map(m=>[m,Object.fromEntries(arms.map(a=>[a,{alive:avg(get(m,a,"alive")),reserve:avg(get(m,a,"reserve")),extraInvest:avg(get(m,a,"extraInvest")),forcedNet:avg(get(m,a,"forcedNet")),observed0:avg(panels[m].map(x=>x.ledger[a].observedCue[0])),observed1:avg(panels[m].map(x=>x.ledger[a].observedCue[1]))}]))]));
   const g=panels.gated20,m=panels.mandatory20,u=panels.uniform8,n=panels.none;
   const pair=(x,y,k)=>contrast(g,x,r=>+r.ledger[y][k]);
   const diff={safeVsMandatory:pair(m,"adaptive","alive"),safeVsUniform:pair(u,"adaptive","alive"),safeVsNone:pair(n,"adaptive","alive"),
    reserveVsMandatory:pair(m,"adaptive","reserve"),adaptiveVsNeutral:ci(g.map(x=>+(x.ledger.adaptive.alive)-+(x.ledger.neutral.alive))),
    adaptiveVsRisk:ci(g.map(x=>+(x.ledger.adaptive.alive)-+(x.ledger.risk.alive)))};
   groups[stress][regime]={report,diff};
   if(stress==="regular")primary[regime]={g,m,u,n};
  }
 }
 const pooled=ci(seeds.map((_,j)=>avg(changes.map(r=>+primary[r].g[j].ledger.adaptive.alive-+primary[r].m[j].ledger.adaptive.alive))));
 const saved=groups.regular;
 const gates={
  survivalVsMandatory:pooled.lo>0,
  directionalSafety:changes.every(r=>saved[r].diff.safeVsMandatory.lo>-.05),
  cheaperUniformNI:changes.every(r=>saved[r].diff.safeVsUniform.lo>-.05),
  noExplorationNI:changes.every(r=>saved[r].diff.safeVsNone.lo>-.05),
  matchedLearningNI:changes.every(r=>saved[r].diff.adaptiveVsNeutral.lo>-.05&&saved[r].diff.adaptiveVsRisk.lo>-.05),
  stableSafety:saved.stable.diff.safeVsMandatory.lo>-.05,
  retainsProbes:changes.every(r=>saved[r].report.gated20.adaptive.extraInvest>=1&&saved[r].report.gated20.adaptive.observed0>=5&&saved[r].report.gated20.adaptive.observed1>=5),
  ledger:rows.every(accounting)
 };
 return {stage:178,worlds:rows.length,scheduledOpportunities:rows.length*N,gates,passed:Object.values(gates).every(Boolean),promotion:false,groups,pooled};
}
if(process.argv[2]==="test"){
 let extra=0;
 for(const mode of exploration){
  const r=simulate(208900,"forwardReverse","regular",mode,true);A.ok(accounting(r));
  for(let i=0;i<r.trace.length;i++){
   const t=r.trace[i];
   for(const a of active){
    const pre=t.before[a],act=t.actions[a];if(!act)continue;
    A.equal(act.force,forcedOpportunity(mode,t.o,pre.reserve+t.income-levels.regular.upkeep,levels.regular));
    if(mode==="gated20"&&act.force){A.ok(t.o.price<=45);A.ok(pre.reserve+t.income-levels.regular.upkeep-t.o.price>=160);}
    if(act.force&&act.spend&&!act.prefer)extra++;
    if(mode==="none")A.equal(act.force,false);
    A.equal(act.received,act.spend?t.win:null);
   }
  }
 }
 A.ok(extra>0);
 console.log("LIFE178: gate uses only available information; exploration and per-cue observations reconcile");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=Object.keys(levels).flatMap(stress=>Object.keys(profiles).flatMap(regime=>exploration.flatMap(mode=>seeds.map(s=>simulate(s,regime,stress,mode)))));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"world-ledgers.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summary(rows)));
}else throw Error("test | run OUT");
