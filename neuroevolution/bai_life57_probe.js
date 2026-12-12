"use strict";
// LIFE57: active verification factorial. See docs/BAI_LIFE57_PROTOCOL.md.
const SEEDS=Array.from({length:32},(_,i)=>43400+i);
const ARMS=["static","fixed_decay","selective_age","discounted_ucb","predictive","frozen","predictive_independent","frozen_independent","predictive_probe","frozen_probe"];
const SCENARIOS=["stable",...["recurring","novel"].flatMap(p=>[180,90].flatMap(d=>["strong","subtle"].map(c=>p+"_"+d+"_"+c)))];
function rng(seed){let x=seed>>>0;return ()=>{x=(x+0x6D2B79F5)>>>0;let z=x;z=Math.imul(z^(z>>>15),z|1);z^=z+Math.imul(z^(z>>>7),z|61);return ((z^(z>>>14))>>>0)/4294967296;};}
function world(seed){
  const r=rng(seed*7919+191);
  const patches=[0,1,2,3];
  for(let i=3;i>0;i--){const j=Math.floor(r()*(i+1));[patches[i],patches[j]]=[patches[j],patches[i]];}
  return {patches,start:Math.floor(r()*4),draws:Array.from({length:720},()=>({food:Array.from({length:4},()=>r()),explore:r(),pick:r(),tie:r(),sham:Math.floor(r()*4)}))};
}
function trial(seed,scenario,arm,W){
  const [A,B,C,D]=W.patches;
  const stable=scenario==="stable", [pattern,duration,contrast]=stable?["stable","180","strong"]:scenario.split("_");
  const period=Number(duration), lengths=Array(720/period).fill(period);
  const sequence=lengths.map((_,i)=>stable?A:pattern==="recurring"?[A,B][i%2]:[A,B,C,D][i%4]);
  const starts=lengths.map((_,i)=>lengths.slice(0,i).reduce((a,b)=>a+b,0));
  const high=contrast==="subtle"?.60:.75, low=contrast==="subtle"?.35:.20;
  let patch=W.start,last=null;
  const memory=Array.from({length:4},()=>({n:0,s:0,t:0,cp:0,cm:0,lastReset:0,nf:0,sf:0,g:0,window:[]}));
  const fresh=()=>({food:0,cost:0,optimal:0,moves:0,steps:0,samples:[0,0,0,0]});
  const total=fresh(),phases=lengths.map(fresh),early=lengths.map(fresh),resets=[],firstVisit=lengths.slice();
  const pred=arm.startsWith("predictive"), frozen=arm.startsWith("frozen"), dual=pred||frozen, independent=arm.endsWith("_independent")||arm.endsWith("_probe"), probe=arm.endsWith("_probe");let probes=0;let gateSum=0,disagreementSum=0,gateActive=0,selectedFastN=0;
  function traces(k,t){const m=memory[k],f=2**(-(t-m.t)/20),nf=m.nf*f,sf=m.sf*f;const slow=(m.s+1)/(m.n+2),fast=(sf+1)/(nf+2);const w=pred?1/(1+Math.exp(-(Math.log(.25)+4*m.g))):frozen?.2:nf<3?0:Math.min(1,m.g/.15);return {nf,sf,slow,fast,w};}
  function count(k,t){const m=memory[k],f=(arm==="fixed_decay"||arm==="discounted_ucb")?2**(-(t-m.t)/20):1;return [m.n*f,m.s*f];}
  function add(row,food,cost,opt,moved,dest){row.food+=food;row.cost+=cost;row.optimal+=opt;row.moves+=moved;row.steps++;row.samples[dest]++;}
  for(let t=0;t<720;t++){
    const d=W.draws[t],phase=starts.filter(x=>x<=t).length-1,best=sequence[phase];
    const choices=[patch,(patch+3)%4,(patch+1)%4];
    const cost=k=>k===patch?1:1.25;
    const randomChoice=choices[Math.floor(d.pick*3)];
    let dest; const stale=choices.slice(1).filter(k=>t-memory[k].t>=40); const shouldProbe=probe&&stale.length>0&&memory[patch].n>=8&&memory[patch].cm>1.5;
    if(arm==="random"||(arm!=="oracle_path"&&d.explore<.1))dest=randomChoice;
    else if(shouldProbe){const oldest=Math.min(...stale.map(k=>memory[k].t)), ties=stale.filter(k=>memory[k].t===oldest);dest=ties[Math.floor(d.tie*ties.length)];probes++;}
    else if(arm==="reactive")dest=last===null?randomChoice:last?patch:choices[1+Math.floor(d.pick*2)];
    else if(arm==="oracle_path"){const dist=k=>Math.min((best-k+4)%4,(k-best+4)%4);const min=Math.min(...choices.map(dist));const ties=choices.filter(k=>dist(k)===min);dest=ties[Math.floor(d.tie*ties.length)];}
    else{
      const scores=choices.map(k=>{
        const [n,s]=count(k,t);
        if(dual){const {nf,slow,fast,w}=traces(k,t);const ne=(1-w)*n+w*nf;const age=arm==="dual_no_age"?1:2**(-(t-memory[k].t)/20);return ((1-w)*slow+w*fast+.4/Math.sqrt(1+(independent?nf:ne*age)))/cost(k);}
        let bonus=.4/Math.sqrt(n+1);
        if(arm==="age_bonus"||arm==="selective_age"||arm==="adaptive_window")bonus=.4/Math.sqrt(1+n*2**(-(t-memory[k].t)/20));
        if(arm==="discounted_ucb"){const totalN=memory.reduce((acc,_,j)=>acc+count(j,t)[0],0);bonus=.25*Math.sqrt(2*Math.log(1+totalN)/(n+1));}
        return ((s+1)/(n+2)+bonus)/cost(k);
      });
      const top=Math.max(...scores),ties=choices.filter((_,i)=>Math.abs(scores[i]-top)<1e-12);
      dest=ties[Math.floor(d.tie*ties.length)];
    }
    const moved=Number(dest!==patch),c=cost(dest),food=Number(d.food[dest]<(dest===best?high:low));
    if(arm!=="oracle_path"){
      const k=arm==="sham"?d.sham:dest;let [n,s]=count(k,t);let {cp,cm,lastReset}=memory[k];
      if(arm==="selective"||arm==="selective_age"||arm==="cusum_reset"){
        const p=(s+1)/(n+2);cp=Math.max(0,cp+food-p-.12);cm=Math.max(0,cm+p-food-.12);
        if(n>=8&&Math.max(cp,cm)>2.5){resets.push({t,patch:k,phase,delay:t-starts[phase],positive:cp>cm,preN:n});const f=arm==="cusum_reset"?0:.15;n*=f;s*=f;cp=cm=0;lastReset=t;}
      }
      let nf=0,sf=0,g=0;
      if(dual){const q=traces(k,t);nf=q.nf+1;sf=q.sf+food;const z=Math.max(0,Math.abs(q.fast-q.slow)-.08);g=pred?Math.max(-4,Math.min(4,.9*memory[k].g+Math.log(food?q.fast:1-q.fast)-Math.log(food?q.slow:1-q.slow))):.8*memory[k].g+.2*z;gateSum+=q.w;disagreementSum+=Math.abs(q.fast-q.slow);gateActive+=Number(q.w>0);selectedFastN+=q.nf;if(probe)cm=Math.max(0,.9*cm+(1-q.w)*q.slow+q.w*q.fast-food-.05);}
      let window=memory[k].window;
      if(arm==="adaptive_window"){
        window=[...window,food].slice(-128);
        if(window.length>=16){
          const a=Math.floor(window.length/2), b=window.length-a;
          const old=window.slice(0,a).reduce((x,y)=>x+y,0)/a, recent=window.slice(a).reduce((x,y)=>x+y,0)/b;
          if(Math.abs(old-recent)>Math.sqrt(Math.log(40)/2*(1/a+1/b))){window=window.slice(a);resets.push({t,patch:k,phase});}
        }
        n=window.length-1;s=window.reduce((x,y)=>x+y,0)-food;
      }
      memory[k]={n:n+1,s:s+food,t,cp,cm,lastReset,nf,sf,g,window};
    }
    if(dest===best)firstVisit[phase]=Math.min(firstVisit[phase],t-starts[phase]);
    add(total,food,c,Number(dest===best),moved,dest);
    add(phases[phase],food,c,Number(dest===best),moved,dest);
    if(t-starts[phase]<30)add(early[phase],food,c,Number(dest===best),moved,dest);
    patch=dest;last=food;
  }
  if(total.steps!==720||total.food>720||total.cost!==720+.25*total.moves||total.samples.reduce((a,b)=>a+b,0)!==720)throw Error("ledger");
  return {probes,seed,scenario,arm,sequence,lengths,start:W.start,total,phases,early,resets,firstVisit,meanGate:gateSum/720,meanDisagreement:disagreementSum/720,gateActive:gateActive/720,meanFastN:selectedFastN/720};
}

function life57(lo=43400,hi=43432){
  const rows=[];
  for(const seed of SEEDS.filter(s=>s>=lo&&s<hi)){
    const W=world(seed);
    for(const scenario of SCENARIOS)for(const arm of ARMS){
      const r=trial(seed,scenario,arm,W);
      const e=r.early.slice(1).reduce((a,b)=>({food:a.food+b.food,cost:a.cost+b.cost}),{food:0,cost:0});
      rows.push({seed,scenario,arm,food:r.total.food,cost:r.total.cost,moves:r.total.moves,optimal:r.total.optimal,earlyFood:e.food,earlyCost:e.cost,meanGate:r.meanGate,resets:r.resets.length,samples:r.total.samples,probes:r.probes,firstVisit:r.firstVisit.slice(1),phaseEff:r.phases.map(p=>p.food/p.cost)});
    }
  }
  return rows;
}
function aggregate57(rows){
  if(rows.length!==2880||new Set(rows.map(r=>r.seed+"/"+r.scenario+"/"+r.arm)).size!==2880)throw Error("coverage");
  const M=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
  const lookup=new Map(rows.map(r=>[r.seed+"/"+r.scenario+"/"+r.arm,r]));
  const eff=r=>r.food/r.cost, early=r=>r.earlyFood/r.earlyCost;
  const changes=SCENARIOS.slice(1), means={};
  for(const sc of [...SCENARIOS,"changing"]){means[sc]={};for(const arm of ARMS){
    const rr=rows.filter(r=>(sc==="changing"?r.scenario!=="stable":r.scenario===sc)&&r.arm===arm);
    means[sc][arm]={eff:M(rr.map(eff)),early:M(rr.map(early)),gate:M(rr.map(r=>r.meanGate)),cost:M(rr.map(r=>r.cost)),moves:M(rr.map(r=>r.moves)),resets:M(rr.map(r=>r.resets)),probes:M(rr.map(r=>r.probes)),firstVisit:M(rr.map(r=>M(r.firstVisit)))};
  }}
  function contrast(scenarios,b,metric=eff,a="predictive_probe"){
    const ds=SEEDS.map(seed=>M(scenarios.map(sc=>metric(lookup.get(seed+"/"+sc+"/"+a))-metric(lookup.get(seed+"/"+sc+"/"+b)))));
    const m=M(ds), se=Math.sqrt(ds.reduce((s,d)=>s+(d-m)**2,0)/31/32);
    return {mean:m,ci:[m-2.040*se,m+2.040*se],differences:ds};
  }
  const specs=[["stable/static",["stable"],"static",-.025,eff],["stable/fixed_decay",["stable"],"fixed_decay",0,eff],["changing/fixed_decay",changes,"fixed_decay",-.025,eff],["changing/discounted_ucb",changes,"discounted_ucb",-.025,eff],["changing/predictive_independent",changes,"predictive_independent",0,eff],["changing/frozen_probe",changes,"frozen_probe",0,eff],["early/predictive",changes,"predictive",0,early],["early/fixed_decay",changes,"fixed_decay",-.025,early]];
  const contrasts=Object.fromEntries(specs.map(([k,sc,b,margin,metric])=>[k,{...contrast(sc,b,metric),margin}]));
  const gates=Object.fromEntries(Object.entries(contrasts).map(([k,v])=>[k,v.ci[0]>v.margin]));
  const factorial={};
  for(const [a,b] of [["predictive_probe","predictive_independent"],["frozen_probe","frozen_independent"],["predictive_independent","frozen_independent"],["predictive_probe","frozen_probe"],["predictive_independent","predictive"],["frozen_independent","frozen"]])factorial[a+"/"+b]={total:contrast(changes,b,eff,a),early:contrast(changes,b,early,a)};
  return {means,contrasts,factorial,gates,promote:Object.values(gates).every(Boolean),trials:rows.length,decisions:rows.length*720,scope:"four-patch ring; no F65; no continuous physics"};
}
if(typeof require!=="undefined"&&require.main===module){const rows=life57();console.log(JSON.stringify({rows,...aggregate57(rows)}));}
