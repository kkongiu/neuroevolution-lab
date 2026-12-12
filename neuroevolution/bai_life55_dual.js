"use strict";
// LIFE55: discrete four-patch choice; independent paired worlds.
const SEEDS=Array.from({length:32},(_,i)=>42820+i);
const ARMS=["static","fixed_decay","selective_age","discounted_ucb","dual","dual_no_gate","dual_no_age","oracle_path"];
const SCENARIOS=["stable","recurring","novel","subtle"];
function rng(seed){let x=seed>>>0;return ()=>{x=(x+0x6D2B79F5)>>>0;let z=x;z=Math.imul(z^(z>>>15),z|1);z^=z+Math.imul(z^(z>>>7),z|61);return ((z^(z>>>14))>>>0)/4294967296;};}
function world(seed){
  const r=rng(seed*7919+191);
  const patches=[0,1,2,3];
  for(let i=3;i>0;i--){const j=Math.floor(r()*(i+1));[patches[i],patches[j]]=[patches[j],patches[i]];}
  return {patches,start:Math.floor(r()*4),draws:Array.from({length:720},()=>({food:Array.from({length:4},()=>r()),explore:r(),pick:r(),tie:r(),sham:Math.floor(r()*4)}))};
}
function trial(seed,scenario,arm,W){
  const [A,B,C,D]=W.patches;
  const sequence=scenario==="stable"?[A,A,A,A]:scenario==="recurring"?[A,B,A,C]:scenario==="subtle"?[A,B,C,A]:[A,B,C,D];
  const lengths=({stable:[180,180,180,180],recurring:[120,240,90,270],novel:[240,60,240,180],subtle:[150,210,120,240]})[scenario];
  const starts=lengths.map((_,i)=>lengths.slice(0,i).reduce((a,b)=>a+b,0));
  const high=scenario==="subtle"?.60:.75, low=scenario==="subtle"?.35:.20;
  let patch=W.start,last=null;
  const memory=Array.from({length:4},()=>({n:0,s:0,t:0,cp:0,cm:0,lastReset:0,nf:0,sf:0,g:0}));
  const fresh=()=>({food:0,cost:0,optimal:0,moves:0,steps:0,samples:[0,0,0,0]});
  const total=fresh(),phases=Array.from({length:4},fresh),early=Array.from({length:4},fresh),resets=[],firstVisit=lengths.slice();
  const dual=arm.startsWith("dual");let gateSum=0,disagreementSum=0,gateActive=0,selectedFastN=0;
  function traces(k,t){const m=memory[k],f=2**(-(t-m.t)/20),nf=m.nf*f,sf=m.sf*f;const slow=(m.s+1)/(m.n+2),fast=(sf+1)/(nf+2);const w=arm==="dual_no_gate"||nf<3?0:Math.min(1,m.g/.15);return {nf,sf,slow,fast,w};}
  function count(k,t){const m=memory[k],f=(arm==="fixed_decay"||arm==="discounted_ucb")?2**(-(t-m.t)/20):1;return [m.n*f,m.s*f];}
  function add(row,food,cost,opt,moved,dest){row.food+=food;row.cost+=cost;row.optimal+=opt;row.moves+=moved;row.steps++;row.samples[dest]++;}
  for(let t=0;t<720;t++){
    const d=W.draws[t],phase=starts.filter(x=>x<=t).length-1,best=sequence[phase];
    const choices=[patch,(patch+3)%4,(patch+1)%4];
    const cost=k=>k===patch?1:1.25;
    const randomChoice=choices[Math.floor(d.pick*3)];
    let dest;
    if(arm==="random"||(arm!=="oracle_path"&&d.explore<.1))dest=randomChoice;
    else if(arm==="reactive")dest=last===null?randomChoice:last?patch:choices[1+Math.floor(d.pick*2)];
    else if(arm==="oracle_path"){const dist=k=>Math.min((best-k+4)%4,(k-best+4)%4);const min=Math.min(...choices.map(dist));const ties=choices.filter(k=>dist(k)===min);dest=ties[Math.floor(d.tie*ties.length)];}
    else{
      const scores=choices.map(k=>{
        const [n,s]=count(k,t);
        if(dual){const {nf,slow,fast,w}=traces(k,t);const ne=(1-w)*n+w*nf;const age=arm==="dual_no_age"?1:2**(-(t-memory[k].t)/20);return ((1-w)*slow+w*fast+.4/Math.sqrt(1+ne*age))/cost(k);}
        let bonus=.4/Math.sqrt(n+1);
        if(arm==="age_bonus"||arm==="selective_age")bonus=.4/Math.sqrt(1+n*2**(-(t-memory[k].t)/20));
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
      if(dual){const q=traces(k,t);nf=q.nf+1;sf=q.sf+food;const z=Math.max(0,Math.abs(q.fast-q.slow)-.08);g=.8*memory[k].g+.2*z;gateSum+=q.w;disagreementSum+=Math.abs(q.fast-q.slow);gateActive+=Number(q.w>0);selectedFastN+=q.nf;}
      memory[k]={n:n+1,s:s+food,t,cp,cm,lastReset,nf,sf,g};
    }
    if(dest===best)firstVisit[phase]=Math.min(firstVisit[phase],t-starts[phase]);
    add(total,food,c,Number(dest===best),moved,dest);
    add(phases[phase],food,c,Number(dest===best),moved,dest);
    if(t-starts[phase]<30)add(early[phase],food,c,Number(dest===best),moved,dest);
    patch=dest;last=food;
  }
  if(total.steps!==720||total.food>720||total.cost!==720+.25*total.moves||total.samples.reduce((a,b)=>a+b,0)!==720)throw Error("ledger");
  return {seed,scenario,arm,sequence,lengths,start:W.start,total,phases,early,resets,firstVisit,meanGate:gateSum/720,meanDisagreement:disagreementSum/720,gateActive:gateActive/720,meanFastN:selectedFastN/720};
}
function life55(lo=42820,hi=42852){
  const rows=[];
  for(const seed of SEEDS.filter(s=>s>=lo&&s<hi)){const W=world(seed);for(const scenario of SCENARIOS)for(const arm of ARMS)rows.push(trial(seed,scenario,arm,W));}
  return rows;
}
function aggregate55(rows){
  if(rows.length!==1024||new Set(rows.map(r=>r.seed+"/"+r.scenario+"/"+r.arm)).size!==1024)throw Error("row coverage");
  const M=(xs)=>xs.reduce((a,b)=>a+b,0)/xs.length;
  const lookup=new Map(rows.map(r=>[r.seed+"/"+r.scenario+"/"+r.arm,r]));
  const eff=r=>r.total.food/r.total.cost;
  const earlyEff=r=>r.early.slice(1).reduce((a,b)=>a+b.food,0)/r.early.slice(1).reduce((a,b)=>a+b.cost,0);
  const means={};
  for(const sc of SCENARIOS){means[sc]={};for(const arm of ARMS){
    const rr=rows.filter(r=>r.scenario===sc&&r.arm===arm);
    means[sc][arm]={food:M(rr.map(r=>r.total.food)),cost:M(rr.map(r=>r.total.cost)),efficiency:M(rr.map(eff)),optimal:M(rr.map(r=>r.total.optimal/720)),moves:M(rr.map(r=>r.total.moves)),resets:M(rr.map(r=>r.resets.length)),meanGate:M(rr.map(r=>r.meanGate)),meanDisagreement:M(rr.map(r=>r.meanDisagreement)),gateActive:M(rr.map(r=>r.gateActive)),meanFastN:M(rr.map(r=>r.meanFastN)),first_visit_delay:M(rr.map(r=>M(r.firstVisit.slice(1)))),early_efficiency:M(rr.map(earlyEff)),early_optimal:M(rr.map(r=>r.early.slice(1).reduce((a,b)=>a+b.optimal,0)/90)),phase_efficiency:[0,1,2,3].map(i=>M(rr.map(r=>r.phases[i].food/r.phases[i].cost)))};
  }}
  function contrast(scenarios,b,metric,a="dual"){
    const ds=SEEDS.map(seed=>M(scenarios.map(sc=>metric(lookup.get(seed+"/"+sc+"/"+a))-metric(lookup.get(seed+"/"+sc+"/"+b)))));
    const m=M(ds),se=Math.sqrt(ds.reduce((s,d)=>s+(d-m)**2,0)/31/32);
    return {mean:m,ci:[m-2.040*se,m+2.040*se],differences:ds};
  }
  const changes=["recurring","novel","subtle"];
  const contrasts={};
  for(const b of ["fixed_decay","selective_age","discounted_ucb","dual_no_gate","dual_no_age"])contrasts["changing/"+b]=contrast(changes,b,eff);
  contrasts["early/static"]=contrast(changes,"static",earlyEff);
  for(const b of ["static","fixed_decay"])contrasts["stable/"+b]=contrast(["stable"],b,eff);
  const gates=Object.fromEntries(Object.entries(contrasts).map(([k,v])=>[k,v.ci[0]>(["stable/static","changing/fixed_decay","changing/selective_age","changing/discounted_ucb"].includes(k)?-.025:0)]));
  return {means,contrasts,gates,promote:Object.values(gates).every(Boolean),trials:rows.length,decisions:rows.reduce((s,r)=>s+r.total.steps,0)};
}
if(typeof require!=="undefined"&&require.main===module){const rows=life55();console.log(JSON.stringify({rows,...aggregate55(rows)}));}
