"use strict";
// LIFE52: discrete four-patch choice; independent paired worlds.
const SEEDS=Array.from({length:32},(_,i)=>42700+i);
const ARMS=["random","reactive","static","decayed","sham","oracle"];
const SCENARIOS=["stable","recurring","novel"];
function rng(seed){let x=seed>>>0;return ()=>{x=(x+0x6D2B79F5)>>>0;let z=x;z=Math.imul(z^(z>>>15),z|1);z^=z+Math.imul(z^(z>>>7),z|61);return ((z^(z>>>14))>>>0)/4294967296;};}
function world(seed){
  const r=rng(seed*7919+191);
  const patches=[0,1,2,3];
  for(let i=3;i>0;i--){const j=Math.floor(r()*(i+1));[patches[i],patches[j]]=[patches[j],patches[i]];}
  return {patches,start:Math.floor(r()*4),draws:Array.from({length:480},()=>({food:Array.from({length:4},()=>r()),explore:r(),pick:r(),tie:r(),sham:Math.floor(r()*4)}))};
}
function trial(seed,scenario,arm,W){
  const [A,B,C,D]=W.patches;
  const sequence=scenario==="stable"?[A,A,A,A]:scenario==="recurring"?[A,B,A,C]:[A,B,C,D];
  let patch=W.start,last=null;
  const memory=Array.from({length:4},()=>({n:0,s:0,t:0}));
  const fresh=()=>({food:0,cost:0,optimal:0,moves:0,steps:0,samples:[0,0,0,0]});
  const total=fresh(),phases=Array.from({length:4},fresh),early=Array.from({length:4},fresh);
  function count(k,t){const m=memory[k],f=(arm==="decayed"||arm==="sham")?2**(-(t-m.t)/20):1;return [m.n*f,m.s*f];}
  function add(row,food,cost,opt,moved,dest){row.food+=food;row.cost+=cost;row.optimal+=opt;row.moves+=moved;row.steps++;row.samples[dest]++;}
  for(let t=0;t<480;t++){
    const d=W.draws[t],phase=Math.floor(t/120),best=sequence[phase];
    const choices=[patch,(patch+3)%4,(patch+1)%4];
    const cost=k=>k===patch?1:1.25;
    const randomChoice=choices[Math.floor(d.pick*3)];
    let dest;
    if(arm==="random"||(arm!=="oracle"&&d.explore<.1))dest=randomChoice;
    else if(arm==="reactive")dest=last===null?randomChoice:last?patch:choices[1+Math.floor(d.pick*2)];
    else{
      const scores=choices.map(k=>{
        if(arm==="oracle")return (k===best?.75:.2)/cost(k);
        const [n,s]=count(k,t);
        return ((s+1)/(n+2)+.4/Math.sqrt(n+1))/cost(k);
      });
      const top=Math.max(...scores),ties=choices.filter((_,i)=>Math.abs(scores[i]-top)<1e-12);
      dest=ties[Math.floor(d.tie*ties.length)];
    }
    const moved=Number(dest!==patch),c=cost(dest),food=Number(d.food[dest]<(dest===best?.75:.2));
    if(["static","decayed","sham"].includes(arm)){
      const k=arm==="sham"?d.sham:dest,[n,s]=count(k,t);
      memory[k]={n:n+1,s:s+food,t};
    }
    add(total,food,c,Number(dest===best),moved,dest);
    add(phases[phase],food,c,Number(dest===best),moved,dest);
    if(t%120<30)add(early[phase],food,c,Number(dest===best),moved,dest);
    patch=dest;last=food;
  }
  if(total.steps!==480||total.food>480||total.cost!==480+.25*total.moves||total.samples.reduce((a,b)=>a+b,0)!==480)throw Error("ledger");
  return {seed,scenario,arm,sequence,start:W.start,total,phases,early};
}
function life52(lo=42700,hi=42732){
  const rows=[];
  for(const seed of SEEDS.filter(s=>s>=lo&&s<hi)){const W=world(seed);for(const scenario of SCENARIOS)for(const arm of ARMS)rows.push(trial(seed,scenario,arm,W));}
  return rows;
}
function aggregate52(rows){
  if(rows.length!==576||new Set(rows.map(r=>r.seed+"/"+r.scenario+"/"+r.arm)).size!==576)throw Error("row coverage");
  const M=(xs)=>xs.reduce((a,b)=>a+b,0)/xs.length;
  const lookup=new Map(rows.map(r=>[r.seed+"/"+r.scenario+"/"+r.arm,r]));
  const eff=r=>r.total.food/r.total.cost;
  const earlyEff=r=>r.early.slice(1).reduce((a,b)=>a+b.food,0)/r.early.slice(1).reduce((a,b)=>a+b.cost,0);
  const means={};
  for(const sc of SCENARIOS){means[sc]={};for(const arm of ARMS){
    const rr=rows.filter(r=>r.scenario===sc&&r.arm===arm);
    means[sc][arm]={food:M(rr.map(r=>r.total.food)),cost:M(rr.map(r=>r.total.cost)),efficiency:M(rr.map(eff)),optimal:M(rr.map(r=>r.total.optimal/480)),moves:M(rr.map(r=>r.total.moves)),early_efficiency:M(rr.map(earlyEff)),early_optimal:M(rr.map(r=>r.early.slice(1).reduce((a,b)=>a+b.optimal,0)/90)),phase_efficiency:[0,1,2,3].map(i=>M(rr.map(r=>r.phases[i].food/r.phases[i].cost)))};
  }}
  function contrast(scenarios,b,metric){
    const ds=SEEDS.map(seed=>M(scenarios.map(sc=>metric(lookup.get(seed+"/"+sc+"/decayed"))-metric(lookup.get(seed+"/"+sc+"/"+b)))));
    const m=M(ds),se=Math.sqrt(ds.reduce((s,d)=>s+(d-m)**2,0)/31/32);
    return {mean:m,ci:[m-2.040*se,m+2.040*se],differences:ds};
  }
  const changes=["recurring","novel"];
  const contrasts={};
  for(const b of ["static","reactive","sham"])contrasts["changing/"+b]=contrast(changes,b,eff);
  contrasts["early/static"]=contrast(changes,"static",earlyEff);
  for(const b of ["static","reactive"])contrasts["stable/"+b]=contrast(["stable"],b,eff);
  const gates=Object.fromEntries(Object.entries(contrasts).map(([k,v])=>[k,v.ci[0]>(k.startsWith("stable/")?-.025:0)]));
  return {means,contrasts,gates,promote:Object.values(gates).every(Boolean),trials:rows.length,decisions:rows.reduce((s,r)=>s+r.total.steps,0)};
}
if(typeof require!=="undefined"&&require.main===module){const rows=life52();console.log(JSON.stringify({rows,...aggregate52(rows)}));}
