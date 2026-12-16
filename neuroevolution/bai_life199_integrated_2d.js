'use strict';
const fs=require('node:fs'),A=require('node:assert/strict');
const S=720,W=180,H=450,cap=58,meal=12,rad=.6,eps=1e-8,grid=[14,20,26,32,38,44,50,56];
const layouts={ridge:[[-8,-2],[3,-7],[6,9]],bent:[[-6,-7],[7,-3],[-1,10]]};
const modes=['mixed','shift','null'];
const arms=['integrated','direct','withoutReserve','withoutCue','withoutMemory','oldest','oracle'];
const seeds=Array.from({length:48},(_,i)=>239000+i);
const avg=x=>x.reduce((s,n)=>s+n,0)/x.length, distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
const eta=(a,b)=>Math.max(1,Math.ceil(distance(a,b)-rad-eps));
function mix(n){n|=0;n=Math.imul(n^(n>>>16),0x21f0aaad);n=Math.imul(n^(n>>>15),0x735a2d97);return (n^(n>>>15))>>>0;}
const rnd=(s,t,i)=>mix(s*10007+t*733+i*23)/4294967296;
const price=t=>t>=W+28&&t<W+150||t>=H+18&&t<H+110?.65:.30;
function world(seed,mode,t,site){
 if(mode==='null')return 32;
 const p=[14+6*(mix(seed)%2),26+6*(mix(seed+5)%2),44+6*(mix(seed+9)%2)];
 return p[(site+seed%3+(mode==='shift'&&t>=H?1:0))%3];
}
// Binary, imperfect proximity cue for stock available now. Temporal forecasts use only past visits.
function observe(seed,t,i,age,mode){
 const informative=mode!=='null',ready=age>=world(seed,mode,t,i);
 return rnd(seed,t,i)<(informative?(ready?.82:.18):.5);
}
function posterior(prior,cue){
 if(cue===null)return prior;
 const a=cue?.82:.18,b=1-a;
 return a*prior/(a*prior+b*(1-prior));
}
function simulate(seed,layout,mode,arm,mirror=1){
 const sites=layouts[layout].map(([x,y])=>[x*mirror,y]),ticks=[-100,-100,-100],last=[-100,-100,-100],visits=[0,0,0];
 const weights=sites.map(()=>grid.map(()=>1));
 let t=0,pos=[0,0],energy=44,food=0,spend=0,loss=0,steps=0,maxStep=0,empty=0,target=-1,warm=null,planned=0,decisions=0,nodes=0,low=0,cues=0;
 const known=i=>ticks[i]>=0;
 const arrived=(i,at)=>at-ticks[i]>=world(seed,mode,at,i);
 function forecast(i,at,cue){
  if(!known(i))return 1;
  if(arm==='oracle')return +arrived(i,at);
  const age=at-ticks[i];
  const w=arm==='withoutMemory'?grid.map(()=>1):weights[i];
  const p=w.reduce((s,x,j)=>s+(grid[j]<=age?x:0),0)/w.reduce((s,x)=>s+x,0);
  // A positive current cue implies current readiness; a negative cue does not exclude subsequent maturation.
  if(cue===null)return p;
  const now=t-ticks[i],pNow=w.reduce((s,x,j)=>s+(grid[j]<=now?x:0),0)/w.reduce((s,x)=>s+x,0);
  const inferred=posterior(pNow,cue);
  return inferred+(1-inferred)*Math.max(0,p-pNow)/Math.max(eps,1-pNow);
 }
 while(t<S&&energy>0){
  if(t===W)warm={t,energy,food,spend,loss,target,pos:[Math.abs(pos[0]),pos[1]],ticks:ticks.slice(),last:last.slice(),weights:weights.map(x=>x.slice())};
  const scout=t<W;
  const cost=price(t),basal=.23;
  if(target<0){
   if(scout)target=visits.reduce((b,n,i)=>n<visits[b]?i:b,0);
   else{
    decisions++;
    let best=-Infinity;
    const reserve=arm!=='withoutReserve', memoryAware=arm!=='oldest';
    const options=sites.map((xy,i)=>({xy,i,tt:eta(pos,xy)})).filter(o=>distance(pos,o.xy)>rad+eps);
    const plan=(arm==='integrated'||arm==='withoutReserve'||arm==='withoutCue'||arm==='withoutMemory'||arm==='oracle')&&(!reserve||energy>=2*cost*14+12);
    if(plan)planned++;
    for(const o of options){
     let score;
     if(!memoryAware)score=t-last[o.i];
     else{
      const cue=(arm!=='withoutCue'&&distance(pos,o.xy)<=17)?observe(seed,t,o.i,t-ticks[o.i],mode):null;
      if(cue!==null)cues++;
      const p=forecast(o.i,t+o.tt,cue),c=(basal+cost)*o.tt;
      const after=energy-c;
      const reward=reserve?Math.max(0,Math.min(meal,cap-after)):meal;
      const risk=reserve?(.12*Math.max(0,18-after)*(1-p)+(after<=0?100:0)):0;
      const gain=reward*p-c-risk;
      score=gain/(o.tt+1);nodes++;
      if(plan){
       let next=-Infinity;
       for(const b of sites.map((xy,i)=>({xy,i})).filter(b=>b.i!==o.i)){
        const dt=eta(o.xy,b.xy),p2=forecast(b.i,t+o.tt+dt,null),c2=(basal+cost)*dt;
        const after2=after+p*reward-c2;
        const reward2=reserve?Math.max(0,Math.min(meal,cap-after2)):meal;
        const risk2=reserve?.12*Math.max(0,18-after2)*(1-p2):0;
        next=Math.max(next,(gain+.85*(reward2*p2-c2-risk2))/(o.tt+1+.85*(dt+1)));nodes++;
       }
       score=next;
      }
     }
     if(score>best+eps){best=score;target=o.i;}
    }
    A.ok(target>=0);
   }
  }
  const d=distance(pos,sites[target]),step=Math.min(1,Math.max(0,d-rad));
  if(step>0)pos=pos.map((x,j)=>x+(sites[target][j]-x)*step/d);
  maxStep=Math.max(maxStep,step);steps+=step;
  const debit=basal+cost*step;spend+=debit;energy-=debit;t++;
  if(!scout && energy<12)low++;
  if(energy<=0)break;
  if(distance(pos,sites[target])<=rad+eps){
   const i=target,age=t-ticks[i],ready=arrived(i,t);
   if(known(i)){
    for(let j=0;j<grid.length;j++)weights[i][j]=(weights[i][j]**.92)*((age>=grid[j])===ready?1:.42);
    const a=weights[i].reduce((s,n)=>s+n,0);for(let j=0;j<grid.length;j++)weights[i][j]/=a;
   }
   if(ready){ticks[i]=t;food++;energy+=meal;loss+=Math.max(0,energy-cap);energy=Math.min(energy,cap);}
   else empty++;
   visits[i]++;last[i]=t;target=-1;
  }
 }
 if(t<S)low+=S-Math.max(t,W);
 const net=(meal*(food-(warm?.food??0))-(spend-(warm?.spend??0)))/(S-W);
 return {seed,layout,mode,arm,t,energy,food,spend,loss,steps,maxStep,empty,warm,planned,decisions,nodes,low,cues,net,alive:t===S&&energy>0};
}
function paired(x){const m=avg(x),sd=Math.sqrt(x.reduce((s,n)=>s+(n-m)**2,0)/(x.length-1)),h=2.011741*sd/Math.sqrt(x.length);return {mean:m,lo:m-h,hi:m+h};}
function summary(rows){
 const ls=Object.keys(layouts),idx=new Map(rows.map(r=>[[r.seed,r.layout,r.mode,r.arm].join('/'),r]));
 A.equal(rows.length,2016);A.equal(idx.size,2016);
 const get=(s,l,m,a)=>{const r=idx.get([s,l,m,a].join('/'));A.ok(r);return r;};
 const cmp=(ms,b,key='net')=>paired(seeds.map(s=>avg(ls.flatMap(l=>ms.map(m=>get(s,l,m,'integrated')[key]-get(s,l,m,b)[key])))));
 const both=['mixed','shift'];
 const effects=Object.fromEntries(['direct','withoutReserve','withoutCue','withoutMemory','oldest'].map(a=>[a,cmp(both,a)]));
 const nullOldest=cmp(['null'],'oldest'),reserveLow=cmp(both,'withoutReserve','low');
 const groups=Object.fromEntries(ls.flatMap(l=>modes.map(m=>[l+'/'+m,Object.fromEntries(arms.map(a=>{
    const z=seeds.map(s=>get(s,l,m,a));return[a,{alive:z.filter(r=>r.alive).length,net:avg(z.map(r=>r.net)),low:avg(z.map(r=>r.low)),nodes:avg(z.map(r=>r.nodes)),planned:avg(z.map(r=>r.planned))}];
 }))])));
 const gates={
  ledger:rows.every(r=>Math.abs(44+meal*r.food-r.spend-r.loss-r.energy)<1e-7&&r.maxStep<=1+eps),
  common:rows.every(r=>r.warm&&JSON.stringify(r.warm)===JSON.stringify(get(r.seed,r.layout,r.mode,'oldest').warm)),
  viability:Object.values(groups).every(g=>g.integrated.alive>=42&&g.oracle.alive>=42),
  beatsDirect:effects.direct.lo>0,beatsOldest:effects.oldest.lo>0,
  cueContribution:effects.withoutCue.lo>0,memoryContribution:effects.withoutMemory.lo>0,
  reserveSafety:reserveLow.hi<0 && effects.withoutReserve.lo>-.05,
  nullNI:nullOldest.lo>-.05
 };
 return {stage:199,records:rows.length,groups,effects,nullOldest,reserveLow,gates,promotion:false};
}
if(process.argv[2]==='test'){
 A.equal(eta([0,0],[3,4]),5);
 A.ok(posterior(.5,true)>.5&&posterior(.5,false)<.5);
 A.ok(price(W)<price(W+30));
 A.notEqual(world(239900,'shift',H-1,0),world(239900,'shift',H,0));
 for(const l of Object.keys(layouts))for(const m of modes){
  const rs=arms.map(a=>simulate(239900,l,m,a));for(const r of rs){A.deepEqual(r.warm,rs[0].warm);A.deepEqual(r,simulate(239900,l,m,r.arm,-1));A.ok(Math.abs(44+meal*r.food-r.spend-r.loss-r.energy)<1e-7);}
  A.equal(rs.find(r=>r.arm==='withoutCue').cues,0);A.equal(rs.find(r=>r.arm==='direct').planned,0);
  A.ok(rs.find(r=>r.arm==='integrated').cues>0);
 }
 console.log('LIFE199: common warm-up, exact mirror, cue/price, travel and ablation fixtures passed');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(s=>Object.keys(layouts).flatMap(l=>modes.flatMap(m=>arms.map(a=>simulate(s,l,m,a)))));
 const p=process.argv[3]||'life199-output';fs.mkdirSync(p,{recursive:true});
 fs.writeFileSync(p+'/world-ledgers.json',JSON.stringify(rows));fs.writeFileSync(p+'/summary.json',JSON.stringify(summary(rows)));
}
