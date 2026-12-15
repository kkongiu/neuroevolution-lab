'use strict';
const fs=require('node:fs'),A=require('node:assert/strict');
const S=720,W=180,v=1,r=.6, meal=13,cap=75,base=.18,move=.27,eps=1e-8;
const layouts={triangle:[[-6,-3],[6,-3],[1,8]],asymmetric:[[-7,-1],[3,-5],[5,9]]};
const modes=['mixed','equal'],arms=['nearest','oldest','direct','plan','oracle'];
const seeds=Array.from({length:64},(_,i)=>238000+i),avg=x=>x.reduce((a,b)=>a+b,0)/x.length;
const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
const eta=(a,b)=>Math.max(1,Math.ceil((dist(a,b)-r-eps)/v));
const range=Array.from({length:61},(_,i)=>i+10);
function mix(n){n|=0;n=Math.imul(n^(n>>>16),0x21f0aaad);n=Math.imul(n^(n>>>15),0x735a2d97);return (n^(n>>>15))>>>0;}
function simulate(seed,layout,mode,arm,reflection=false){
 const sites=layouts[layout].map(([x,y])=>[reflection?-x:x,y]),
  raw=[15+mix(seed)%7,29+mix(seed+7)%7,44+mix(seed+17)%7],
  periods=raw.map((_,i)=>mode==='equal'?29+mix(seed+7)%7:raw[(i+seed%3)%3]);
 let pos=[0,0],t=0,energy=60,spent=0,spill=0,travel=0,food=0,empty=0,target=-1,nodes=0,choices=0,maxStep=0;
 const harvested=[-100,-100,-100],last=[-100,-100,-100],known=[false,false,false],
   pool=sites.map(()=>range.slice()),visits=[0,0,0],visited=[0,0,0];
 const dist2=(a,b)=>dist(a,b);
 let warm=null;
 function prob(i,tick,exact){
   if(!known[i])return 1;
   let age=tick-harvested[i];
   if(exact)return +(age>=periods[i]);
   return pool[i].filter(x=>x<=age).length/pool[i].length;
 }
 while(t<S&&energy>0){
   if(t===W)warm={t,energy,food,spent,spill,target,pos:[Math.abs(pos[0]),pos[1]],last:last.slice(),harvested:harvested.slice(),sizes:pool.map(x=>x.length)};
   const scout=t<W;
   if(target<0){
     if(scout)target=visits.reduce((b,n,i)=>n<visits[b]?i:b,0);
     else {
       const options=sites.map((xy,i)=>({i,xy,dt:eta(pos,xy)}));
       const away=options.filter(o=>dist2(pos,o.xy)>r+eps);
       let best=null,high=-Infinity;
       for(const o of away){
         let score;
         if(arm==='nearest')score=-o.dt;
         else if(arm==='oldest')score=t+o.dt-last[o.i];
         else {
           const p=prob(o.i,t+o.dt,arm==='oracle');
           score=(meal*p-move*o.dt)/(o.dt+1);
           nodes++;
           if(arm==='plan'||arm==='oracle'){
             let h=-Infinity;
             for(const b of options)if(b.i!==o.i){
               // A second leg begins anywhere in the contact disk; use site-center estimate equally for both planners.
               const dt=eta(o.xy,b.xy),p2=prob(b.i,t+o.dt+dt,arm==='oracle');
               h=Math.max(h,(meal*(p+.85*p2)-move*(o.dt+.85*dt))/(o.dt+1+.85*(dt+1)));
               nodes++;
             }
             score=h;
           }
         }
         if(score>high+eps){high=score;best=o.i;}
       }
       A.notEqual(best,null); target=best;choices++;
     }
   }
   const d=dist2(pos,sites[target]),step=Math.min(v,Math.max(0,d-r));
   if(step>0)pos=pos.map((x,j)=>x+(sites[target][j]-x)*step/d);
   maxStep=Math.max(maxStep,step);travel+=step;spent+=base+move*step;energy-=base+move*step;t++;
   if(energy<=0)break;
   // Identical destination-triggered observation and collection rule for each arm.
   if(dist2(pos,sites[target])<=r+eps){
     const i=target,age=t-harvested[i],ready=age>=periods[i];
     visits[i]++;if(t>W)visited[i]++;
     if(known[i]){
       pool[i]=pool[i].filter(x=>(age>=x)===ready);
       A.ok(pool[i].length&&pool[i].includes(periods[i]));
     }
     if(ready){harvested[i]=t;known[i]=true;food++;energy+=meal;spill+=Math.max(0,energy-cap);energy=Math.min(energy,cap);}
     else empty++;
     last[i]=t;target=-1;
   }
 }
 const net=meal*(food-(warm?.food??0))-(spent-(warm?.spent??0));
 return {seed,layout,mode,arm,t,energy,spent,spill,food,empty,travel,maxStep,nodes,choices,visited,warm,netRate:net/(S-W),alive:t===S&&energy>0};
}
function paired(x){const m=avg(x),sd=Math.sqrt(x.reduce((s,n)=>s+(n-m)**2,0)/(x.length-1)),h=1.998341*x.length**-.5*sd;return {mean:m,lo:m-h,hi:m+h};}
function summarize(rows){
 const idx=new Map(rows.map(r=>[[r.seed,r.layout,r.mode,r.arm].join('/'),r]));
 A.equal(rows.length,1280);A.equal(idx.size,1280);
 const get=(s,l,m,a)=>{const r=idx.get([s,l,m,a].join('/'));A.ok(r);return r;};
 const cmp=(ls,ms,a,b)=>paired(seeds.map(s=>avg(ls.flatMap(l=>ms.map(m=>get(s,l,m,a).netRate-get(s,l,m,b).netRate)))));
 const ls=Object.keys(layouts);
 const groups=Object.fromEntries(ls.flatMap(l=>modes.map(m=>[l+'/'+m,Object.fromEntries(arms.map(a=>{
   const sub=seeds.map(s=>get(s,l,m,a));return[a,{alive:sub.filter(r=>r.alive).length,netRate:avg(sub.map(r=>r.netRate)),food:avg(sub.map(r=>r.food)),nodes:avg(sub.map(r=>r.nodes))}];
 }))])));
 const mixedPlanDirect=cmp(ls,['mixed'],'plan','direct'),mixedPlanOldest=cmp(ls,['mixed'],'plan','oldest'),equalPlanOldest=cmp(ls,['equal'],'plan','oldest'),mixedOracleDirect=cmp(ls,['mixed'],'oracle','direct');
 const gates={
   ledger:rows.every(r=>Math.abs(60+meal*r.food-r.spent-r.spill-r.energy)<1e-7&&r.maxStep<=v+eps),
   commonWarmup:rows.every(r=>r.warm&&JSON.stringify(r.warm)===JSON.stringify(get(r.seed,r.layout,r.mode,'oldest').warm)),
   viable:ls.every(l=>modes.every(m=>groups[l+'/'+m].oracle.alive>=56&&groups[l+'/'+m].plan.alive>=56)),
   oraclePositive:mixedOracleDirect.lo>0,
   planVsDirect:mixedPlanDirect.lo>0,
   planVsOldest:mixedPlanOldest.lo>0,
   equalNI:equalPlanOldest.lo>-.05
 };
 return{stage:198,records:rows.length,groups,mixedPlanDirect,mixedPlanOldest,equalPlanOldest,mixedOracleDirect,gates,promotion:false};
}
if(process.argv[2]==='test'){
 A.equal(eta([0,0],[3,4]),5);
 A.ok(dist(layouts.triangle[0],layouts.triangle[2])>Math.abs(layouts.triangle[0][0]-layouts.triangle[2][0]));
 for(const l of Object.keys(layouts))for(const m of modes){
   const q=arms.map(a=>simulate(238900,l,m,a));
   for(const x of q){A.deepEqual(x,simulate(238900,l,m,x.arm,true));A.deepEqual(x.warm,q[0].warm);A.ok(x.maxStep<=1&&x.travel>30);A.ok(Math.abs(60+meal*x.food-x.spent-x.spill-x.energy)<1e-7);}
   A.equal(q[0].nodes,0);A.ok(q[3].nodes>q[2].nodes);
 }
 console.log('LIFE198: diagonal movement, speed, reflection, common warmup, ledger and comparison fixtures passed');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(s=>Object.keys(layouts).flatMap(l=>modes.flatMap(m=>arms.map(a=>simulate(s,l,m,a)))));
 const out=process.argv[3]||'life198-output';fs.mkdirSync(out,{recursive:true});
 fs.writeFileSync(out+'/world-ledgers.json',JSON.stringify(rows));fs.writeFileSync(out+'/summary.json',JSON.stringify(summarize(rows)));
}
