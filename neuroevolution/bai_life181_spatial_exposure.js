'use strict';
const fs=require('node:fs'), assert=require('node:assert/strict');
const S=[0,4,8], arms=['spatial','shared','cyclic','stockReference'], modes=['stable','reversed','null'], costs=[1,3], horizon=300, gain=25, upkeep=1, initial=45, cap=100;
function hash(...xs){let h=2166136261; for(const x of xs){h=Math.imul(h^x,16777619)>>>0;h^=h>>>16;} return h>>>0;}
function spec(seed,mode,site,t,count){if(mode==='null')return 14+hash(seed,site,count)%5-2;const perm=[8,14,22], i=(site+hash(seed,140)%3)%3;return perm[mode==='reversed'&&t>=150?2-i:i]+hash(seed,site,count)%5-2;}
function pick(arm,x,t,last,ready,cycle){
 if(arm==='cyclic') return cycle;
 if(arm==='stockReference'){const options=S.map((_,i)=>i).filter(i=>ready[i]<=t);if(options.length)return options.sort((a,b)=>Math.abs(S[a]-x)-Math.abs(S[b]-x)||a-b)[0];return S.indexOf(x);}
 const recent=Math.max(...last);
 const score=i=>{const travel=Math.abs(S[i]-x), prior=arm==='spatial'?last[i]:recent;return Math.max(0,14-(t+travel-prior))+travel;};
 return [0,1,2].sort((a,b)=>score(a)-score(b)||Math.abs(S[a]-x)-Math.abs(S[b]-x)||a-b)[0];
}
function simulate(seed,mode,cost,arm){
 const ready=[0,0,0], last=[-100,-100,-100], visits=[0,1,0], taken=[0,0,0];let x=4,e=initial,cycle=2,target=null,food=0,steps=0,ticks=0,repeat=0,stocked=0,spill=0,loss=0;
 for(let t=0;t<horizon&&e>0;t++){
  ticks++;const i=S.indexOf(x);
  if(i>=0&&ready[i]<=t){food++; last[i]=t;ready[i]=t+spec(seed,mode,i,t,++taken[i]);spill+=Math.max(0,e+gain-cap);e=Math.min(cap,e+gain);if(arm==='cyclic'&&i===cycle)cycle=(cycle+1)%3;}
  else {
   if(target===null) target=pick(arm,x,t,last,ready,cycle);
   const dx=Math.sign(S[target]-x);
   if(dx){steps++;x+=dx;const site=S.indexOf(x);if(site>=0){if(visits[site]++)repeat++;if(ready[site]<=t+1)stocked++;}}
   if(x===S[target]|| (S.includes(x)&&ready[S.indexOf(x)]<=t+1))target=null;
   e-=dx?cost:0;
  }
  e-=upkeep;loss+=Math.max(0,-e);e=Math.max(0,e);assert(x>=0&&x<=8);
 }
 assert.equal(initial+food*gain-spill-cost*steps-ticks*upkeep+loss,e);
 assert.equal(taken.reduce((a,b)=>a+b),food);
 return {alive:+(e>0),energy:e,food,steps,ticks,repeat,stocked,spill,loss,visits,taken};
}
function ci(a){const n=a.length,m=a.reduce((s,x)=>s+x,0)/n,se=Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/(n-1)/n),t=n===64?1.998341:1.999;return {m,lo:m-t*se,hi:m+t*se};}
function run(dir){const rows=[];for(let seed=214000;seed<214064;seed++)for(const mode of modes)for(const cost of costs)rows.push({seed,mode,cost,arms:Object.fromEntries(arms.map(a=>[a,simulate(seed,mode,cost,a)]))});
 const groups={};for(const mode of modes)for(const cost of costs){const rs=rows.filter(r=>r.mode===mode&&r.cost===cost);groups[mode+cost]=Object.fromEntries(arms.map(a=>[a,{alive:rs.reduce((s,r)=>s+r.arms[a].alive,0),foodMean:rs.reduce((s,r)=>s+r.arms[a].food,0)/64,exposed:rs.filter(r=>r.arms[a].repeat>=8).length}]));}
 const pairs=['stable','reversed'].map(mode=>rows.filter(r=>r.cost===1&&r.mode===mode));
 const metrics=Object.fromEntries(['shared','cyclic'].map(ref=>[ref,{food:ci(pairs[0].map((r,i)=>((r.arms.spatial.food-r.arms[ref].food)+(pairs[1][i].arms.spatial.food-pairs[1][i].arms[ref].food))/(2*horizon))),survival:pairs.map(p=>ci(p.map(r=>r.arms.spatial.alive-r.arms[ref].alive)))}]));
 const regular=[groups.stable1,groups.reversed1];
 const gates={ledger:true,viable:regular.every(g=>g.stockReference.alive>=48),exposed:regular.every(g=>g.spatial.exposed>=48&&g.shared.exposed>=48),foodVsShared:metrics.shared.food.lo>0,foodVsCyclic:metrics.cyclic.food.lo>0,survival:[...metrics.shared.survival,...metrics.cyclic.survival].every(c=>c.lo>-.05)};
 assert.equal(rows.length,384);fs.mkdirSync(dir,{recursive:true});fs.writeFileSync(dir+'/world-ledgers.json',JSON.stringify(rows));fs.writeFileSync(dir+'/summary.json',JSON.stringify({stage:181,worlds:rows.length,horizon,groups,metrics,gates,promotion:false},null,2));}
if(process.argv[2]==='test'){
 assert.equal(pick('spatial',4,100,[70,99,99],[0,0,0],0),0);
 assert.equal(pick('shared',4,100,[70,99,99],[0,0,0],0),1);
 for(const a of arms){const x=simulate(214900,'reversed',1,a);assert(x.food>0);assert.deepEqual(x,simulate(214900,'reversed',1,a));}
 assert.equal(pick('spatial',4,20,[5,9,10],[100,100,100],0),pick('spatial',4,20,[5,9,10],[0,0,0],0));console.log('LIFE181: information isolation, address ablation, deterministic replay, bounded movement and energy ledger');
}else if(process.argv[2]==='run')run(process.argv[3]||'life181-output');
