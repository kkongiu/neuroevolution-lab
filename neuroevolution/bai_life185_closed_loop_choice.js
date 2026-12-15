'use strict';
const fs=require('node:fs'),assert=require('node:assert/strict');
const S=[-4,0,4],H=2304,K=48,modes=['stable','reversed','null'],arms=['local','pooled','sham','siteRate','oldest','cycle'];
function h(...xs){let a=2166136261;for(const x of xs){a=Math.imul(a^x,16777619)>>>0;a^=a>>>16;}return a>>>0;}
function delay(seed,mode,site,t,n){let i=(site+h(seed,140)%3)%3;if(mode==='reversed'&&t>=1152)i=2-i;return (mode==='null'?14:[8,14,22][i])+h(seed,site,n,991)%5-2;}
const bank=()=>Array.from({length:K+1},()=>[0,0]);
function weighted(b,age){let y=0,n=0;for(let i=-1;i<=1;i++){let v=b[age+i];if(v){let w=i?.5:1;y+=w*v[0];n+=w*v[1];}}return[y,n];}
function sim(seed,mode,arm){
 const g=bank(),b=[bank(),bank(),bank()],rate=[[0,0],[0,0],[0,0]],last=[-48,-48,-48],ready=[0,0,0],count=[0,0,0],choices=[0,0,0];
 let x=0,t=0,e=60,spent=0,steps=0,spill=0,food=0,lateFood=0,round=0;
 const tick=dx=>{if(!e||t>=H)return false;x+=dx;steps+=Math.abs(dx);spent+=Math.min(e,1+Math.abs(dx));e=Math.max(0,e-1-Math.abs(dx));t++;assert(x>=-4&&x<=4);return e>0;};
 while(e>0&&t<H){
  assert.equal(x,0);
  const forced=h(seed,round,111)%5===0,age=S.map((s,j)=>Math.min(K,t+Math.abs(s)-last[j])),sh=S.map((_,j)=>h(seed,round,j,772)%3);
  const score=S.map((s,j)=>{
   const [y,n]=weighted(g,age[j]),p=(y+1)/(n+2),[sy,sn]=weighted(b[arm==='sham'?sh[j]:j],age[j]);
   const cost=Math.abs(s)*2*1.5;
   if(arm==='oldest')return Math.min(age[j],22)-cost*.20;
   if(arm==='cycle')return j===round%3?1:0;
   const q=arm==='siteRate'?(rate[j][0]+1)/(rate[j][1]+2):arm==='pooled'?p:(sy+4*p)/(sn+4);
   return 40*q-cost;
  });
  const j=forced?h(seed,round,729)%3:[0,1,2].sort((a,b)=>score[b]-score[a]||h(seed,round,a,18)-h(seed,round,b,18))[0];choices[j]++;
  while(x!==S[j]&&e&&t<H)tick(Math.sign(S[j]-x));
  if(!e||t>=H)break;
  const y=+(t>=ready[j]);
  for(const a of [g,...b])for(const v of a){v[0]*=.98;v[1]*=.98;}
  for(const a of [g,b[arm==='sham'?sh[j]:j]]){a[age[j]][0]+=y;a[age[j]][1]++;}
  rate[j][0]=.98*rate[j][0]+y;rate[j][1]=.98*rate[j][1]+1;
  if(y){last[j]=t;food++;lateFood+=+(t>=1344);ready[j]=t+delay(seed,mode,j,t,++count[j]);spill+=Math.max(0,e+40-160);e=Math.min(160,e+40);}
  while(x!==0&&e&&t<H)tick(-Math.sign(x));
  for(let idle=0;idle<6&&e&&t<H;idle++)tick(0);
  round++;
 }
 assert.equal(60+40*food-spent-spill,e);
 return{seed,mode,arm,alive:t===H&&e>0,t,e,spent,steps,spill,food,lateFood,round,choices};
}
function ci(v){assert.equal(v.length,64);const m=v.reduce((s,x)=>s+x,0)/64,d=2.01*Math.sqrt(v.reduce((s,x)=>s+(x-m)**2,0)/63/64);return{mean:m,lo:m-d,hi:m+d};}
function sum(rows){
 const groups={},gates={ledger:true};
 for(const mode of modes){
  const rs=rows.filter(r=>r.mode===mode),pairs={};
  for(const ctrl of arms.slice(1)){
   const a=rs.filter(r=>r.arm==='local'),b=rs.filter(r=>r.arm===ctrl);
   assert(a.every((r,i)=>r.seed===b[i].seed));
   pairs[ctrl]={net:ci(a.map((r,i)=>(40*(r.food-b[i].food)-r.spent+b[i].spent)/H)),late:ci(a.map((r,i)=>(r.lateFood-b[i].lateFood)/960)),survival:ci(a.map((r,i)=>+r.alive-+b[i].alive)),steps:ci(a.map((r,i)=>(r.steps-b[i].steps)/H))};
  }
  groups[mode]={pairs,survivors:Object.fromEntries(arms.map(a=>[a,rs.filter(r=>r.arm===a&&r.alive).length]))};
 }
 for(const m of ['stable','reversed'])gates[m]=arms.slice(1).every(a=>{let p=groups[m].pairs[a];return p.net.lo>.01&&p.late.lo>0;});
 gates.null=groups.null.pairs.sham.net.lo>-.025;
 gates.survival=modes.every(m=>groups[m].survivors.local>=56&&arms.slice(1).every(a=>groups[m].pairs[a].survival.lo>=-.05));
 gates.movement=modes.every(m=>groups[m].pairs.pooled.steps.hi<=.05&&groups[m].pairs.sham.steps.hi<=.05);
 return{stage:185,gates,groups,promotion:false};
}
if(process.argv[2]==='test'){
 for(const m of modes)for(const a of arms){const r=sim(222900,m,a);assert.deepEqual(r,sim(222900,m,a));assert(r.t>0&&r.round>0);assert(r.spent<=r.t+r.steps);}
 console.log('LIFE185 deterministic fixture and resource accounting');
}else if(process.argv[2]==='run'){
 const dir=process.argv[3]||'life185-output',rows=[];
 for(let s=222000;s<222064;s++)for(const m of modes)for(const a of arms)rows.push(sim(s,m,a));
 fs.mkdirSync(dir,{recursive:true});fs.writeFileSync(dir+'/world-ledgers.json',JSON.stringify(rows));fs.writeFileSync(dir+'/summary.json',JSON.stringify(sum(rows),null,2));
}
