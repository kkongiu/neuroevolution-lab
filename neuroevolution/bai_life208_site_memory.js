'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict');
const S=128,R=2.8, B=12, drain=.5, startEnergy=70;
const modes=["spread","cluster","edge"];
const seeds=Array.from({length:64},(_,i)=>248000+i);
const range=[-10,-5,0,5,10];
const nodes=range.flatMap((y,i)=>(i%2?[...range].reverse():range).map(x=>[x,y]));
const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]),avg=x=>x.reduce((s,n)=>s+n,0)/x.length;
const rot=(p,a)=>{let [x,y]=p;if(a&4)x=-x;for(let i=0;i<(a&3);i++)[x,y]=[-y,x];return[x,y];};
function mix(n){n|=0;n=Math.imul(n^(n>>>16),0x21f0aaad);n=Math.imul(n^(n>>>15),0x735a2d97);return (n^(n>>>15))>>>0;}
function rng(s){let i=0;return()=>mix(s+Math.imul(++i,0x9e3779b9))/4294967296;}
function world(seed,mode){
 const r=rng(seed^0x7d126daa);
 const pts={spread:[[-8,-7],[7,-6],[-6,7],[8,8]],cluster:[[-8,-7],[-4,-3],[6,7],[8,4]],edge:[[-11,-8],[-8,10],[10,-9],[11,8]]}[mode];
 const a=Math.floor(r()*8);
 return pts.map((p,id)=>({id,xy:rot(p.map(x=>Math.max(-B,Math.min(B,x+(r()-.5)*2))),a)}));
}
function visitNearest(places){const q=places.slice(),out=[];let p=[0,0];while(q.length){let i=0;for(let j=1;j<q.length;j++)if(distance(p,q[j])<distance(p,q[i])-1e-10)i=j;p=q.splice(i,1)[0];out.push(p);}return out;}
function blindRoute(arm,policySeed){
 const r=rng(policySeed), a=Math.floor(r()*8), pts=nodes.map(p=>rot(p,a));
 if(arm==='sweep')return pts;
 if(arm==='nearest')return visitNearest(pts);
 A.equal(arm,'shuffle');
 for(let i=pts.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[pts[i],pts[j]]=[pts[j],pts[i]];}
 return pts;
}
const regimes=['clear','pulse','blackout'], arms=['memory','current','ttl2','fixed'];
const contact=.45,reward=6;
function trial(seed,mode,regime,arm){
 const sites=world(seed,mode),route=blindRoute('nearest',mix(seed^0x5cae7e5d));
 const phase=mix(seed^0xe1b2640c)%8;
 const visible=t=>regime==='clear'||(regime==='pulse'&&(t+phase)%8<2);
 let p=[0,0],idx=0,steps=0,maxStep=0;
 const known=new Map(),eaten=new Set(), pickups=[], sightings=[], targets=[];
 function inspect(t){
  for(const s of sites){
   const d=distance(p,s.xy);
   if(d<=contact+1e-9&&!eaten.has(s.id)){
    eaten.add(s.id);pickups.push({id:s.id,t,at:p.slice(),xy:s.xy});
   }
   if(visible(t)&&d<=R+1e-9&&!eaten.has(s.id)){
    const seen={id:s.id,xy:s.xy,t,at:p.slice()};
    known.set(s.id,seen);sightings.push(seen);
   }
  }
 }
 inspect(0);
 for(let t=1;t<=S;t++){
  while(idx<route.length&&distance(p,route[idx])<1e-9)idx++;
  let target=route[idx];
  const limit={memory:Infinity,current:0,ttl2:2,fixed:-1}[arm];
  const candidates=[...known.values()].filter(s=>!eaten.has(s.id)&&t-1-s.t<=limit).sort((a,b)=>distance(p,a.xy)-distance(p,b.xy)||a.id-b.id);
  if(candidates.length){
   const s=candidates[0];target=s.xy;targets.push({id:s.id,t,observationTick:s.t});
  }
  if(target){
   const d=distance(p,target),step=Math.min(1,d);
   if(d>1e-9){p=p.map((v,i)=>v+(target[i]-v)*step/d);steps+=step;maxStep=Math.max(step,maxStep);}
  }
  inspect(t);
 }
 return {seed,mode,regime,arm,phase,steps,maxStep,collected:pickups.length,net:reward*pickups.length-drain*steps,sightings,targets,pickups};
}
function valid(r){
 const s=new Set(r.sightings.map(x=>x.id+'/'+x.t));
 return r.maxStep<=1.000000001&&r.steps<=128.000000001&&70+r.net>=0&&new Set(r.pickups.map(x=>x.id)).size===r.collected&&
 r.pickups.every(x=>distance(x.at,x.xy)<=contact+1e-9)&&
 r.sightings.every(x=>distance(x.at,x.xy)<=R+1e-9&&(r.regime==='clear'||r.regime==='pulse'&&(x.t+r.phase)%8<2))&&
 r.targets.every(x=>x.t>x.observationTick&&s.has(x.id+'/'+x.observationTick)&&!r.pickups.some(y=>y.id===x.id&&y.t<x.t));
}
const paired=xs=>{const mean=avg(xs),h=1.998341*Math.sqrt(xs.reduce((a,x)=>a+(x-mean)**2,0)/63)/8;return{mean,lo:mean-h,hi:mean+h};};
function summarize(rows){
 const ix=new Map(rows.map(r=>[`${r.seed}/${r.mode}/${r.regime}/${r.arm}`,r]));A.equal(ix.size,2304);A.equal(rows.length,ix.size);
 const get=(s,m,g,b)=>ix.get(`${s}/${m}/${g}/${b}`),fields=['collected','steps','net'];
 const groups=Object.fromEntries(regimes.map(g=>[g,Object.fromEntries(modes.map(m=>[m,Object.fromEntries(arms.map(b=>[b,Object.fromEntries(fields.map(k=>[k,avg(seeds.map(s=>get(s,m,g,b)[k]))]))]))]))]));
 const effects=Object.fromEntries(regimes.map(g=>[g,Object.fromEntries(arms.slice(1).map(b=>[b,Object.fromEntries(fields.map(k=>[k,paired(seeds.map(s=>avg(modes.map(m=>get(s,m,g,'memory')[k]-get(s,m,g,b)[k]))))]))]))]));
 const gates={valid:rows.every(valid),blackoutMatch:seeds.every(s=>modes.every(m=>arms.every(b=>fields.every(k=>get(s,m,'blackout',b)[k]===get(s,m,'blackout','fixed')[k])))),
 staleUsed:rows.some(r=>r.arm==='memory'&&r.regime==='pulse'&&r.targets.some(x=>x.t-1-x.observationTick>2)),
 pulseGain:effects.pulse.current.collected.lo>0,pulseNet:effects.pulse.current.net.lo>0,
 beyondShort:effects.pulse.ttl2.collected.lo>0,clearNoninferior:effects.clear.current.collected.lo>-.25};
 return {stage:208,records:rows.length,groups,effects,gates,promotion:false};
}
if(process.argv[2]==='test'){
 for(const seed of [248900,248901])for(const m of modes)for(const g of regimes)for(const b of arms){
  const r=trial(seed,m,g,b);A.ok(valid(r)); A.deepEqual(r,trial(seed,m,g,b));
  if(g==='blackout'){A.equal(r.targets.length,0);A.equal(r.steps,trial(seed,m,g,'fixed').steps);}
  if(b==='current')A.ok(r.targets.every(x=>x.t-1===x.observationTick));
  if(b==='ttl2')A.ok(r.targets.every(x=>x.t-1-x.observationTick<=2));
 }
 console.log('LIFE208 reproducibility, sensory provenance, memory age and blackout fixtures passed');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(s=>modes.flatMap(m=>regimes.flatMap(g=>arms.map(b=>trial(s,m,g,b)))));
 const target=process.argv[3]||'life208-output';fs.mkdirSync(target,{recursive:true});
 fs.writeFileSync(path.join(target,'world-ledgers.json'),JSON.stringify(rows));
 fs.writeFileSync(path.join(target,'summary.json'),JSON.stringify(summarize(rows)));
}
