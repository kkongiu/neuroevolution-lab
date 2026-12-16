'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict');
const S=128,R=2.8, B=12, drain=.5, startEnergy=70;
const modes=['spread','cluster','edge','null'];
const seeds=Array.from({length:64},(_,i)=>247000+i);
const range=[-10,-5,0,5,10];
const nodes=range.flatMap((y,i)=>(i%2?[...range].reverse():range).map(x=>[x,y]));
const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]),avg=x=>x.reduce((s,n)=>s+n,0)/x.length;
const rot=(p,a)=>{let [x,y]=p;if(a&4)x=-x;for(let i=0;i<(a&3);i++)[x,y]=[-y,x];return[x,y];};
function mix(n){n|=0;n=Math.imul(n^(n>>>16),0x21f0aaad);n=Math.imul(n^(n>>>15),0x735a2d97);return (n^(n>>>15))>>>0;}
function rng(s){let i=0;return()=>mix(s+Math.imul(++i,0x9e3779b9))/4294967296;}
function world(seed,mode){
 const r=rng(seed^0x7d126daa);
 const pts={spread:[[-8,-7],[7,-6],[-6,7],[8,8]],cluster:[[-8,-7],[-4,-3],[6,7],[8,4]],edge:[[-11,-8],[-8,10],[10,-9],[11,8]],null:[]}[mode];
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
const policies=['nearest_fixed','nearest_detour','sweep_detour','oracle'];
const contact=.45,reward=6;
function trial(seed,mode,policy){
 const sites=world(seed,mode);
 const route=policy==='oracle'?visitNearest(sites.map(s=>s.xy)):blindRoute(policy==='sweep_detour'?'sweep':'nearest',mix(seed^0x5cae7e5d));
 let p=[0,0],idx=0,steps=0,maxStep=0;
 const known=new Map(),eaten=new Set(), pickups=[];
 const detour=policy.endsWith('_detour');
 function inspect(t){
  for(const s of sites){
   const d=distance(p,s.xy);
   if(d<=R+1e-9&&!known.has(s.id))known.set(s.id,s.xy);
   if(d<=contact+1e-9&&!eaten.has(s.id)){
    A.ok(known.has(s.id));eaten.add(s.id);pickups.push({id:s.id,t,d,xy:s.xy,at:p.slice()});
   }
  }
 }
 inspect(0);
 for(let t=1;t<=S;t++){
  while(idx<route.length&&distance(p,route[idx])<1e-9)idx++;
  let target=route[idx];
  if(detour){
   const candidates=[...known].filter(([id])=>!eaten.has(id)).sort((a,b)=>distance(p,a[1])-distance(p,b[1])||a[0]-b[0]);
   if(candidates.length)target=candidates[0][1];
  }
  if(target){
   const d=distance(p,target),step=Math.min(1,d);
   if(d>1e-9){p=p.map((v,i)=>v+(target[i]-v)*step/d);steps+=step;maxStep=Math.max(step,maxStep);}
  }
  inspect(t);
 }
 return {seed,mode,policy,detected:known.size,collected:eaten.size,pickups,steps,maxStep,net:reward*eaten.size-drain*steps,energy:startEnergy+reward*eaten.size-drain*steps};
}
const valid=r=>r.maxStep<=1+1e-9&&r.steps<=S+1e-9&&r.energy>=0&&r.collected<=r.detected&&new Set(r.pickups.map(x=>x.id)).size===r.collected&&r.pickups.every(x=>x.d<=contact+1e-9&&x.t<=S);
const paired=xs=>{const mean=avg(xs),h=1.998341*Math.sqrt(xs.reduce((a,x)=>a+(x-mean)**2,0)/63)/8;return{mean,lo:mean-h,hi:mean+h};};
function summarize(rows){
 const ix=new Map(rows.map(r=>[`${r.seed}/${r.mode}/${r.policy}`,r]));A.equal(ix.size,1024);A.equal(rows.length,ix.size);
 const get=(s,m,b)=>ix.get(`${s}/${m}/${b}`), nonempty=modes.slice(0,3);
 const fields=['detected','collected','steps','net'];
 const groups=Object.fromEntries(modes.map(m=>[m,Object.fromEntries(policies.map(b=>[b,Object.fromEntries(fields.map(k=>[k,avg(seeds.map(s=>get(s,m,b)[k]))]))]))]));
 const effects=Object.fromEntries(['nearest_fixed','sweep_detour'].map(b=>[b,Object.fromEntries(fields.map(k=>[k,paired(seeds.map(s=>avg(nonempty.map(m=>get(s,m,'nearest_detour')[k]-get(s,m,b)[k]))))]))]));
 const gates={valid:rows.every(valid),nullNoFood:rows.filter(r=>r.mode==='null').every(r=>!r.detected&&!r.collected),
 nullSamePath:seeds.every(s=>get(s,'null','nearest_detour').steps===get(s,'null','nearest_fixed').steps),
 oraclePositive:nonempty.every(m=>seeds.filter(s=>get(s,m,'oracle').collected===4).length>=61),
 gainVsFixed:effects.nearest_fixed.collected.lo>0,netVsFixed:effects.nearest_fixed.net.lo>0,
 nearSweep:effects.sweep_detour.collected.lo>-.25};
 return {stage:207,records:rows.length,groups,effects,gates,promotion:false};
}
if(process.argv[2]==='test'){
 for(const seed of [247900,247901])for(const m of modes)for(const b of policies){
  const r=trial(seed,m,b);A.ok(valid(r));A.deepEqual(r,trial(seed,m,b));
  if(m==='null'){A.equal(r.collected,0);if(b==='nearest_detour')A.deepEqual(r.steps,trial(seed,m,'nearest_fixed').steps);}
  if(m!=='null'&&b==='oracle')A.equal(r.collected,4);
 }
 console.log('LIFE207 deterministic replay, local contact, oracle and empty-world fixtures passed');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(s=>modes.flatMap(m=>policies.map(b=>trial(s,m,b))));
 const target=process.argv[3]||'life207-output';fs.mkdirSync(target,{recursive:true});
 fs.writeFileSync(path.join(target,'world-ledgers.json'),JSON.stringify(rows));
 fs.writeFileSync(path.join(target,'summary.json'),JSON.stringify(summarize(rows)));
}
