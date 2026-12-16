'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict');
const S=128,R=2.8, B=12, drain=.5, startEnergy=70;
const modes=['spread','cluster','edge','null'],arms=['sweep','nearest','shuffle','oracle'];
const seeds=Array.from({length:64},(_,i)=>246000+i);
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
function trial(seed,mode,arm){
 const sites=world(seed,mode);
 const route=arm==='oracle'?visitNearest(sites.map(p=>p.xy)):blindRoute(arm,mix(seed^0x5cae7e5d));
 let p=[0,0],idx=0,steps=0,maxStep=0,t=0;const observed=new Map();
 function sense(){for(const site of sites)if(!observed.has(site.id)&&distance(p,site.xy)<=R+1e-9)observed.set(site.id,{id:site.id,xy:site.xy,t,sensorAt:p.slice()});}
 sense();
 for(t=1;t<=S;t++){
  while(idx<route.length&&distance(p,route[idx])<1e-9)idx++;
  if(idx<route.length){const target=route[idx],d=distance(p,target),step=Math.min(1,d);p=p.map((v,i)=>v+(target[i]-v)*step/d);steps+=step;maxStep=Math.max(step,maxStep);}
  sense();
 }
 const found=[...observed.values()];
 return {seed,mode,arm,t:S,steps,maxStep,energy:startEnergy-drain*steps,found,complete:found.length===sites.length,first:found[0]?.t??S+1,all:sites.length&&found.length===sites.length?Math.max(...found.map(x=>x.t)):S+1};
}
function paired(xs){const m=avg(xs),sd=Math.sqrt(xs.reduce((a,x)=>a+(x-m)**2,0)/63),h=1.998341*sd/8;return{mean:m,lo:m-h,hi:m+h};}
function physical(r){return r.maxStep<=1+1e-9&&r.steps<=S+1e-9&&r.energy>=0&&Math.abs(startEnergy-drain*r.steps-r.energy)<1e-8;}
function summarize(rows){
 const ix=new Map(rows.map(r=>[[r.seed,r.mode,r.arm].join('/'),r]));
 A.equal(rows.length,1024);A.equal(ix.size,1024);
 const get=(s,m,a)=>{const r=ix.get([s,m,a].join('/'));A.ok(r);return r;};
 const challenge=modes.slice(0,3), value=(r,k)=>k==='detected'?r.found.length:Number(r[k]);
 const groups=Object.fromEntries(modes.map(m=>[m,Object.fromEntries(arms.map(a=>[a,Object.fromEntries(['detected','complete','first','all','steps','energy'].map(k=>[k,avg(seeds.map(s=>value(get(s,m,a),k)))]))]))]));
 const effects=Object.fromEntries(arms.slice(1).map(a=>[a,Object.fromEntries(['detected','complete','first','all','steps'].map(k=>[k,paired(seeds.map(s=>avg(challenge.map(m=>value(get(s,m,'sweep'),k)-value(get(s,m,a),k)))))]))]));
 const gates={physical:rows.every(physical),range:rows.every(r=>r.found.every(f=>distance(f.xy,f.sensorAt)<=R+1e-9)&&new Set(r.found.map(f=>f.id)).size===r.found.length),
 nullNoDetections:rows.filter(r=>r.mode==='null').every(r=>r.found.length===0),oraclePositive:challenge.every(m=>groups[m].oracle.complete>=.95),
 atLeastThreeOnAverage:challenge.every(m=>groups[m].sweep.detected>=3),sweepBeatsShuffle:effects.shuffle.detected.lo>0,sweepNearNearest:effects.nearest.detected.lo>-.25};
 return {stage:206,records:rows.length,seedLayoutRegimeCells:256,independentSeeds:64,groups,effects,gates,promotion:false,originalEcologyTested:false};
}
if(process.argv[2]==='test'){
 for(const seed of [246900,246901])for(const a of arms)for(const m of modes){
  const r=trial(seed,m,a);A.ok(physical(r));A.deepEqual(r,trial(seed,m,a));
  A.ok(r.found.every(f=>distance(f.xy,f.sensorAt)<=R+1e-9));
  if(m==='null')A.equal(r.found.length,0);
  if(a!=='oracle')A.ok(Math.abs(trial(seed,'null',a).steps-r.steps)<1e-9);
 }
 console.log('LIFE206 deterministic replay, map-blind travel, sensor radius, null and physical ledger fixtures passed');
}else if(process.argv[2]==='run'){
 const data=seeds.flatMap(s=>modes.flatMap(m=>arms.map(a=>trial(s,m,a))));
 const target=process.argv[3]||'life206-output';fs.mkdirSync(target,{recursive:true});
 fs.writeFileSync(path.join(target,'world-ledgers.json'),JSON.stringify(data));
 fs.writeFileSync(path.join(target,'summary.json'),JSON.stringify(summarize(data)));
}
