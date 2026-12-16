'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict');
const S=128,R=2.8, B=12, drain=.5, startEnergy=70;
const modes=["spread","cluster","edge","axis","annulus","quadrant"];
const seeds=Array.from({length:64},(_,i)=>250000+i);
const range=[-10,-5,0,5,10];
const nodes=range.flatMap((y,i)=>(i%2?[...range].reverse():range).map(x=>[x,y]));
const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]),avg=x=>x.reduce((s,n)=>s+n,0)/x.length;
const rot=(p,a)=>{let [x,y]=p;if(a&4)x=-x;for(let i=0;i<(a&3);i++)[x,y]=[-y,x];return[x,y];};
function mix(n){n|=0;n=Math.imul(n^(n>>>16),0x21f0aaad);n=Math.imul(n^(n>>>15),0x735a2d97);return (n^(n>>>15))>>>0;}
function rng(s){let i=0;return()=>mix(s+Math.imul(++i,0x9e3779b9))/4294967296;}
function refWorld(seed,mode){
 const r=rng(seed^0x7d126daa);
 const pts={spread:[[-8,-7],[7,-6],[-6,7],[8,8]],cluster:[[-8,-7],[-4,-3],[6,7],[8,4]],edge:[[-11,-8],[-8,10],[10,-9],[11,8]]}[mode];
 const a=Math.floor(r()*8);
 return pts.map((p,id)=>({id,xy:rot(p.map(x=>Math.max(-B,Math.min(B,x+(r()-.5)*2))),a)}));
}
function world(seed,mode){
 if(['spread','cluster','edge'].includes(mode))return refWorld(seed,mode);
 const r=rng(seed^0x21a647bd), symmetry=Math.floor(r()*8);
 const jitter=()=>r()-.5;
 let sites;
 if(mode==='axis'){
  sites=[-9,-3,3,9].map(x=>[x+jitter(),2+jitter()]);
 }else if(mode==='annulus'){
  const phase=r()*2*Math.PI;
  sites=Array.from({length:4},(_,i)=>{const a=phase+i*Math.PI/2+.24*jitter(),d=7+4*r();return[d*Math.cos(a),d*Math.sin(a)];});
 }else if(mode==='quadrant'){
  sites=[[2,2],[4,9],[9,4],[9,9]].map(([x,y])=>[x+jitter(),y+jitter()]);
 }else throw Error('unknown layout');
 return sites.map((xy,id)=>({id,xy:rot(xy,symmetry)}));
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
const regimes=['stable','shifted','empty'],arms=['recall','blank','rotated','oracle'],T=48;
const contact=.45,reward=6,returnTicks=48;
function advance(p,target){
 const d=distance(p,target),step=Math.min(1,d);
 return d>1e-9?[p.map((v,i)=>v+(target[i]-v)*step/d),step]:[p,0];
}
function trial(seed,mode,regime,arm){
 const original=world(seed,mode),route=blindRoute('nearest',mix(seed^0x5cae7e5d));
 let p=[0,0],idx=0,steps=0,maxStep=0;
 const memo=new Map();
 function move(target){
  if(!target)return;
  let d;[p,d]=advance(p,target);steps+=d;maxStep=Math.max(maxStep,d);
 }
 function sense(t){
  for(const s of original)if(distance(p,s.xy)<=R+1e-9&&!memo.has(s.id))memo.set(s.id,{id:s.id,xy:s.xy,t,at:p.slice()});
 }
 sense(0);
 for(let t=1;t<=T;t++){
  while(idx<route.length&&distance(p,route[idx])<1e-9)idx++;
  move(route[idx]);sense(t);
 }
 for(let t=T+1;t<=80;t++)move([0,0]); // common physical return, no further sensing
 A.ok(distance(p,[0,0])<1e-9);
 const scoutSteps=steps;
 const sites=regime==='empty'?[]:original.map(s=>({id:s.id,xy:regime==='shifted'?rot(s.xy,1):s.xy}));
 const known=[...memo.values()];
 const planned=arm==='blank'?[]:arm==='oracle'?sites.map(s=>s.xy):known.map(s=>arm==='recall'?s.xy:rot(s.xy,2));
 const targets=visitNearest(planned),pursued=targets.slice();
 const fallback=route.slice(idx),eaten=new Set(),pickups=[];
 for(let t=1;t<=returnTicks;t++){
  while(targets.length&&distance(p,targets[0])<1e-9)targets.shift();
  while(!targets.length&&fallback.length&&distance(p,fallback[0])<1e-9)fallback.shift();
  move(targets[0]??fallback[0]);
  for(const s of sites)if(!eaten.has(s.id)&&distance(p,s.xy)<=contact+1e-9){
   eaten.add(s.id);pickups.push({id:s.id,t,at:p.slice(),xy:s.xy});
  }
 }
 return {seed,mode,regime,arm,known,pursued,scoutSteps,steps,maxStep,pickups,collected:eaten.size,net:reward*eaten.size-drain*steps};
}
const paired=xs=>{const mean=avg(xs),h=1.998341*Math.sqrt(xs.reduce((a,x)=>a+(x-mean)**2,0)/63)/8;return{mean,lo:mean-h,hi:mean+h};};
function valid(r){
 return r.steps<=128+1e-9&&r.maxStep<=1+1e-9&&70+r.net>=0&&new Set(r.pickups.map(x=>x.id)).size===r.collected&&
 r.pickups.every(x=>distance(x.at,x.xy)<=contact+1e-9&&x.t<=returnTicks)&&
 r.known.every(x=>distance(x.at,x.xy)<=R+1e-9&&x.t<=T)&&
 (r.arm!=='recall'||r.pursued.every(q=>r.known.some(x=>distance(x.xy,q)<1e-9)));
}
const held=modes.slice(3),ref=modes.slice(0,3);
function summarize(rows){
 const ix=new Map(rows.map(r=>[`${r.seed}/${r.mode}/${r.regime}/${r.arm}`,r]));A.equal(ix.size,4608);A.equal(rows.length,ix.size);
 const get=(s,m,g,b)=>ix.get(`${s}/${m}/${g}/${b}`),fields=['collected','steps','net'];
 const groups=Object.fromEntries(regimes.map(g=>[g,Object.fromEntries(modes.map(m=>[m,Object.fromEntries(arms.map(b=>[b,Object.fromEntries(fields.map(k=>[k,avg(seeds.map(s=>get(s,m,g,b)[k]))]))]))]))]));
 const effects=Object.fromEntries(regimes.map(g=>[g,Object.fromEntries(['blank','rotated'].map(b=>[b,Object.fromEntries(fields.map(k=>[k,paired(seeds.map(s=>avg(held.map(m=>get(s,m,g,'recall')[k]-get(s,m,g,b)[k]))))]))]))]));
 const transfer=paired(seeds.map(s=>avg(held.map(m=>get(s,m,'stable','recall').collected))-.85*avg(ref.map(m=>get(s,m,'stable','recall').collected))));
 const gates={valid:rows.every(valid),matchedScout:seeds.every(s=>modes.every(m=>regimes.every(g=>arms.every(b=>JSON.stringify(get(s,m,g,b).known)===JSON.stringify(get(s,m,'stable','blank').known)&&get(s,m,g,b).scoutSteps===get(s,m,'stable','blank').scoutSteps)))),
 emptyZero:rows.filter(r=>r.regime==='empty').every(r=>!r.collected),
 holdoutOracle:held.every(m=>groups.stable[m].oracle.collected>=2),
 transfer85:transfer.lo>=0,
 heldStableBetter:effects.stable.blank.collected.lo>0&&effects.stable.rotated.collected.lo>0,
 heldStableNet:effects.stable.blank.net.lo>0,heldShiftedNet:effects.shifted.blank.net.lo>-3};
 return {stage:210,records:rows.length,groups,effects,transfer,gates,promotion:false};
}
if(process.argv[2]==='test'){
 for(const seed of [250900,250901])for(const m of modes)for(const g of regimes)for(const b of arms){
  A.ok(world(seed,m).every(x=>x.xy.every(v=>Number.isFinite(v)&&Math.abs(v)<=B)));
  const r=trial(seed,m,g,b);A.ok(valid(r));A.deepEqual(r,trial(seed,m,g,b));A.deepEqual(r.known,trial(seed,m,'stable','blank').known);
  if(g==='empty')A.equal(r.collected,0);
 }
 console.log('LIFE210 independent world geometry, replay and observation provenance fixtures passed');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(s=>modes.flatMap(m=>regimes.flatMap(g=>arms.map(b=>trial(s,m,g,b)))));
 const target=process.argv[3]||'life210-output';fs.mkdirSync(target,{recursive:true});
 fs.writeFileSync(path.join(target,'world-ledgers.json'),JSON.stringify(rows));fs.writeFileSync(path.join(target,'summary.json'),JSON.stringify(summarize(rows)));
}
