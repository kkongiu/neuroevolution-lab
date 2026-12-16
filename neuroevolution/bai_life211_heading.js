'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict');
const S=72,R=.35,pi=Math.PI, avg=x=>x.reduce((s,n)=>s+n,0)/x.length;
const seeds=Array.from({length:64},(_,i)=>251000+i), shapes=['straight','corner','return'],caps={tight:pi/10,wide:pi/4},arms=['greedy','pivot','cosine','ideal'];
const clamp=(v,b)=>Math.max(-b,Math.min(v,b)), wrap=v=>Math.atan2(Math.sin(v),Math.cos(v));
function mix(n){n|=0;n=Math.imul(n^(n>>>16),0x21f0aaad);n=Math.imul(n^(n>>>15),0x735a2d97);return (n^(n>>>15))>>>0;}
function fixture(seed,shape){
 let i=0;
 const r=()=>mix(seed+Math.imul(++i,0x9e3779b9))/4294967296;
 const a=2*pi*r(), heading=a+(2*r()-1)*pi, d=6+3*r(), e=5+3*r(), side=r()<.5?-1:1;
 const b=a+({straight:.2,corner:pi/2,return:.95*pi}[shape])*side;
 const p=[d*Math.cos(a),d*Math.sin(a)];
 return {heading,goals:[p,[p[0]+e*Math.cos(b),p[1]+e*Math.sin(b)]]};
}
function trial(seed,shape,regime,arm){
 const {heading,goals}=fixture(seed,shape);
 const cap=arm==='ideal'?pi:caps[regime];
 let p=[0,0],h=heading,n=0,dist=0,rotation=0,energy=0,contact=[];
 const ledger=[];
 for(let t=1;t<=S&&n<goals.length;t++){
  const g=goals[n],d=Math.hypot(g[0]-p[0],g[1]-p[1]);
  const err=wrap(Math.atan2(g[1]-p[1],g[0]-p[0])-h),turn=clamp(err,cap);
  const residual=wrap(err-turn);
  const f=arm==='pivot'?(Math.abs(residual)<=pi/18?1:0):arm==='cosine'?Math.max(0,Math.cos(residual)):1;
  const step=Math.min(d,1)*f,from=p;
  h=wrap(h+turn);p=[p[0]+step*Math.cos(h),p[1]+step*Math.sin(h)];
  dist+=step;rotation+=Math.abs(turn);energy+=.5*step+.1*Math.abs(turn);
  const reached=Math.hypot(g[0]-p[0],g[1]-p[1])<=R+1e-10;
  ledger.push({t,goal:n,turn,step,from,to:p,heading:h,reached});
  if(reached){contact.push(t);n++;}
 }
 return {seed,shape,regime,arm,goals,contacts:n,contact,elapsed:contact[1]??S+1,distance:dist,rotation,energy,ledger};
}
function valid(r){
 const cap=r.arm==='ideal'?pi:caps[r.regime];
 const l=r.ledger;
 return r.contacts===l.filter(x=>x.reached).length&&r.contacts<=2&&Math.abs(r.energy-.5*r.distance-.1*r.rotation)<1e-8&&l.every((x,i)=>
 x.t===i+1&&x.goal===(i?l[i-1].goal+Number(l[i-1].reached):0)&&Math.abs(x.turn)<=cap+1e-9&&x.step>=0&&x.step<=1+1e-9&&
 Math.abs(Math.hypot(x.to[0]-x.from[0],x.to[1]-x.from[1])-x.step)<1e-9&&
 x.reached===(Math.hypot(r.goals[x.goal][0]-x.to[0],r.goals[x.goal][1]-x.to[1])<=R+1e-10));
}
const paired=xs=>{const mean=avg(xs),h=1.998341*Math.sqrt(xs.reduce((a,x)=>a+(x-mean)**2,0)/63)/8;return{mean,lo:mean-h,hi:mean+h};};
function summarize(rows){
 const ix=new Map(rows.map(r=>[`${r.seed}/${r.shape}/${r.regime}/${r.arm}`,r]));A.equal(ix.size,1536);A.equal(rows.length,ix.size);
 const get=(s,m,g,b)=>ix.get(`${s}/${m}/${g}/${b}`), fields=['contacts','elapsed','distance','energy','both'], value=(r,k)=>k==='both'?Number(r.contacts===2):r[k];
 const groups=Object.fromEntries(Object.keys(caps).map(g=>[g,Object.fromEntries(shapes.map(m=>[m,Object.fromEntries(arms.map(b=>[b,Object.fromEntries(fields.map(k=>[k,avg(seeds.map(s=>value(get(s,m,g,b),k)))]))]))]))]));
 const effects=Object.fromEntries(Object.keys(caps).map(g=>[g,Object.fromEntries(['greedy','pivot'].map(b=>[b,Object.fromEntries(fields.map(k=>[k,paired(seeds.map(s=>avg(shapes.map(m=>value(get(s,m,g,'cosine'),k)-value(get(s,m,g,b),k)))))]))]))]));
 const gates={valid:rows.every(valid),idealPass:rows.filter(r=>r.arm==='ideal').every(r=>r.contacts===2),
 cosineWide:shapes.every(m=>groups.wide[m].cosine.both>=.95),
 cosineTight:shapes.every(m=>groups.tight[m].cosine.both>=.95),
 tightFaster:effects.tight.greedy.elapsed.hi<0,
 tightEnergy:effects.tight.greedy.energy.hi<0,
 tightNearPivot:effects.tight.pivot.elapsed.hi<2};
 return {stage:211,records:rows.length,groups,effects,gates,promotion:false};
}
if(process.argv[2]==='test'){
 for(const seed of [251900,251901,251902])for(const shape of shapes)for(const g of Object.keys(caps))for(const b of arms){
  const r=trial(seed,shape,g,b);A.ok(valid(r));A.deepEqual(r,trial(seed,shape,g,b));if(b==='ideal')A.equal(r.contacts,2);
 }
 console.log('LIFE211 deterministic heading, chronological target, contact and physical cap fixtures passed');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(s=>shapes.flatMap(m=>Object.keys(caps).flatMap(g=>arms.map(b=>trial(s,m,g,b)))));
 const target=process.argv[3]||'life211-output';fs.mkdirSync(target,{recursive:true});
 fs.writeFileSync(path.join(target,'world-ledgers.json'),JSON.stringify(rows));fs.writeFileSync(path.join(target,'summary.json'),JSON.stringify(summarize(rows)));
}
