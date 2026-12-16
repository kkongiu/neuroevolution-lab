'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict');
const S=72,R=.35,pi=Math.PI, avg=x=>x.reduce((s,n)=>s+n,0)/x.length;
const seeds=Array.from({length:64},(_,i)=>252000+i), shapes=['straight','corner','return'],legacyCaps={tight:pi/10,wide:pi/4},legacyArms=['greedy','pivot','cosine','ideal'];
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
const regimes=['nominal','weak','shift'],arms=['fixed','adaptive','oracle'];
const C=pi/4;
function gain(seed,regime,t){
 const w=.38+.2*(mix(seed^0x9874f011)/4294967296);
 return regime==='nominal'||(regime==='shift'&&t<9)?1:w;
}
function trial(seed,shape,regime,arm){
 const {heading,goals}=fixture(seed,shape);
 let p=[0,0],h=heading,n=0,dist=0,rotation=0,cost=0,estimate=1,updates=0;
 const ledger=[];
 for(let t=1;t<=S&&n<goals.length;t++){
  const g=goals[n],d=Math.hypot(g[0]-p[0],g[1]-p[1]),actualGain=gain(seed,regime,t);
  const pred=arm==='oracle'?actualGain:arm==='adaptive'?estimate:1;
  const err=wrap(Math.atan2(g[1]-p[1],g[0]-p[0])-h),cmd=clamp(err/pred,C);
  const predicted=cmd*pred, actual=cmd*actualGain;
  const step=Math.min(d,1)*Math.max(0,Math.cos(wrap(err-predicted)));
  const before=h,from=p;
  h=wrap(h+actual);p=[p[0]+step*Math.cos(h),p[1]+step*Math.sin(h)];
  dist+=step; rotation+=Math.abs(actual); cost+=.5*step+.1*Math.abs(cmd);
  const reached=Math.hypot(g[0]-p[0],g[1]-p[1])<=R+1e-10;
  ledger.push({t,goal:n,cmd,pred,actualGain,actual,step,from,to:p,before,after:h,reached});
  if(arm==='adaptive'&&Math.abs(cmd)>=.05){
   const observed=wrap(h-before)/cmd;
   estimate=Math.max(.2,Math.min(1.2,.5*estimate+.5*observed));updates++;
  }
  if(reached)n++;
 }
 return {seed,shape,regime,arm,goals,contacts:n,elapsed:n===2?ledger.length:S+1,distance:dist,rotation,cost,updates,ledger};
}
function valid(r){
 let n=0,estimate=1,updates=0;
 for(const x of r.ledger){
  const pred=r.arm==='oracle'?x.actualGain:r.arm==='adaptive'?estimate:1;
  if(x.goal!==n||Math.abs(x.cmd)>C+1e-9||x.step>1+1e-9||x.step<0||Math.abs(x.pred-pred)>1e-9||
  Math.abs(wrap(x.after-x.before)-x.actual)>1e-9||Math.abs(x.actual-x.actualGain*x.cmd)>1e-9||
  Math.abs(Math.hypot(x.to[0]-x.from[0],x.to[1]-x.from[1])-x.step)>1e-9||
  x.reached!==(Math.hypot(r.goals[n][0]-x.to[0],r.goals[n][1]-x.to[1])<=R+1e-10))return false;
  if(r.arm==='adaptive'&&Math.abs(x.cmd)>=.05){estimate=Math.max(.2,Math.min(1.2,.5*estimate+.5*wrap(x.after-x.before)/x.cmd));updates++;}
  if(x.reached)n++;
 }
 return n===r.contacts&&updates===r.updates;
}
const paired=xs=>{const mean=avg(xs),h=1.998341*Math.sqrt(xs.reduce((a,x)=>a+(x-mean)**2,0)/63)/8;return{mean,lo:mean-h,hi:mean+h};};
function summarize(rows){
 const ix=new Map(rows.map(r=>[`${r.seed}/${r.shape}/${r.regime}/${r.arm}`,r]));A.equal(ix.size,1728);A.equal(rows.length,ix.size);
 const get=(s,m,g,b)=>ix.get(`${s}/${m}/${g}/${b}`), fields=['contacts','elapsed','distance','cost','both','updates'], value=(r,k)=>k==='both'?Number(r.contacts===2):r[k];
 const groups=Object.fromEntries(regimes.map(g=>[g,Object.fromEntries(shapes.map(m=>[m,Object.fromEntries(arms.map(b=>[b,Object.fromEntries(fields.map(k=>[k,avg(seeds.map(s=>value(get(s,m,g,b),k)))]))]))]))]));
 const effects=Object.fromEntries(regimes.map(g=>[g,Object.fromEntries(['fixed','oracle'].map(b=>[b,Object.fromEntries(fields.map(k=>[k,paired(seeds.map(s=>avg(shapes.map(m=>value(get(s,m,g,'adaptive'),k)-value(get(s,m,g,b),k)))))]))]))]));
 const nominalEqual=seeds.every(s=>shapes.every(m=>fields.filter(k=>k!=='updates').every(k=>Math.abs(value(get(s,m,'nominal','adaptive'),k)-value(get(s,m,'nominal','fixed'),k))<1e-9)));
 const gates={valid:rows.every(valid),nominalEqual,oraclePass:rows.filter(r=>r.arm==='oracle').every(r=>r.contacts===2),
 weakFaster:effects.weak.fixed.elapsed.hi<0,shiftFaster:effects.shift.fixed.elapsed.hi<0,
 completion:shapes.every(m=>regimes.every(g=>groups[g][m].adaptive.both>=.95)),
 costNoninferior:['weak','shift'].every(g=>effects[g].fixed.cost.hi<.5)};
 return {stage:212,records:rows.length,groups,effects,gates,promotion:false};
}
if(process.argv[2]==='test'){
 for(const seed of [252900,252901,252902])for(const shape of shapes)for(const g of regimes)for(const b of arms){
  const r=trial(seed,shape,g,b);A.ok(valid(r));A.deepEqual(r,trial(seed,shape,g,b));
  if(b==='oracle')A.equal(r.contacts,2);
  if(g==='nominal')A.equal(r.elapsed,trial(seed,shape,g,'fixed').elapsed);
 }
 console.log('LIFE212 deterministic replay, estimate causality, physical caps and nominal matching fixtures passed');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(s=>shapes.flatMap(m=>regimes.flatMap(g=>arms.map(b=>trial(s,m,g,b)))));
 const target=process.argv[3]||'life212-output';fs.mkdirSync(target,{recursive:true});
 fs.writeFileSync(path.join(target,'world-ledgers.json'),JSON.stringify(rows));fs.writeFileSync(path.join(target,'summary.json'),JSON.stringify(summarize(rows)));
}
