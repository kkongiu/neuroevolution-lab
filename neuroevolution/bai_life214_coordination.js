'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict');
const S=100,R=.35,pi=Math.PI, avg=x=>x.reduce((s,n)=>s+n,0)/x.length;
const seeds=Array.from({length:64},(_,i)=>254000+i), shapes=['straight','corner','return'],legacyCaps={tight:pi/10,wide:pi/4},legacyArms=['greedy','pivot','cosine','ideal'];
const clamp=(v,b)=>Math.max(-b,Math.min(v,b)), wrap=v=>Math.atan2(Math.sin(v),Math.cos(v));
function mix(n){n|=0;n=Math.imul(n^(n>>>16),0x21f0aaad);n=Math.imul(n^(n>>>15),0x735a2d97);return (n^(n>>>15))>>>0;}
const regimes=['clear','center','offset','large'], policies=['direct','fan','boundary'], C=pi/4,sensor=5;
const d=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
function world(seed,regime){
 let i=0; const u=()=>mix(seed+Math.imul(++i,0x9e3779b9))/4294967296;
 const a=2*pi*u(), x=6+2*u(), side=u()<.5?-1:1, noise=u()-.5;
 const rotate=([x,y])=>[x*Math.cos(a)-y*Math.sin(a),x*Math.sin(a)+y*Math.cos(a)];
 return {goal:rotate([15,0]),h:a+.8*noise,obs:regime==='clear'?null:{at:rotate([x,regime==='offset'?side*(1.15+.2*noise):.3*noise]),radius:regime==='large'?2.8:1.75}};
}
function gap(p,q,obs){
 if(!obs)return Infinity;
 const v=q.map((x,i)=>x-p[i]), z=obs.at.map((x,i)=>x-p[i]),s=v[0]*v[0]+v[1]*v[1];
 const t=s?Math.max(0,Math.min(1,(v[0]*z[0]+v[1]*z[1])/s)):0;
 return d(obs.at,p.map((x,i)=>x+t*v[i]))-obs.radius;
}
const cases=['clear','center','large'], conditions=['steady','flicker'], arms=['integrated','noMemory','fixedMotor','fanControl'];
function runTrial(seed,regime,condition,arm){
 const {goal,h,obs}=world(seed,regime);
 const search=goal.map(x=>x*11/15);
 const phase=mix(seed^0x5f218ba1)%8;
 const weak=.40+.18*(mix(seed^0x2a7660b1)/4294967296);
 let p=[0,0],heading=h,side=0,len=0,commands=0,contacts=0,seen=0,recalls=0,updates=0,estimate=1,last=null,maxCommand=0;
 for(let t=1;t<=S;t++){
  const gain=condition==='flicker'&&t>=9?weak:1;
  const known=obs&&d(p,obs.at)-obs.radius<=sensor?obs:null;
  const sees=d(p,goal)<=8+1e-9&&(condition==='steady'||(t+phase)%8<2);
  if(sees){last={xy:goal,t};seen++;}
  const recalled=!sees&&last!==null&&arm!=='noMemory';
  if(recalled)recalls++;
  const destination=sees||recalled?last.xy:search;
  const angle=Math.atan2(destination[1]-p[1],destination[0]-p[0]);
  let desired=angle;
  if(arm!=='fanControl'&&known&&gap(p,destination,known)<.24){
   const away=Math.atan2(p[1]-known.at[1],p[0]-known.at[0]);
   if(!side)side=Math.abs(wrap(away+pi/2-angle))<=Math.abs(wrap(away-pi/2-angle))?1:-1;
   desired=away+side*(d(p,known.at)-known.radius<.55?pi*.35:pi*.62);
  }else side=0;
  let offsets=arm==='fanControl'&&known?[0,-pi/8,pi/8,-pi/4,pi/4,-pi/2,pi/2]:[0];
  const pred=arm==='fixedMotor'?1:estimate;
  const options=offsets.map(o=>{
   const err=wrap(desired+o-heading),cmd=clamp(err/pred,C),forecast=wrap(heading+pred*cmd);
   const length=Math.min(1,d(p,destination))*Math.max(0,Math.cos(wrap(err-pred*cmd)));
   const mid=heading+.69*cmd;
   const safe=gap(p,[p[0]+length*Math.cos(mid),p[1]+length*Math.sin(mid)],known)>=.12+.31*Math.abs(cmd)*length;
   return {cmd,length,safe,predicted:[p[0]+length*Math.cos(forecast),p[1]+length*Math.sin(forecast)]};
  });
  const safe=options.filter(x=>x.safe);
  if(arm==='fanControl'&&known)safe.sort((a,b)=>d(a.predicted,destination)-d(b.predicted,destination));
  const move=safe[0]??{cmd:options[0].cmd,length:0};
  const before=heading;heading=wrap(heading+gain*move.cmd);commands+=Math.abs(move.cmd);maxCommand=Math.max(maxCommand,Math.abs(move.cmd));
  const q=[p[0]+move.length*Math.cos(heading),p[1]+move.length*Math.sin(heading)];
  if(gap(p,q,obs)<-1e-9)contacts++;
  else{p=q;len+=move.length;}
  if(arm!=='fixedMotor'&&Math.abs(move.cmd)>=.05){
   estimate=Math.max(.2,Math.min(1.2,.5*estimate+.5*wrap(heading-before)/move.cmd));updates++;
  }
  if(d(p,goal)<=R)return result(t,true);
 }
 return result(S+1,false);
 function result(t,arrived){return {seed,regime,condition,arm,t,arrived,len,commands,cost:.5*len+.1*commands,contacts,seen,recalls,updates,maxCommand};}
}
const paired=xs=>{const mean=avg(xs),h=1.998341*Math.sqrt(xs.reduce((a,x)=>a+(x-mean)**2,0)/63)/8;return{mean,lo:mean-h,hi:mean+h};};
function summarize(rows){
 const ix=new Map(rows.map(r=>[`${r.seed}/${r.regime}/${r.condition}/${r.arm}`,r]));A.equal(ix.size,1536);A.equal(rows.length,ix.size);
 const get=(s,g,c,b)=>ix.get(`${s}/${g}/${c}/${b}`), fields=['arrived','t','len','contacts','cost','recalls','updates'], val=(r,k)=>Number(r[k]);
 const groups=Object.fromEntries(conditions.map(c=>[c,Object.fromEntries(cases.map(g=>[g,Object.fromEntries(arms.map(b=>[b,Object.fromEntries(fields.map(k=>[k,avg(seeds.map(s=>val(get(s,g,c,b),k)))]))]))]))]));
 const effects=Object.fromEntries(conditions.map(c=>[c,Object.fromEntries(arms.slice(1).map(b=>[b,Object.fromEntries(fields.map(k=>[k,paired(seeds.map(s=>avg(cases.map(g=>val(get(s,g,c,'integrated'),k)-val(get(s,g,c,b),k)))))]))]))]));
 const gates={valid:rows.every(r=>r.maxCommand<=C+1e-9&&r.len<=S+1e-9&&r.recalls<=S&&(r.recalls===0||r.seen>0)),
 safe:rows.every(r=>r.contacts===0),steadyCompletes:cases.every(g=>groups.steady[g].integrated.arrived>=.95),
 flickerCompletes:cases.every(g=>groups.flicker[g].integrated.arrived>=.90),
 beatsNoMemory:effects.flicker.noMemory.arrived.lo>0,
 motorTime:effects.flicker.fixedMotor.t.hi<0,
 fanNoninferior:effects.flicker.fanControl.arrived.lo>-.05};
 return {stage:214,records:rows.length,groups,effects,gates,promotion:false};
}
if(process.argv[2]==='test'){
 for(const seed of [254900,254901])for(const g of cases)for(const c of conditions)for(const b of arms){
  const r=runTrial(seed,g,c,b);A.deepEqual(r,runTrial(seed,g,c,b));A.ok(r.len<=S&&r.maxCommand<=C+1e-9);
  if(b==='noMemory')A.equal(r.recalls,0);
  if(b==='fixedMotor')A.equal(r.updates,0);
 }
 console.log('LIFE214 deterministic replay, disabled-component and actuator-limit fixtures passed');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(s=>cases.flatMap(g=>conditions.flatMap(c=>arms.map(b=>runTrial(s,g,c,b)))));
 const target=process.argv[3]||'life214-output';fs.mkdirSync(target,{recursive:true});
 fs.writeFileSync(path.join(target,'world-ledgers.json'),JSON.stringify(rows));fs.writeFileSync(path.join(target,'summary.json'),JSON.stringify(summarize(rows)));
}
