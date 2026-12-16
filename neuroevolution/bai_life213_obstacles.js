'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict');
const S=100,R=.35,pi=Math.PI, avg=x=>x.reduce((s,n)=>s+n,0)/x.length;
const seeds=Array.from({length:64},(_,i)=>253000+i), shapes=['straight','corner','return'],legacyCaps={tight:pi/10,wide:pi/4},legacyArms=['greedy','pivot','cosine','ideal'];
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
function trial(seed,regime,arm){
 const {goal,h,obs}=world(seed,regime);let p=[0,0],heading=h,side=0,len=0,turns=0,contacts=0,detects=0,minGap=Infinity,arrived=false;
 for(let t=1;t<=S;t++){
  const known=obs&&d(p,obs.at)-obs.radius<=sensor?obs:null;
  if(known)detects++;
  const goalHeading=Math.atan2(goal[1]-p[1],goal[0]-p[0]);
  let desired=goalHeading;
  if(arm==='boundary'&&known&&gap(p,goal,known)<.24){
   const away=Math.atan2(p[1]-known.at[1],p[0]-known.at[0]);
   if(!side)side=Math.abs(wrap(away+pi/2-goalHeading))<=Math.abs(wrap(away-pi/2-goalHeading))?1:-1;
   desired=away+side*(d(p,known.at)-known.radius<.42?pi*.35:pi*.62);
  }else side=0;
  let offsets=arm==='fan'&&known?[0,-pi/8,pi/8,-pi/4,pi/4,-pi/2,pi/2]:[0];
  const options=offsets.map(o=>{
   const turn=clamp(wrap(desired+o-heading),C),h2=wrap(heading+turn);
   const length=Math.min(1,d(p,goal))*Math.max(0,Math.cos(wrap(desired+o-h2)));
   const q=[p[0]+length*Math.cos(h2),p[1]+length*Math.sin(h2)];
   return {q,turn,h2,length,safe:gap(p,q,known)>=.12};
  });
  const safe=options.filter(x=>x.safe);
  if(arm==='fan'&&known)safe.sort((a,b)=>d(a.q,goal)-d(b.q,goal)||Math.abs(a.turn)-Math.abs(b.turn));
  const move=safe[0]??{q:p,length:0,turn:options[0].turn,h2:options[0].h2};
  heading=move.h2;turns+=Math.abs(move.turn);
  const physical=gap(p,move.q,obs);
  if(physical<-1e-9)contacts++;
  else{p=move.q;len+=move.length;minGap=Math.min(minGap,physical);}
  if(d(p,goal)<=R){arrived=true;return {seed,regime,arm,t,arrived,len,turns,contacts,detects,minGap:Number.isFinite(minGap)?minGap:null,cost:.5*len+.1*turns};}
 }
 return {seed,regime,arm,t:S+1,arrived,len,turns,contacts,detects,minGap:Number.isFinite(minGap)?minGap:null,cost:.5*len+.1*turns};
}
const paired=xs=>{const mean=avg(xs),h=1.998341*Math.sqrt(xs.reduce((a,x)=>a+(x-mean)**2,0)/63)/8;return{mean,lo:mean-h,hi:mean+h};};
function summarize(rows){
 const ix=new Map(rows.map(r=>[`${r.seed}/${r.regime}/${r.arm}`,r]));A.equal(ix.size,768);A.equal(rows.length,ix.size);
 const get=(s,g,b)=>ix.get(`${s}/${g}/${b}`), fields=['arrived','t','len','contacts','cost'], val=(r,k)=>Number(r[k]);
 const groups=Object.fromEntries(regimes.map(g=>[g,Object.fromEntries(policies.map(b=>[b,Object.fromEntries(fields.map(k=>[k,avg(seeds.map(s=>val(get(s,g,b),k)))]))]))]));
 const effects=Object.fromEntries(['direct','fan'].map(b=>[b,Object.fromEntries(fields.map(k=>[k,paired(seeds.map(s=>avg(regimes.slice(1).map(g=>val(get(s,g,'boundary'),k)-val(get(s,g,b),k)))))]))]));
 const gates={valid:rows.every(r=>r.len<=S+1e-9&&r.turns<=S*C+1e-9&&(r.minGap==null||r.minGap>=-1e-9)),
 clearMatch:seeds.every(s=>policies.every(b=>fields.every(k=>get(s,'clear',b)[k]===get(s,'clear','direct')[k]))),
 clearCompletes:groups.clear.direct.arrived===1,
 noContact:rows.every(r=>r.contacts===0),
 boundaryCompletes:regimes.slice(1).every(g=>groups[g].boundary.arrived>=.95),
 beatsDirect:effects.direct.arrived.lo>0,nearFan:effects.fan.arrived.lo>-.05};
 return {stage:213,records:rows.length,groups,effects,gates,promotion:false};
}
if(process.argv[2]==='test'){
 A.ok(gap([-2,0],[2,0],{at:[0,0],radius:1})<0);
 A.ok(gap([-2,2],[2,2],{at:[0,0],radius:1})>0);
 for(const seed of [253900,253901])for(const g of regimes)for(const b of policies){
  const r=trial(seed,g,b);A.deepEqual(r,trial(seed,g,b));A.ok(r.len<=S&&r.turns<=S*C+1e-9);
  if(g==='clear'){A.ok(r.arrived);A.equal(r.t,trial(seed,g,'direct').t);}
 }
 console.log('LIFE213 swept-segment geometry, replay and no-obstacle fixtures passed');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(s=>regimes.flatMap(g=>policies.map(b=>trial(s,g,b))));
 const target=process.argv[3]||'life213-output';fs.mkdirSync(target,{recursive:true});
 fs.writeFileSync(path.join(target,'world-ledgers.json'),JSON.stringify(rows));fs.writeFileSync(path.join(target,'summary.json'),JSON.stringify(summarize(rows)));
}
