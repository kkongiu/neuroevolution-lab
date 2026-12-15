'use strict';
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),A=require('node:assert/strict');
const src=fs.readFileSync(path.join(__dirname,'bai_life191_closed_loop_direct_trips.js'),'utf8');
A.equal(crypto.createHash('sha1').update('blob '+Buffer.byteLength(src)+'\0').update(src).digest('hex'),'214df27d30fa7456704f3f1fcbc6344ccbe857bc');
const B=new Function('require','__dirname','process',src+'\nreturn {P,H,start,trip,h,modes,paired,banks,forecast,observe,visible,select,simulate};')(require,__dirname,{argv:[]});
const {P,H,start,trip,h,modes,paired,banks,forecast,observe,visible}=B;
const arms=['local','pooled','oldest','local24','local36','pooled36','sham36'],seeds=Array.from({length:64},(_,i)=>233000+i);
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const digest=x=>crypto.createHash('sha256').update(JSON.stringify(x)).digest('hex');
const forced=(phase,dir,i)=>(phase+dir*Math.floor(i/5))%3;
function imagined(o,j,y,end){
 const d=Math.abs(P[o.site]-P[j]),n=Math.min(d,end-o.t),travel=Math.min(o.e,2*n);
 let t=o.t+Math.min(n,Math.ceil(o.e/2)),e=o.e-travel,net=-travel,last=[...o.last],site=o.site;
 if(!e||t>=end)return {state:{t,e,site,last},net,dead:e===0};
 A.equal(n,d);site=j;
 if(y){last[j]=t;e=Math.min(160,e+40);net+=40;}
 const dwell=Math.min(6,end-t,e);e-=dwell;t+=dwell;net-=dwell;
 return {state:{t,e,site,last},net,dead:e===0};
}
function planner(M,o,arm,seed,ordinal,evalI,phase,dir){
 const horizon=arm.endsWith('24')?24:36,end=Math.min(H,o.t+horizon),kind=arm.startsWith('pooled')?0:arm.startsWith('sham')?2:1;
 let nodes=0;const cache=new Map();
 function value(s,i,k){
  if(s.t>=end)return 0;
  const key=[s.t,s.e,s.site,...s.last,i,k].join('/');
  if(cache.has(key))return cache.get(key);
  const options=k%5===0?[forced(phase,dir,k)]:[0,1,2];
  const v=Math.max(...options.map(j=>q(s,j,i,k)));cache.set(key,v);return v;
 }
 function q(s,j,i,k){
  nodes++;
  const f=forecast(M,s,j,h(seed,i,94)%3);
  const a=imagined(s,j,0,end);
  const finish=r=>r.net+(r.dead?-100:r.state.t<end?value(r.state,i+1,k+1):0);
  if(f.t>=end||s.e<=2*f.d)return finish(a);
  const p=f.pred[kind],b=imagined(s,j,1,end);
  return (1-p)*finish(a)+p*finish(b);
 }
 const scores=P.map((_,j)=>q(o,j,ordinal,evalI));
 A.ok(scores.every(Number.isFinite));
 const j=[0,1,2].sort((a,b)=>scores[b]-scores[a]||h(seed,o.t,a,143)-h(seed,o.t,b,143))[0];
 return {j,nodes,scores};
}
function simulate(seed,mode,arm){
 if(['local','pooled','oldest'].includes(arm))return {...B.simulate(seed,mode,arm),nodes:0};
 const M=banks(),phase=h(seed,177)%3,dir=(h(seed,178)%2)?1:2;
 let a=start(),i=0,block=0,within=0,base=null,n=0,forcedN=0,voluntary=0,evalDepartures=0,updates=0,warmUpdates=0,nodes=0;
 const kind=arm.startsWith('pooled')?0:arm.startsWith('sham')?2:1;
 let loss=0;const late=[0,0,0],band=[0,0,0];
 while(a.e&&a.t<H){
  if(base===null&&a.t>=1400)base={t:a.t,e:a.e,food:a.food,cost:a.cost,steps:a.steps,spill:a.spill,hash:digest([a,M.map(x=>[...x]),i,block,within]),updates:warmUpdates};
  let j;
  if(!base){j=(phase+dir*block)%3;if(++within===4+h(seed,block,179)%2){block++;within=0;}}
  else if(evalDepartures%5===0){j=forced(phase,dir,evalDepartures);forcedN++;}
  else{const p=planner(M,visible(a),arm,seed,i,evalDepartures,phase,dir);j=p.j;nodes+=p.nodes;voluntary++;}
  if(base)evalDepartures++;
  const o=visible(a),f=forecast(M,o,j,h(seed,i++,94)%3),b=trip(a,j,H,seed,mode);
  if(f.t<H&&a.e>2*f.d){
   A.equal(b.site,j);const y=b.food-a.food;A.ok(y===0||y===1);observe(M,f,y);
   if(base){n++;updates++;late[j]++;if(f.t-a.last[j]>=6&&f.t-a.last[j]<=24)band[j]++;loss+=(f.pred[kind]-y)**2;}else warmUpdates++;
  }
  a=b;
 }
 A.equal(60+40*a.food-a.cost-a.spill,a.e);
 const live=a.t===H&&a.e>0,net=base?40*(a.food-base.food)-(a.cost-base.cost):0;
 if(base)A.equal(base.e+net-(a.spill-base.spill),a.e);
 A.equal(n,updates);A.equal(n,late.reduce((s,v)=>s+v,0));A.equal(forcedN+voluntary,evalDepartures);
 return {seed,mode,arm,live,base,food:a.food,cost:a.cost,steps:a.steps,spill:a.spill,energy:a.e,t:a.t,net,netRate:net/Math.max(1,H-(base?base.t:0)),n,late,band,brier:n?loss/n:null,forced:forcedN,voluntary,evalDepartures,updates,nodes};
}
function summary(rows){
 A.equal(rows.length,1344);const index=new Map(rows.map(r=>[[r.seed,r.mode,r.arm].join('/'),r]));A.equal(index.size,1344);
 const get=(s,m,a)=>index.get([s,m,a].join('/'));
 const contrast=(a,b,ms)=>paired(seeds.map(s=>avg(ms.map(m=>get(s,m,a).netRate-get(s,m,b).netRate))));
 const groups={};
 for(const m of modes){
  groups[m]={arms:Object.fromEntries(arms.map(a=>{const z=seeds.map(s=>get(s,m,a));return [a,{alive:z.filter(r=>r.live).length,netRate:avg(z.map(r=>r.netRate)),food:avg(z.map(r=>r.food-(r.base?.food||0))),distance:avg(z.map(r=>r.steps-(r.base?.steps||0))),energy:avg(z.map(r=>r.energy)),nodes:avg(z.map(r=>r.nodes)),observations:avg(z.map(r=>r.n))}];})),
   contrasts:Object.fromEntries(arms.filter(a=>a!=='local36').map(a=>[a,contrast('local36',a,[m])]))};
 }
 const hetero=Object.fromEntries(arms.filter(a=>a!=='local36').map(a=>[a,contrast('local36',a,['stable','reversed'])]));
 const gates={ledger:rows.every(r=>60+40*r.food-r.cost-r.spill===r.energy&&(!r.base||r.base.e+r.net-(r.spill-r.base.spill)===r.energy)),
  commonWarmup:seeds.every(s=>modes.every(m=>arms.every(a=>{const b=get(s,m,a).base;return b&&b.e>0&&b.hash===get(s,m,'local').base.hash;}))),
  viable:modes.every(m=>groups[m].arms.local36.alive>=56),
  beatsLocal:hetero.local.lo>0,beatsOldest:hetero.oldest.lo>0,beatsPooled36:hetero.pooled36.lo>0,beatsSham36:hetero.sham36.lo>0,nullNI:groups.null.contrasts.oldest.lo>-.05};
 return {stage:193,worlds:192,records:rows.length,groups,hetero,gates,passed:Object.values(gates).every(Boolean),promotion:false};
}
if(process.argv[2]==='test'){
 const o={t:0,e:60,site:1,last:[-48,-48,-48]},r=imagined(o,2,1,36);A.equal(r.state.t,15);A.equal(r.state.e,76);A.equal(r.net,16);
 A.deepEqual(imagined(o,2,1,5),{state:{t:5,e:50,site:1,last:[-48,-48,-48]},net:-10,dead:false});
 A.equal(imagined({...o,e:3},2,1,36).dead,true);A.equal(imagined({...o,e:3},2,1,36).state.t,2);
 const M=banks(),hash=digest(M.map(x=>[...x]));const p=planner(M,o,'local36',233900,0,1,0,1);A.ok(p.nodes>0);A.equal(digest(M.map(x=>[...x])),hash);
 A.deepEqual(p,planner(M,visible({...start(),ready:[999,0,7],count:[99,0,1]}),'local36',233900,0,1,0,1));
 const fixture=[];
 for(const m of modes){const ref=simulate(233900,m,'local');for(const arm of arms){const x=simulate(233900,m,arm);A.equal(x.base.hash,ref.base.hash);A.deepEqual(x,simulate(233900,m,arm));if(['local','pooled','oldest'].includes(arm))A.deepEqual(x,{...B.simulate(233900,m,arm),nodes:0});fixture.push(x);}}
 A.ok(summary(seeds.flatMap(seed=>fixture.map(x=>({...x,seed})))).gates.commonWarmup);
 console.log('LIFE193: imagined trip accounting, frozen parity, hidden-state boundary, model immutability, shared warmup and deterministic replay passed');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(seed=>modes.flatMap(mode=>arms.map(arm=>simulate(seed,mode,arm))));
 const d=process.argv[3]||'life193-output';fs.mkdirSync(d,{recursive:true});
 fs.writeFileSync(d+'/world-ledgers.json',JSON.stringify(rows));const report=JSON.stringify(summary(rows));fs.writeFileSync(d+'/summary.json',report);console.log(report);
}
