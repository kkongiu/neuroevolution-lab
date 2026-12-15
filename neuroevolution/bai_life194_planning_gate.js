'use strict';
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),A=require('node:assert/strict');
const src=fs.readFileSync(path.join(__dirname,'bai_life193_spatial_planning.js'),'utf8');
A.equal(crypto.createHash('sha1').update('blob '+Buffer.byteLength(src)+'\0').update(src).digest('hex'),'9738f92a4e01c4bbf770db2a430e92aba5f7cf45');
const C=new Function('require','__dirname','process',src+'\nreturn {B,P,H,start,trip,h,modes,paired,banks,forecast,observe,visible,planner,forced,simulate};')(require,__dirname,{argv:[]});
const {B,P,H,start,trip,h,modes,paired,banks,forecast,observe,visible,planner,forced}=C;
const arms=['oldest','local36','pooled36','gateLocal','gateSham','gateFixed'],seeds=Array.from({length:64},(_,i)=>234000+i);
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const digest=x=>crypto.createHash('sha256').update(JSON.stringify(x)).digest('hex');
const update=(g,p,y)=>.97*g+.03*((p[0]-y)**2-(p[1]-y)**2);
const active=g=>g>.015;
function simulate(seed,mode,arm){
 if(!arm.startsWith('gate')){const r=C.simulate(seed,mode,arm);return {...r,planned:arm==='oldest'?0:r.voluntary,evidenceUpdates:null,evidence:null};}
 const M=banks(),phase=h(seed,177)%3,dir=(h(seed,178)%2)?1:2;
 let a=start(),i=0,block=0,within=0,base=null,n=0,forcedN=0,voluntary=0,evalDepartures=0,updates=0,warmUpdates=0,nodes=0,planned=0,loss=0;
 let g=0,sham=0,frozen=null,evidenceUpdates=0,decisionEvidence=0;
 const late=[0,0,0],band=[0,0,0];
 while(a.e&&a.t<H){
  if(base===null&&a.t>=1400){base={t:a.t,e:a.e,food:a.food,cost:a.cost,steps:a.steps,spill:a.spill,hash:digest([a,M.map(x=>[...x]),i,block,within]),updates:warmUpdates};frozen=g;}
  let j;
  if(!base){j=(phase+dir*block)%3;if(++within===4+h(seed,block,179)%2){block++;within=0;}}
  else if(evalDepartures%5===0){j=forced(phase,dir,evalDepartures);forcedN++;}
  else{
   const evidence=arm==='gateSham'?sham:arm==='gateFixed'?frozen:g;
   decisionEvidence+=evidence;voluntary++;
   if(active(evidence)){const p=planner(M,visible(a),'local36',seed,i,evalDepartures,phase,dir);j=p.j;nodes+=p.nodes;planned++;}
   else j=B.select(M,visible(a),'oldest',seed,i,null);
  }
  if(base)evalDepartures++;
  const o=visible(a),f=forecast(M,o,j,h(seed,i++,94)%3),b=trip(a,j,H,seed,mode);
  if(f.t<H&&a.e>2*f.d){
   A.equal(b.site,j);const y=b.food-a.food;A.ok(y===0||y===1);
   g=update(g,[f.pred[0],f.pred[1]],y);sham=update(sham,[f.pred[0],f.pred[2]],y);evidenceUpdates++;
   observe(M,f,y);
   if(base){n++;updates++;late[j]++;if(f.t-a.last[j]>=6&&f.t-a.last[j]<=24)band[j]++;loss+=(f.pred[1]-y)**2;}else warmUpdates++;
  }
  a=b;
 }
 A.equal(60+40*a.food-a.cost-a.spill,a.e);
 const live=a.t===H&&a.e>0,net=base?40*(a.food-base.food)-(a.cost-base.cost):0;
 if(base)A.equal(base.e+net-(a.spill-base.spill),a.e);
 A.equal(n,updates);A.equal(n,late.reduce((s,v)=>s+v,0));A.equal(forcedN+voluntary,evalDepartures);
 A.equal(evidenceUpdates,warmUpdates+n);A.ok(planned<=voluntary&&Math.abs(g)<=1&&Math.abs(sham)<=1);if(!planned)A.equal(nodes,0);
 return {seed,mode,arm,live,base,food:a.food,cost:a.cost,steps:a.steps,spill:a.spill,energy:a.e,t:a.t,net,netRate:net/Math.max(1,H-(base?base.t:0)),n,late,band,brier:n?loss/n:null,forced:forcedN,voluntary,evalDepartures,updates,nodes,planned,evidenceUpdates,evidence:{warm:frozen,local:g,sham,decision:voluntary?decisionEvidence/voluntary:null}};
}
function summary(rows){
 A.equal(rows.length,1152);const index=new Map(rows.map(r=>[[r.seed,r.mode,r.arm].join('/'),r]));A.equal(index.size,1152);
 const get=(s,m,a)=>index.get([s,m,a].join('/'));
 const contrast=(a,b,ms)=>paired(seeds.map(s=>avg(ms.map(m=>get(s,m,a).netRate-get(s,m,b).netRate))));
 const groups={};
 for(const m of modes){
  groups[m]={arms:Object.fromEntries(arms.map(a=>{const z=seeds.map(s=>get(s,m,a));return [a,{alive:z.filter(r=>r.live).length,netRate:avg(z.map(r=>r.netRate)),food:avg(z.map(r=>r.food-(r.base?.food||0))),distance:avg(z.map(r=>r.steps-(r.base?.steps||0))),energy:avg(z.map(r=>r.energy)),nodes:avg(z.map(r=>r.nodes)),activation:avg(z.map(r=>r.planned/Math.max(1,r.voluntary))),observations:avg(z.map(r=>r.n)),warmEvidence:a.startsWith('gate')?avg(z.map(r=>r.evidence.warm)):null}];})),
   contrasts:Object.fromEntries(arms.filter(a=>a!=='gateLocal').map(a=>[a,contrast('gateLocal',a,[m])]))};
 }
 const hetero=Object.fromEntries(arms.filter(a=>a!=='gateLocal').map(a=>[a,contrast('gateLocal',a,['stable','reversed'])]));
 const gates={ledger:rows.every(r=>60+40*r.food-r.cost-r.spill===r.energy&&(!r.base||r.base.e+r.net-(r.spill-r.base.spill)===r.energy)),
  commonWarmup:seeds.every(s=>modes.every(m=>arms.every(a=>{const b=get(s,m,a).base;return b&&b.e>0&&b.hash===get(s,m,'oldest').base.hash;}))),
  viable:modes.every(m=>groups[m].arms.gateLocal.alive>=56),
  beatsOldest:hetero.oldest.lo>0,local36NI:hetero.local36.lo>-.05,beatsSham:hetero.gateSham.lo>0,nullNI:groups.null.contrasts.oldest.lo>-.05,
  nullCompute:groups.null.arms.gateLocal.nodes<=.5*groups.null.arms.local36.nodes};
 return {stage:194,worlds:192,records:rows.length,groups,hetero,gates,passed:Object.values(gates).every(Boolean),promotion:false};
}
if(process.argv[2]==='test'){
 A.equal(update(0,[1,0],0),.03);A.equal(update(0,[0,1],0),-.03);A.equal(active(.015),false);A.equal(active(.015001),true);
 const fixture=[];
 for(const m of modes){const ref=simulate(234900,m,'oldest');for(const arm of arms){const x=simulate(234900,m,arm);A.equal(x.base.hash,ref.base.hash);A.deepEqual(x,simulate(234900,m,arm));if(!arm.startsWith('gate')){const {planned,evidenceUpdates,evidence,...r}=x;A.deepEqual(r,C.simulate(234900,m,arm));}fixture.push(x);}}
 A.ok(summary(seeds.flatMap(seed=>fixture.map(x=>({...x,seed})))).gates.commonWarmup);
 console.log('LIFE194: evidence fixture, frozen baseline parity, observed-only updates, common warmup, deterministic replay and ledger passed');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(seed=>modes.flatMap(mode=>arms.map(arm=>simulate(seed,mode,arm))));
 const d=process.argv[3]||'life194-output';fs.mkdirSync(d,{recursive:true});
 fs.writeFileSync(d+'/world-ledgers.json',JSON.stringify(rows));const report=JSON.stringify(summary(rows));fs.writeFileSync(d+'/summary.json',report);console.log(report);
}
