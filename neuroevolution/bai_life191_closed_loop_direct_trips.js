'use strict';
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),A=require('node:assert/strict');
function load(file,sha,expose){
 const s=fs.readFileSync(path.join(__dirname,file),'utf8');
 A.equal(crypto.createHash('sha1').update('blob '+Buffer.byteLength(s)+'\0').update(s).digest('hex'),sha);
 return new Function('require','__dirname','process',s+'\nreturn '+expose+';')(require,__dirname,{argv:[]});
}
const B=load('bai_life190_balanced_direct_probes.js','e418783f3d4959f4e0aa33cfe0f479439b28e3ff','{P,H,start,trip,h,modes,cell,run,paired}');
const C=load('bai_life188_direct_trip_headroom.js','6c723fb55e90eee0201237215e7422b7182ccf08','{choose}');
const {P,H,start,trip,h,modes,cell,paired}=B;
const arms=['local','pooled','sham','localFrozen','oldest','rate','balanced'],seeds=Array.from({length:64},(_,i)=>231000+i);
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
function banks(){return [new Map(),new Map(),new Map()];}
function forecast(M,o,j,q,clock=null){
 const d=Math.abs(P[o.site]-P[j]),t=o.t+d,age=Math.min(8,Math.max(0,Math.floor((t-o.last[j])/4)));
 const keys=[age,j*9+age,q*9+age],cells=M.map((m,i)=>cell(m,keys[i],clock===null?t:clock));
 const p=(cells[0][0]+1)/(cells[0][1]+2),pred=[p,...cells.slice(1).map(c=>(c[0]+4*p)/(c[1]+4))];
 A.ok(pred.every(x=>x>=0&&x<=1));return {d,t,keys,cells,pred};
}
function observe(M,f,y){M.forEach((m,i)=>m.set(f.keys[i],[f.cells[i][0]+y,f.cells[i][1]+1,f.t]));}
function visible(a){return {t:a.t,e:a.e,site:a.site,last:[...a.last]};}
function select(M,o,arm,seed,i,clock){
 if(arm==='oldest'||arm==='rate')return C.choose(o,arm,seed);
 const q=h(seed,i,94)%3,k=arm==='pooled'?0:arm==='sham'?2:1;
 const score=P.map((_,j)=>{const f=forecast(M,o,j,q,clock);return (40*f.pred[k]-2*f.d-6)/(f.d+6);});
 return [0,1,2].sort((j,k)=>score[k]-score[j]||h(seed,o.t,j,143)-h(seed,o.t,k,143))[0];
}
function simulate(seed,mode,arm){
 const M=banks(),phase=h(seed,177)%3,dir=(h(seed,178)%2)?1:2;
 let a=start(),i=0,block=0,within=0,base=null,n=0,loss=0,forced=0,voluntary=0,evalDepartures=0,updates=0,warmUpdates=0,late=[0,0,0],band=[0,0,0];
 const baseHash=()=>crypto.createHash('sha256').update(JSON.stringify([a,M.map(x=>[...x]),i,block,within])).digest('hex');
 while(a.e&&a.t<H){
  if(base===null&&a.t>=1400)base={t:a.t,e:a.e,food:a.food,cost:a.cost,steps:a.steps,spill:a.spill,hash:baseHash(),updates:warmUpdates};
  let j;
  if(!base||arm==='balanced'){
   j=(phase+dir*block)%3;
   if(++within===4+h(seed,block,179)%2){block++;within=0;}
  }else if(evalDepartures%5===0){j=(phase+dir*Math.floor(evalDepartures/5))%3;forced++;}
  else{j=select(M,visible(a),arm,seed,i,arm==='localFrozen'?base.t:null);voluntary++;}
  if(base)evalDepartures++;
  const q=h(seed,i++,94)%3,o=visible(a),f=forecast(M,o,j,q,base&&arm==='localFrozen'?base.t:null);
  const b=trip(a,j,H,seed,mode);
  if(f.t<H&&a.e>2*f.d){
   A.equal(b.site,j);const y=b.food-a.food;A.ok(y===0||y===1);
   if(base){n++;late[j]++;if(f.t-a.last[j]>=6&&f.t-a.last[j]<=24)band[j]++;
    const k=arm==='pooled'?0:arm==='sham'?2:1;loss+=(f.pred[k]-y)**2;
    if(arm!=='localFrozen'){observe(M,f,y);updates++;}
   }else{observe(M,f,y);warmUpdates++;}
  }
  a=b;
 }
 A.equal(60+40*a.food-a.cost-a.spill,a.e);
 const live=a.t===H&&a.e>0,net=base?40*(a.food-base.food)-(a.cost-base.cost):0;
 if(base)A.equal(base.e+net-(a.spill-base.spill),a.e);
 A.equal(n,late.reduce((s,v)=>s+v,0));A.ok(band.every((v,j)=>v<=late[j]));
 A.equal(updates,arm==='localFrozen'?0:n);
 if(base&&arm!=='balanced')A.equal(forced+voluntary,evalDepartures);
 return {seed,mode,arm,live,base,food:a.food,cost:a.cost,steps:a.steps,spill:a.spill,energy:a.e,t:a.t,net,netRate:net/Math.max(1,H-(base?base.t:0)),n,late,band,brier:n?loss/n:null,forced,voluntary,evalDepartures,updates};
}
function summary(rows){
 A.equal(rows.length,1344);A.equal(new Set(rows.map(r=>[r.seed,r.mode,r.arm].join('/'))).size,1344);
 const groups={},get=(seed,mode,arm)=>rows.find(r=>r.seed===seed&&r.mode===mode&&r.arm===arm);
 const contrast=(a,b,ms)=>paired(seeds.map(seed=>avg(ms.map(m=>get(seed,m,a).netRate-get(seed,m,b).netRate))));
 for(const mode of modes){
  const rr=rows.filter(r=>r.mode===mode);
  groups[mode]={arms:Object.fromEntries(arms.map(arm=>{const z=rr.filter(r=>r.arm===arm);return [arm,{alive:z.filter(r=>r.live).length,netRate:avg(z.map(r=>r.netRate)),food:avg(z.map(r=>r.food-(r.base?.food||0))),distance:avg(z.map(r=>r.steps-(r.base?.steps||0))),energy:avg(z.map(r=>r.energy)),observations:avg(z.map(r=>r.n)),brier:z.every(r=>r.brier!==null)?avg(z.map(r=>r.brier)):null,forced:avg(z.map(r=>r.forced)),coverage:z.filter(r=>r.n>=50&&r.late.every(x=>x>=6)).length}];})),contrasts:Object.fromEntries(arms.filter(a=>a!=='local').map(a=>[a,contrast('local',a,[mode])]))};
 }
 const hetero=Object.fromEntries(arms.filter(a=>a!=='local').map(a=>[a,contrast('local',a,['stable','reversed'])]));
 const gates={ledger:true,commonWarmup:seeds.every(seed=>modes.every(m=>{const a=arms.map(k=>get(seed,m,k).base);return a.every(x=>x&&x.e>0&&x.hash===a[0].hash);})),
  viability:modes.every(m=>groups[m].arms.local.alive>=56),stableVsPooled:groups.stable.contrasts.pooled.lo>0,reversedVsPooled:groups.reversed.contrasts.pooled.lo>0,
  heteroVsSham:hetero.sham.lo>0,heteroVsOldest:hetero.oldest.lo>0,nullNI:groups.null.contrasts.pooled.lo>-.05};
 return {stage:191,worlds:192,records:rows.length,groups,hetero,gates,passed:Object.values(gates).every(Boolean),promotion:false};
}
if(process.argv[2]==='test'){
 const M=banks(),o=visible(start()),f=forecast(M,o,1,0);A.equal(f.pred[0],.5);observe(M,f,1);A.ok(forecast(M,o,1,0).pred[1]>.5);
 const hidden=start(),alt={...hidden,ready:[999,0,1],count:[100,2,9]};A.deepEqual(visible(hidden),visible(alt));A.equal(select(M,visible(hidden),'local',231900,0,null),select(M,visible(alt),'local',231900,0,null));
 for(const seed of [231900,231901])for(const mode of modes){
  const old=B.run(seed,mode),bal=simulate(seed,mode,'balanced');A.equal(bal.food,old.food);A.equal(bal.cost,old.cost);A.equal(bal.n,old.n);A.deepEqual(bal.late,old.late);A.deepEqual(bal.band,old.band);
  for(const arm of arms){const x=simulate(seed,mode,arm);A.deepEqual(x,simulate(seed,mode,arm));A.equal(x.base.hash,bal.base.hash);}
 }
 const fixture=modes.flatMap(mode=>arms.map(arm=>simulate(231900,mode,arm)));A.ok(summary(seeds.flatMap(seed=>fixture.map(x=>({...x,seed})))).gates.commonWarmup);
 console.log('LIFE191 pass: frozen predictor, shared warmup, balanced parity, observation boundary, deterministic replay and ledger');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(seed=>modes.flatMap(mode=>arms.map(arm=>simulate(seed,mode,arm))));
 const d=process.argv[3]||'life191-output';fs.mkdirSync(d,{recursive:true});fs.writeFileSync(d+'/world-ledgers.json',JSON.stringify(rows));const report=JSON.stringify(summary(rows));fs.writeFileSync(d+'/summary.json',report);console.log(report);
}
