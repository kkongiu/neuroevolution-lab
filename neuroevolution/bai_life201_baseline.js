'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict'),crypto=require('node:crypto');
const source=fs.readFileSync(path.join(__dirname,'bai_life200_holdout_2d.js'),'utf8');
A.equal(crypto.createHash('sha1').update('blob '+Buffer.byteLength(source)+'\0').update(source).digest('hex'),'6c8ba8bb116391b6c20c14f9599306c88051e48c');
const F=new Function('require','__dirname','process',source+'\nreturn {bench,ls,modes,paired};')(require,__dirname,{argv:[]});
const {bench,ls,modes,paired}=F;
const arms=['direct','directFixed','directFrozen','directNoCue','oldest','integrated','oracle'],seeds=Array.from({length:64},(_,i)=>241000+i);
const avg=x=>x.reduce((s,n)=>s+n,0)/x.length;
const simulate=(s,l,m,a,mirror=1)=>bench.simulate(s,l,m,a,mirror);
function physical(r){return Math.abs(44+12*r.food-r.spend-r.loss-r.energy)<1e-7&&r.maxStep<=1+1e-8&&r.maxStep>=0&&Number.isFinite(r.net);}
function summary(rows){
 const idx=new Map(rows.map(r=>[[r.seed,r.layout,r.mode,r.arm].join('/'),r]));
 A.equal(rows.length,3584);A.equal(idx.size,3584);
 const get=(s,l,m,a)=>{const r=idx.get([s,l,m,a].join('/'));A.ok(r);return r;};
 const challenge=modes.filter(m=>m!=='null'),shift=['doubleShift','dropout'];
 const cmp=(ms,b,key='net')=>paired(seeds.map(s=>avg(ls.flatMap(l=>ms.map(m=>Number(get(s,l,m,'direct')[key])-Number(get(s,l,m,b)[key]))))));
 const effects=Object.fromEntries(arms.slice(1).map(a=>[a,{net:cmp(challenge,a),null:cmp(['null'],a),early:cmp(shift,a,'early'),survival:cmp(challenge,a,'alive'),low:cmp(challenge,a,'low'),distance:cmp(challenge,a,'steps'),empty:cmp(challenge,a,'empty'),nodes:cmp(challenge,a,'nodes')}]));
 const groups=Object.fromEntries(ls.flatMap(l=>modes.map(m=>[l+'/'+m,Object.fromEntries(arms.map(a=>{
  const z=seeds.map(s=>get(s,l,m,a));
  return [a,{alive:z.filter(r=>r.alive).length,...Object.fromEntries(['net','early','low','steps','empty','nodes','cues','energy','food','planned','decisions'].map(k=>[k,avg(z.map(r=>r[k]))]))}];
 }))])));
 const gates={ledgerSpeed:rows.every(physical),commonScout:rows.every(r=>r.warm&&r.warm.energy>0&&JSON.stringify(r.warm)===JSON.stringify(get(r.seed,r.layout,r.mode,'oldest').warm)),
 viability:Object.values(groups).every(g=>g.direct.alive>=56&&g.oracle.alive>=56),
 beatsIntegrated:effects.integrated.net.lo>0,beatsFixed:effects.directFixed.net.lo>0,nullNI:effects.oldest.null.lo>-.05,survivalNI:effects.oldest.survival.lo>-.05,stressNI:effects.oldest.low.hi<5};
 return {stage:201,records:rows.length,seedLayoutRegimeCells:512,independentSeeds:64,groups,effects,gates,passed:Object.values(gates).every(Boolean),incumbent:'direct',promotion:false,originalEcologyTested:false};
}
if(process.argv[2]==='test'){
 const fixture=[];
 for(const s of [241900,241901])for(const l of ls)for(const m of modes){
  const rs=arms.map(a=>simulate(s,l,m,a));
  for(const r of rs){A.deepEqual(r,bench.simulate(s,l,m,r.arm));A.deepEqual(r,simulate(s,l,m,r.arm,-1));A.deepEqual(r.warm,rs[0].warm);A.ok(physical(r));}
  A.equal(rs.find(r=>r.arm==='directNoCue').cues,0);A.equal(rs.find(r=>r.arm==='direct').planned,0);
  A.equal(rs.find(r=>r.arm==='directFrozen').planned,0);
  if(s===241900)fixture.push(...rs);
 }
 A.ok(summary(seeds.flatMap(seed=>fixture.map(r=>({...r,seed})))).gates.commonScout);
 console.log('LIFE201: pinned baseline, fresh seeds, deterministic mirror, matched scouting, physical ledger and ablation fixtures passed');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(s=>ls.flatMap(l=>modes.flatMap(m=>arms.map(a=>simulate(s,l,m,a)))));
 const p=process.argv[3]||'life201-output';fs.mkdirSync(p,{recursive:true});
 fs.writeFileSync(p+'/world-ledgers.json',JSON.stringify(rows));const report=JSON.stringify(summary(rows));fs.writeFileSync(p+'/summary.json',report);console.log(report);
}
