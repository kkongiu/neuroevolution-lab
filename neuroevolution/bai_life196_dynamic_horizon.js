'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict'),crypto=require('node:crypto');
let src=fs.readFileSync(path.join(__dirname,'bai_life195_shift_gate.js'),'utf8');
A.equal(crypto.createHash('sha256').update(src).digest('hex'),'079eea6d9cfe1f8c267bce199877e3fa1b47d258f99702995210a9120ebab3fb');
function once(a,b){A.equal(src.split(a).length,2);src=src.replace(a,b);}
once("let g=0,sham=0','let g=0,fast=0,earlyNet=0","let g=0,sham=0','let g=0,fast=0,shortPlans=0,longPlans=0,earlyNet=0");
const from="if(active(evidence)){const p=planner(M,visible(a),'local36',seed,i,evalDepartures,phase,dir);";
const to='if(active(evidence)){const shorter=arm==="gateShort"||(arm==="gateDynamic"&&!active(fast))||(arm==="gateMixed"&&(h(seed,evalDepartures,19607)%2===0));const p=planner(M,visible(a),shorter?"local24":"local36",seed,i,evalDepartures,phase,dir);if(shorter)shortPlans++;else longPlans++;';
const anchor="replace('a.t>=1400','a.t>=768');";
once(anchor,anchor+'\nreplace('+JSON.stringify(from)+','+JSON.stringify(to)+');');
once("return {seed,mode,arm,live,base,earlyNet,earlyNodes,earlyPlans,earlyChoices,');","return {seed,mode,arm,live,base,earlyNet,earlyNodes,earlyPlans,earlyChoices,shortPlans,longPlans,');");
const {simulate,modes,paired}=new Function('require','__dirname','process',src+'\nreturn {simulate,modes,paired};')(require,__dirname,{argv:[]});
const orig=fs.readFileSync(path.join(__dirname,'bai_life195_shift_gate.js'),'utf8');
const frozen=new Function('require','__dirname','process',orig+'\nreturn {simulate};')(require,__dirname,{argv:[]});
const arms=['gateLocal','gateShort','gateMixed','gateDynamic','gateFast'], seeds=Array.from({length:64},(_,i)=>236000+i);
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const parts=['early','full'];
function summarize(rows){
 const idx=new Map(rows.map(r=>[[r.seed,r.mode,r.arm].join('/'),r]));
 A.equal(rows.length,seeds.length*modes.length*arms.length);A.equal(idx.size,rows.length);
 const get=(s,m,a)=>{const r=idx.get([s,m,a].join('/'));A.ok(r);return r;};
 function contrast(ms,a,part){
  const f=r=>part==='early'?r.earlyNet/384:r.netRate;
  return paired(seeds.map(s=>avg(ms.map(m=>f(get(s,m,'gateDynamic'))-f(get(s,m,a))))));
 }
 const groups=Object.fromEntries(modes.map(m=>[m,{arms:Object.fromEntries(arms.map(a=>{
   const r=seeds.map(s=>get(s,m,a));return [a,{alive:r.filter(x=>x.live).length,netRate:avg(r.map(x=>x.netRate)),
     earlyNetRate:avg(r.map(x=>x.earlyNet/384)),nodes:avg(r.map(x=>x.nodes)),shortPlans:r.reduce((s,x)=>s+x.shortPlans,0),
     longPlans:r.reduce((s,x)=>s+x.longPlans,0)}];
 })),contrasts:Object.fromEntries(arms.filter(a=>a!=='gateDynamic').map(a=>[a,Object.fromEntries(parts.map(k=>[k,contrast([m],a,k)]))]))}]));
 const hetero=['stable','reversed'], d=m=>groups[m].arms.gateDynamic, f=m=>groups[m].arms.gateLocal,
       short=hetero.reduce((s,m)=>s+d(m).shortPlans,0),long=hetero.reduce((s,m)=>s+d(m).longPlans,0);
 const gates={
   ledger:rows.every(r=>60+40*r.food-r.cost-r.spill===r.energy&&r.base&&r.base.e+r.net-(r.spill-r.base.spill)===r.energy&&r.shortPlans+r.longPlans===r.planned),
   commonWarmup:rows.every(r=>r.base?.hash===get(r.seed,r.mode,'gateLocal').base?.hash&&r.base?.t<1152),
   viable:modes.every(m=>d(m).alive>=56),
   twoHorizons:Math.min(short,long)>=.05*(short+long)&&short+long>0,
   shiftVsLong:groups.reversed.contrasts.gateLocal.early.lo>0,
   shiftVsFastNI:groups.reversed.contrasts.gateFast.early.lo>-.05,
   stableNI:groups.stable.contrasts.gateLocal.full.lo>-.05,
   nullNI:groups.null.contrasts.gateLocal.full.lo>-.05,
   mixedBenefit:contrast(hetero,'gateMixed','full').lo>0,
   longCostReduction:avg(hetero.map(m=>d(m).nodes))<=.9*avg(hetero.map(m=>f(m).nodes)),
 };
 return {stage:196,records:rows.length,groups,heterogeneousVsMixed:contrast(hetero,'gateMixed','full'),gates,promotion:false};
}
if(process.argv[2]==='test'){
 for(const m of modes)for(const a of arms){
  const x=simulate(236900,m,a);A.deepEqual(x,simulate(236900,m,a));
  A.equal(x.shortPlans+x.longPlans,x.planned);A.ok(x.base.t<1152);
  if(a==='gateShort')A.equal(x.longPlans,0);
  if(a==='gateLocal'||a==='gateFast'){
   const {shortPlans,longPlans,...r}=x;A.deepEqual(r,frozen.simulate(236900,m,a));A.equal(shortPlans,0);
  }
  A.equal(x.base.hash,frozen.simulate(236900,m,'gateLocal').base.hash);
 }
 A.throws(()=>summarize([]));
 console.log('LIFE196: frozen parity, horizon counters, identical warm-up and deterministic fixtures passed');
}else if(process.argv[2]==='run'){
 const r=seeds.flatMap(s=>modes.flatMap(m=>arms.map(a=>simulate(s,m,a))));
 const out=process.argv[3]||'life196-output';fs.mkdirSync(out,{recursive:true});
 fs.writeFileSync(path.join(out,'world-ledgers.json'),JSON.stringify(r));
 fs.writeFileSync(path.join(out,'summary.json'),JSON.stringify(summarize(r)));
}
