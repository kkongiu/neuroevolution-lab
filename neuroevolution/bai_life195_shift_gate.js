'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict'),crypto=require('node:crypto');
let src=fs.readFileSync(path.join(__dirname,'bai_life194_planning_gate.js'),'utf8');
A.equal(crypto.createHash('sha256').update(src).digest('hex'),'b1fd9b91589ecb0904ff71e8dca2773d94f2209dafd6be1a04c9e440f2315f2c');
function replace(a,b){A.equal(src.split(a).length,2);src=src.replace(a,b);}
replace('a.t>=1400','a.t>=768');
replace('let g=0,sham=0','let g=0,fast=0,earlyNet=0,earlyNodes=0,earlyPlans=0,earlyChoices=0,sham=0');
replace("const evidence=arm==='gateSham'?sham:arm==='gateFixed'?frozen:g;", "const early=a.t>=1152&&a.t<1536; if(early)earlyChoices++; const evidence=arm==='gateFast'?fast:arm==='gateAgree'?Math.min(g,fast):arm==='gateFixed'?frozen:g;");
replace('nodes+=p.nodes;planned++;','nodes+=p.nodes;planned++;if(early){earlyNodes+=p.nodes;earlyPlans++;}');
replace('g=update(g,[f.pred[0],f.pred[1]],y);','g=update(g,[f.pred[0],f.pred[1]],y);fast=.88*fast+.12*((f.pred[0]-y)**2-(f.pred[1]-y)**2);');
replace('  a=b;','  if(a.t>=1152&&a.t<1536)earlyNet+=40*(b.food-a.food)-(b.cost-a.cost);\n  a=b;');
replace('return {seed,mode,arm,live,base,','return {seed,mode,arm,live,base,earlyNet,earlyNodes,earlyPlans,earlyChoices,');
const {simulate,modes,paired}=new Function('require','__dirname','process',src+'\nreturn {simulate,modes,paired};')(require,__dirname,{argv:[]});
const arms=['gateLocal','gateFast','gateAgree','gateFixed'],seeds=Array.from({length:64},(_,i)=>235000+i);
const avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
function summarize(rows){
 const idx=new Map(rows.map(r=>[`${r.seed}/${r.mode}/${r.arm}`,r]));
 A.equal(rows.length,seeds.length*modes.length*arms.length);A.equal(idx.size,rows.length);
 const get=(s,m,a)=>{const r=idx.get(`${s}/${m}/${a}`);A.ok(r);return r;};
 const groups=Object.fromEntries(modes.map(m=>{
  const by=Object.fromEntries(arms.map(a=>[a,seeds.map(s=>get(s,m,a))]));
  const contrasts=Object.fromEntries(arms.filter(a=>a!=='gateAgree').map(a=>[a,{
   early:paired(seeds.map(s=>(get(s,m,'gateAgree').earlyNet-get(s,m,a).earlyNet)/384)),
   full:paired(seeds.map(s=>get(s,m,'gateAgree').netRate-get(s,m,a).netRate))}]));
  return [m,{contrasts,arms:Object.fromEntries(arms.map(a=>[a,{
   alive:by[a].filter(r=>r.live).length, earlyNetRate:avg(by[a].map(r=>r.earlyNet/384)),
   earlyChoices:avg(by[a].map(r=>r.earlyChoices)),earlyPlanningRate:avg(by[a].map(r=>r.earlyPlans/Math.max(1,r.earlyChoices))),
   earlyNodes:avg(by[a].map(r=>r.earlyNodes)),nodes:avg(by[a].map(r=>r.nodes)),netRate:avg(by[a].map(r=>r.netRate))}]))}];
 }));
 const gates={
   ledger:rows.every(r=>60+40*r.food-r.cost-r.spill===r.energy&&r.base&&r.base.e+r.net-(r.spill-r.base.spill)===r.energy),
   commonWarmup:rows.every(r=>r.base?.hash===get(r.seed,r.mode,'gateLocal').base?.hash&&r.base?.t<1152),
   viable:modes.every(m=>groups[m].arms.gateAgree.alive>=56),
   shiftVsSlow:groups.reversed.contrasts.gateLocal.early.lo>0,
   shiftVsFrozen:groups.reversed.contrasts.gateFixed.early.lo>0,
   shiftVsFastNI:groups.reversed.contrasts.gateFast.early.lo>-.05,
   stableNI:groups.stable.contrasts.gateLocal.full.lo>-.05,
   nullNI:groups.null.contrasts.gateLocal.full.lo>-.05,
   nullNodes:groups.null.arms.gateAgree.nodes<=groups.null.arms.gateLocal.nodes,
 };
 return {stage:195,records:rows.length,groups,gates,promotion:false};
}
if(process.argv[2]==='test'){
 for(const m of modes){
  const r=simulate(235900,m,'gateLocal');
  for(const a of arms){const x=simulate(235900,m,a);A.ok(x.base.t<1152);A.equal(x.base.hash,r.base.hash);A.deepEqual(x,simulate(235900,m,a));A.ok(x.earlyChoices>0&&x.earlyPlans<=x.earlyChoices&&x.earlyNodes<=x.nodes);}
 }
 A.throws(()=>summarize([]));
 console.log('LIFE195: deterministic fixtures, common pre-shift warm-up and outcome-only evidence verified');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(s=>modes.flatMap(m=>arms.map(a=>simulate(s,m,a))));
 const out=process.argv[3]||'life195-output';fs.mkdirSync(out,{recursive:true});
 fs.writeFileSync(path.join(out,'world-ledgers.json'),JSON.stringify(rows));fs.writeFileSync(path.join(out,'summary.json'),JSON.stringify(summarize(rows)));
}
