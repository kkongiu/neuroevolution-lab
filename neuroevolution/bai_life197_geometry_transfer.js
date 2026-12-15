'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict'),crypto=require('node:crypto');
const files={
 185:['closed_loop_choice','a2809355ffb157a7c8cdb78f0e83ce38e673c490bb998d7186db794140281d28'],
 188:['direct_trip_headroom','ba450bb59a981dc3d1702e34329541fe9c54be144721890451abaea47bcbbeb1'],
 190:['balanced_direct_probes','f0f44aa82f293bc2bb83fac99a01f09c8b79ceb4ce6410203e6ead8fa7112596'],
 191:['closed_loop_direct_trips','2f78e38461707b1ee0ed7f4d6bb19798143c7ee1a048597907a178f52005c7cc'],
 193:['spatial_planning','81130fb63fef9862067b0cfb0ca56b7b8d2cb8c99fada7e9a5196d038c540281'],
 194:['planning_gate','b1fd9b91589ecb0904ff71e8dca2773d94f2209dafd6be1a04c9e440f2315f2c'],
 195:['shift_gate','079eea6d9cfe1f8c267bce199877e3fa1b47d258f99702995210a9120ebab3fb'],
};
const sha=s=>crypto.createHash('sha256').update(s).digest('hex');
const git=s=>crypto.createHash('sha1').update('blob '+Buffer.byteLength(s)+'\0').update(s).digest('hex');
const filename=i=>'bai_life'+i+'_'+files[i][0]+'.js';
const source=Object.fromEntries(Object.keys(files).map(i=>{
 const s=fs.readFileSync(path.join(__dirname,filename(i)),'utf8');A.equal(sha(s),files[i][1]);return [i,s];
}));
function sub(s,a,b){A.equal(s.split(a).length,2,a);return s.replace(a,b);}
function load(coords){
 A.ok(coords.length===3&&coords.every(Number.isInteger)&&new Set(coords).size===3);
 const s={...source};s[188]=sub(s[188],'P=[-6,0,9]','P='+JSON.stringify(coords));
 // Recompute only dependency pins of the intentionally changed in-memory variant.
 s[190]=sub(s[190],sha(source[188]),sha(s[188]));
 for(const i of [188,190])s[191]=sub(s[191],git(source[i]),git(s[i]));
 s[193]=sub(s[193],git(source[191]),git(s[191]));
 s[194]=sub(s[194],git(source[193]),git(s[193]));
 s[194]=sub(s[194],'if(active(evidence)){','if(arm==="gateAlways"||(arm!=="gateNever"&&active(evidence))){');
 s[195]=sub(s[195],sha(source[194]),sha(s[194]));
 const byPath=new Map(Object.keys(files).map(i=>[path.join(__dirname,filename(i)),s[i]]));
 const read=(f,enc)=>{A.ok(byPath.has(f)&&enc==='utf8');return byPath.get(f);};
 const req=m=>m==='node:fs'?{...fs,readFileSync:read}:require(m);
 return new Function('require','__dirname','process',s[195]+'\nreturn {simulate,modes,paired};')(req,__dirname,{argv:[]});
}
const layouts={original:[-6,0,9],compact:[-4,0,6],wide:[-8,0,12],skew:[-3,0,12]};
const novel=['compact','wide','skew'];
const arms=['gateLocal','gateFast','gateNever','gateAlways'];
const seeds=Array.from({length:64},(_,i)=>237000+i),avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const base=load(layouts.original),modes=base.modes;
function summary(rows){
 const idx=new Map(rows.map(r=>[[r.seed,r.layout,r.mode,r.arm].join('/'),r]));
 A.equal(rows.length,3072);A.equal(idx.size,rows.length);
 const get=(s,l,m,a)=>{const r=idx.get([s,l,m,a].join('/'));A.ok(r);return r;};
 function contrast(ls,ms,a,b,metric='netRate'){
   return base.paired(seeds.map(s=>avg(ls.flatMap(l=>ms.map(m=>(get(s,l,m,a)[metric]-get(s,l,m,b)[metric])/(metric==='earlyNet'?384:1))))));
 }
 const groups=Object.fromEntries(Object.keys(layouts).map(l=>[l,{
  regimes:Object.fromEntries(modes.map(m=>[m,Object.fromEntries(arms.map(a=>{
    const z=seeds.map(i=>get(i,l,m,a));return [a,{alive:z.filter(r=>r.live).length,netRate:avg(z.map(r=>r.netRate)),
     nodes:avg(z.map(r=>r.nodes)),activation:avg(z.map(r=>r.planned/Math.max(1,r.voluntary)))}];
  }))])),
  heteroVsOldest:contrast([l],['stable','reversed'],'gateLocal','gateNever'),
  heteroVsAlways:contrast([l],['stable','reversed'],'gateLocal','gateAlways'),
  nullVsOldest:contrast([l],['null'],'gateLocal','gateNever'),
  shiftedFastVsSlow:contrast([l],['reversed'],'gateFast','gateLocal','earlyNet')
 }]));
 const novelVsOldest=contrast(novel,['stable','reversed'],'gateLocal','gateNever');
 const gates={
   ledger:rows.every(r=>r.base&&60+40*r.food-r.cost-r.spill===r.energy&&r.base.e+r.net-(r.spill-r.base.spill)===r.energy),
   commonWarmup:rows.every(r=>r.base?.hash===get(r.seed,r.layout,r.mode,'gateNever').base?.hash&&r.base?.t<1152),
   viable:novel.every(l=>modes.every(m=>groups[l].regimes[m].gateLocal.alive>=56)),
   novelVsOldest:novelVsOldest.lo>0,
   noNovelGeometryCollapse:novel.every(l=>groups[l].heteroVsOldest.lo>-.05),
   alwaysNI:novel.every(l=>groups[l].heteroVsAlways.lo>-.05),
   nullNI:novel.every(l=>groups[l].nullVsOldest.lo>-.05),
   nullNodes:novel.every(l=>groups[l].regimes.null.gateLocal.nodes<=.5*groups[l].regimes.null.gateAlways.nodes)
 };
 return {stage:197,records:rows.length,groups,novelVsOldest,gates,promotion:false};
}
if(process.argv[2]==='test'){
 const frozen=new Function('require','__dirname','process',source[195]+'\nreturn {simulate};')(require,__dirname,{argv:[]});
 const mirror=load(layouts.original.map(x=>-x));
 for(const m of modes)for(const a of arms){
   const x=base.simulate(237900,m,a);A.deepEqual(x,mirror.simulate(237900,m,a));
   if(a==='gateLocal'||a==='gateFast')A.deepEqual(x,frozen.simulate(237900,m,a));
   if(a==='gateNever')A.equal(x.nodes,0);
   if(a==='gateAlways')A.equal(x.planned,x.voluntary);
 }
 const w=load(layouts.wide),c=load(layouts.compact);
 A.notEqual(w.simulate(237900,'stable','gateNever').steps,c.simulate(237900,'stable','gateNever').steps);
 A.throws(()=>summary([]));
 console.log('LIFE197: frozen reference and mirror parity, geometry displacement, ablations and ledger fixture passed');
}else if(process.argv[2]==='run'){
 const rows=Object.entries(layouts).flatMap(([layout,coords])=>{
  const sim=load(coords).simulate;
  return seeds.flatMap(seed=>modes.flatMap(mode=>arms.map(arm=>({...sim(seed,mode,arm),layout}))));
 });
 const out=process.argv[3]||'life197-output';fs.mkdirSync(out,{recursive:true});
 fs.writeFileSync(path.join(out,'world-ledgers.json'),JSON.stringify(rows));fs.writeFileSync(path.join(out,'summary.json'),JSON.stringify(summary(rows)));
}
