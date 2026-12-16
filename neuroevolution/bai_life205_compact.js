'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict'),crypto=require('node:crypto');
const source=fs.readFileSync(path.join(__dirname,'bai_life200_holdout_2d.js'),'utf8');
A.equal(crypto.createHash('sha1').update('blob '+Buffer.byteLength(source)+'\0').update(source).digest('hex'),'6c8ba8bb116391b6c20c14f9599306c88051e48c');
const make=s=>new Function('require','__dirname','process',s+'\nreturn {bench,ls,modes,paired};')(require,__dirname,{argv:[]});
const F=make(source),{ls,modes,paired}=F;
const token=' if(adapt){';A.equal(source.split(token).length,2);
const adapted=make(source.replace(token,token+'\n'+"  s=replace(s,\"function simulate(seed,layout,mode,arm,mirror=1){\",\"const originalGrid=grid;\\nfunction simulate(seed,layout,mode,arm,mirror=1){\\n let grid=originalGrid,forecastWeightVisits=0;\");\n  s=replace(s,\"  const p=w.reduce(\",\"  forecastWeightVisits+=2*w.length;\\n  const p=w.reduce(\");\n  s=replace(s,\"  const now=t-ticks[i],pNow=\",\"  forecastWeightVisits+=2*w.length;\\n  const now=t-ticks[i],pNow=\");\n  s=replace(s,\"  const scout=t<W;\",\"  if(t===W&&arm==='compact'){\\n   grid=[17,29,41,53];\\n   for(const w of weights){const z=[w[0]+w[1],w[2]+w[3],w[4]+w[5],w[6]+w[7]];w.splice(0,w.length,...z);}\\n  }\\n  const scout=t<W;\");\n  s=replace(s,\"return {seed,layout,mode,arm,t,energy,\",\"return {activeWeights:weights.reduce((a,w)=>a+w.length,0),forecastWeightVisits,seed,layout,mode,arm,t,energy,\");"));
const arms=['compact','direct','directFixed','oldest'],seeds=Array.from({length:64},(_,i)=>245000+i),avg=x=>x.reduce((s,n)=>s+n,0)/x.length;
const trial=(s,l,m,a,mirror=1)=>adapted.bench.simulate(s,l,m,a,mirror);
const physical=r=>Math.abs(44+12*r.food-r.spend-r.loss-r.energy)<1e-7&&r.maxStep>=0&&r.maxStep<=1+1e-8&&Number.isFinite(r.net);
function summarize(rows){
 const ix=new Map(rows.map(r=>[[r.seed,r.layout,r.mode,r.arm].join('/'),r]));
 A.equal(rows.length,2048);A.equal(ix.size,2048);
 const get=(s,l,m,a)=>{const r=ix.get([s,l,m,a].join('/'));A.ok(r);return r;};
 const challenge=modes.filter(m=>m!=='null'),shift=['doubleShift','dropout'];
 const cmp=(ms,b,k)=>paired(seeds.map(s=>avg(ls.flatMap(l=>ms.map(m=>Number(get(s,l,m,'compact')[k])-Number(get(s,l,m,b)[k]))))));
 const keys=['net','early','alive','low','steps','empty','nodes','cues','decisions','activeWeights','forecastWeightVisits'];
 const groups=Object.fromEntries(ls.flatMap(l=>modes.map(m=>[l+'/'+m,Object.fromEntries(arms.map(a=>[a,Object.fromEntries(keys.map(k=>[k,avg(seeds.map(s=>Number(get(s,l,m,a)[k])))]))]))])));
 const effects=Object.fromEntries(arms.slice(1).map(a=>[a,{net:cmp(challenge,a,'net'),nullNet:cmp(['null'],a,'net'),early:cmp(shift,a,'early'),
  ...Object.fromEntries(['alive','low','steps','empty','nodes','forecastWeightVisits'].map(k=>[k,cmp(challenge,a,k)]))}]));
 const d=effects.direct;
 const workRetained=paired(seeds.map(s=>avg(ls.flatMap(l=>challenge.map(m=>get(s,l,m,'compact').forecastWeightVisits/get(s,l,m,'direct').forecastWeightVisits)))));
 const gates={ledger:rows.every(physical),matchedScout:rows.every(r=>r.warm&&r.warm.energy>0&&JSON.stringify(r.warm)===JSON.stringify(get(r.seed,r.layout,r.mode,'direct').warm)),
 viability:Object.values(groups).every(g=>arms.every(a=>g[a].alive>=56/64)),
 halfWeights:rows.every(r=>r.activeWeights===(r.arm==='compact'?12:24)),
 reducedForecastWork:workRetained.hi<.75, netNI:d.net.lo>-.005, earlyNI:d.early.lo>-.02, nullNI:d.nullNet.lo>-.005,
 safety:d.alive.lo>-.05&&d.low.hi<5, exceedsFixed:effects.directFixed.net.lo>0};
 return {stage:205,records:rows.length,seedLayoutRegimeCells:512,independentSeeds:64,groups,effects,workRetained,gates,qualifiesWithinBridge:Object.values(gates).every(Boolean),promotion:false,originalEcologyTested:false};
}
if(process.argv[2]==='test'){
 for(const s of [245900,245901])for(const l of ls)for(const m of modes){
  const rs=arms.map(a=>trial(s,l,m,a));
  for(const r of rs){A.ok(physical(r));A.deepEqual(r.warm,rs[0].warm);A.deepEqual(r,trial(s,l,m,r.arm,-1));
   const {activeWeights,forecastWeightVisits,...base}=r;A.equal(activeWeights,r.arm==='compact'?12:24);
   A.ok(r.arm==='oldest'?forecastWeightVisits===0:forecastWeightVisits>0);
   if(r.arm!=='compact')A.deepEqual(base,F.bench.simulate(s,l,m,r.arm));
  }
 }
 console.log('LIFE205 pinned baseline parity, mirrored trajectories, matched scouting, half-sized active state and ledger fixtures passed');
}else if(process.argv[2]==='run'){
 const data=seeds.flatMap(s=>ls.flatMap(l=>modes.flatMap(m=>arms.map(a=>trial(s,l,m,a)))));
 const target=process.argv[3]||'life205-output';fs.mkdirSync(target,{recursive:true});
 fs.writeFileSync(path.join(target,'world-ledgers.json'),JSON.stringify(data));
 fs.writeFileSync(path.join(target,'summary.json'),JSON.stringify(summarize(data)));
}
