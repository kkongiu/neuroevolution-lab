'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict'),crypto=require('node:crypto');
const source=fs.readFileSync(path.join(__dirname,'bai_life200_holdout_2d.js'),'utf8');
A.equal(crypto.createHash('sha1').update('blob '+Buffer.byteLength(source)+'\0').update(source).digest('hex'),'6c8ba8bb116391b6c20c14f9599306c88051e48c');
const make=s=>new Function('require','__dirname','process',s+'\nreturn {bench,ls,modes,paired};')(require,__dirname,{argv:[]});
const F=make(source),{ls,modes,paired}=F;
const token=' if(adapt){';A.equal(source.split(token).length,2);
const adapted=make(source.replace(token,token+'\n'+"  s=replace(s,\"    const plan=(arm==='integrated'||arm==='withoutReserve'||arm==='withoutCue'||arm==='withoutMemory'||arm==='oracle')&&(!reserve||energy>=2*cost*14+12);\",\"    const gated=arm==='cueGate'||arm==='shamGate';\\n    const cueAbsent=gated&&!options.some(o=>distance(pos,o.xy)<=17&&observe(seed,t,o.i,t-ticks[o.i],mode)!==null);\\n    const open=arm==='cueGate'?cueAbsent:arm==='shamGate'?rnd(seed+982451,t,37)<.20:false;\\n    const plan=(open||arm==='integrated'||arm==='withoutReserve'||arm==='withoutCue'||arm==='withoutMemory'||arm==='oracle')&&(!reserve||energy>=2*cost*14+12);\");"));
const arms=['cueGate','shamGate','direct','integrated','withoutCue'],seeds=Array.from({length:64},(_,i)=>244000+i),avg=x=>x.reduce((s,n)=>s+n,0)/x.length;
const trial=(s,l,m,a,mirror=1)=>adapted.bench.simulate(s,l,m,a,mirror);
const physical=r=>Math.abs(44+12*r.food-r.spend-r.loss-r.energy)<1e-7&&r.maxStep>=0&&r.maxStep<=1+1e-8&&Number.isFinite(r.net);
function summarize(rows){
 const ix=new Map(rows.map(r=>[[r.seed,r.layout,r.mode,r.arm].join('/'),r]));
 A.equal(rows.length,2560);A.equal(ix.size,2560);
 const get=(s,l,m,a)=>{const r=ix.get([s,l,m,a].join('/'));A.ok(r);return r;};
 const challenge=modes.filter(m=>m!=='null'),shift=['doubleShift','dropout'];
 const freq=r=>r.decisions?r.planned/r.decisions:0;
 const value=(r,k)=>k==='fraction'?freq(r):Number(r[k]);
 const cmp=(ms,b,k)=>paired(seeds.map(s=>avg(ls.flatMap(l=>ms.map(m=>value(get(s,l,m,'cueGate'),k)-value(get(s,l,m,b),k))))));
 const group=(l,m,a)=>Object.fromEntries(['net','early','alive','low','steps','empty','nodes','cues','planned','decisions','fraction'].map(k=>[k,avg(seeds.map(s=>value(get(s,l,m,a),k)))]));
 const groups=Object.fromEntries(ls.flatMap(l=>modes.map(m=>[l+'/'+m,Object.fromEntries(arms.map(a=>[a,group(l,m,a)]))])));
 const effects=Object.fromEntries(arms.slice(1).map(a=>[a,{net:cmp(challenge,a,'net'),nullNet:cmp(['null'],a,'net'),early:cmp(shift,a,'early'),
  dropoutEarly:cmp(['dropout'],a,'early'),
  ...Object.fromEntries(['alive','low','nodes','fraction'].map(k=>[k,cmp(challenge,a,k)]))}]));
 const fr=effects.shamGate.fraction;
 const gates={
   ledger:rows.every(physical),matchedScout:rows.every(r=>r.warm&&r.warm.energy>0&&JSON.stringify(r.warm)===JSON.stringify(get(r.seed,r.layout,r.mode,'direct').warm)),
   viability:Object.values(groups).every(g=>arms.every(a=>g[a].alive>=56/64)),
   engagesInDropout:ls.every(l=>groups[l+'/dropout'].cueGate.fraction>.05),
   shamFrequencyComparable:fr.lo>-.10&&fr.hi<.10,
   beatsDirectNet:effects.direct.net.lo>0,beatsShamNet:effects.shamGate.net.lo>0,
   recoveryInDropout:effects.direct.dropoutEarly.lo>0,conservativeNull:effects.direct.nullNet.lo>-.005,
   safety:effects.direct.alive.lo>-.05&&effects.direct.low.hi<5,lessPlannerWork:effects.integrated.nodes.hi<0
 };
 return {stage:204,records:rows.length,seedLayoutRegimeCells:512,independentSeeds:64,groups,effects,gates,qualifiesWithinBridge:Object.values(gates).every(Boolean),promotion:false,originalEcologyTested:false};
}
if(process.argv[2]==='test'){
 for(const s of [244900,244901])for(const l of ls)for(const m of modes){
  const rs=arms.map(a=>trial(s,l,m,a));
  for(const r of rs){A.ok(physical(r));A.deepEqual(r.warm,rs[0].warm);A.deepEqual(r,trial(s,l,m,r.arm,-1));
   if(!['cueGate','shamGate'].includes(r.arm))A.deepEqual(r,F.bench.simulate(s,l,m,r.arm));
  }
  A.equal(rs.find(r=>r.arm==='direct').planned,0);
  A.equal(rs.find(r=>r.arm==='withoutCue').cues,0);
  if(m==='dropout')A.ok(rs.find(r=>r.arm==='cueGate').planned>0);
 }
 console.log('LIFE204 pinned baseline parity, mirrored trajectories, matched scouting, dropout gate and physical ledger fixtures passed');
}else if(process.argv[2]==='run'){
 const data=seeds.flatMap(s=>ls.flatMap(l=>modes.flatMap(m=>arms.map(a=>trial(s,l,m,a)))));
 const target=process.argv[3]||'life204-output';fs.mkdirSync(target,{recursive:true});
 fs.writeFileSync(path.join(target,'world-ledgers.json'),JSON.stringify(data));
 fs.writeFileSync(path.join(target,'summary.json'),JSON.stringify(summarize(data)));
}
