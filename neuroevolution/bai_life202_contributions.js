'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict'),crypto=require('node:crypto');
const source=fs.readFileSync(path.join(__dirname,'bai_life200_holdout_2d.js'),'utf8');
A.equal(crypto.createHash('sha1').update('blob '+Buffer.byteLength(source)+'\0').update(source).digest('hex'),'6c8ba8bb116391b6c20c14f9599306c88051e48c');
const make=s=>new Function('require','__dirname','process',s+'\nreturn {bench,ls,modes,paired};')(require,__dirname,{argv:[]});
const F=make(source),{ls,modes,paired}=F;
const token=' if(adapt){';
A.equal(source.split(token).length,2);
const adapted=make(source.replace(token,token+"\n  s=replace(s,\"const reserve=arm!=='withoutReserve', memoryAware=arm!=='oldest';\",\"const reserve=arm!=='withoutReserve'&&arm!=='directNoValuation', memoryAware=arm!=='oldest';\");"));
const arms=['direct','directFrozen','directFixed','directNoCue','directNoValuation','integrated','oldest'];
const seeds=Array.from({length:64},(_,i)=>242000+i);
const trial=(s,l,m,a,mirror=1)=>adapted.bench.simulate(s,l,m,a,mirror);
const avg=x=>x.reduce((s,n)=>s+n,0)/x.length;
const physical=r=>Math.abs(44+12*r.food-r.spend-r.loss-r.energy)<1e-7&&r.maxStep>=0&&r.maxStep<=1+1e-8&&Number.isFinite(r.net);
function summarize(rows){
 const ix=new Map(rows.map(r=>[[r.seed,r.layout,r.mode,r.arm].join('/'),r]));
 A.equal(rows.length,3584);A.equal(ix.size,3584);
 const get=(s,l,m,a)=>{const r=ix.get([s,l,m,a].join('/'));A.ok(r);return r;};
 const challenge=modes.filter(m=>m!=='null'),shift=['doubleShift','dropout'];
 const cmp=(ms,b,k)=>paired(seeds.map(s=>avg(ls.flatMap(l=>ms.map(m=>Number(get(s,l,m,'direct')[k])-Number(get(s,l,m,b)[k]))))));
 const keys=['net','early','alive','low','steps','empty','nodes','cues','planned','decisions'];
 const group=(l,m,a)=>Object.fromEntries(keys.map(k=>[k,avg(seeds.map(s=>Number(get(s,l,m,a)[k])))]));
 const groups=Object.fromEntries(ls.flatMap(l=>modes.map(m=>[l+'/'+m,Object.fromEntries(arms.map(a=>[a,group(l,m,a)]))])));
 const effects=Object.fromEntries(arms.slice(1).map(a=>[a,{
   net:cmp(challenge,a,'net'),nullNet:cmp(['null'],a,'net'),early:cmp(shift,a,'early'),
   ...Object.fromEntries(['alive','low','steps','empty','nodes'].map(k=>[k,cmp(challenge,a,k)])),
   byRegime:Object.fromEntries(modes.map(m=>[m,cmp([m],a,'net')]))
 }]));
 const classify=x=>x.lo>0?'directHigher':x.hi<0?'alternativeHigher':'unresolved';
 const gates={
   ledger:rows.every(physical),
   matchedScout:rows.every(r=>r.warm&&r.warm.energy>0&&JSON.stringify(r.warm)===JSON.stringify(get(r.seed,r.layout,r.mode,'oldest').warm)),
   viableDirectAndAblations:Object.values(groups).every(g=>arms.slice(0,5).every(a=>g[a].alive>=56/64)),
   cuePlacebo:effects.directNoCue.nullNet.lo>-.025&&effects.directNoCue.nullNet.hi<.025
 };
 const interpretation=Object.fromEntries(Object.entries(effects).map(([a,e])=>[a,{net:classify(e.net),early:classify(e.early)}]));
 return {stage:202,records:rows.length,seedLayoutRegimeCells:512,independentSeeds:64,groups,effects,gates,interpretation,promotion:false,originalEcologyTested:false};
}
if(process.argv[2]==='test'){
 for(const s of [242900,242901])for(const l of ls)for(const m of modes){
  const rs=arms.map(a=>trial(s,l,m,a));
  for(const r of rs){A.ok(physical(r));A.deepEqual(r,trial(s,l,m,r.arm,-1));A.deepEqual(r.warm,rs[0].warm);
   if(r.arm!=='directNoValuation')A.deepEqual(r,F.bench.simulate(s,l,m,r.arm));
  }
  A.equal(rs.find(r=>r.arm==='directNoCue').cues,0);
  A.equal(rs.find(r=>r.arm==='directNoValuation').planned,0);
 }
 console.log('LIFE202 pinned parity, mirror, matched scouting, cue/valuation and ledger fixtures passed');
}else if(process.argv[2]==='run'){
 const data=seeds.flatMap(s=>ls.flatMap(l=>modes.flatMap(m=>arms.map(a=>trial(s,l,m,a)))));
 const target=process.argv[3]||'life202-output';fs.mkdirSync(target,{recursive:true});
 fs.writeFileSync(path.join(target,'world-ledgers.json'),JSON.stringify(data));
 fs.writeFileSync(path.join(target,'summary.json'),JSON.stringify(summarize(data)));
}
