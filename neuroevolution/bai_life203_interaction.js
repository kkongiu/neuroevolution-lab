'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict'),crypto=require('node:crypto');
const source=fs.readFileSync(path.join(__dirname,'bai_life200_holdout_2d.js'),'utf8');
A.equal(crypto.createHash('sha1').update('blob '+Buffer.byteLength(source)+'\0').update(source).digest('hex'),'6c8ba8bb116391b6c20c14f9599306c88051e48c');
const {bench,ls,modes,paired}=new Function('require','__dirname','process',source+'\nreturn {bench,ls,modes,paired};')(require,__dirname,{argv:[]});
const arms=['direct','directNoCue','integrated','withoutCue'],seeds=Array.from({length:64},(_,i)=>243000+i),avg=x=>x.reduce((s,n)=>s+n,0)/x.length;
const physical=r=>Math.abs(44+12*r.food-r.spend-r.loss-r.energy)<1e-7&&r.maxStep>=0&&r.maxStep<=1+1e-8&&Number.isFinite(r.net);
function summarize(rows){
 const ix=new Map(rows.map(r=>[[r.seed,r.layout,r.mode,r.arm].join('/'),r]));
 A.equal(rows.length,2048);A.equal(ix.size,2048);
 const get=(s,l,m,a)=>{const r=ix.get([s,l,m,a].join('/'));A.ok(r);return r;};
 const challenge=modes.filter(m=>m!=='null'),shift=['doubleShift','dropout'];
 const weights={interaction:[-1,1,1,-1],planWithCue:[-1,0,1,0],planWithoutCue:[0,-1,0,1],cueDirect:[1,-1,0,0],cuePlan:[0,0,1,-1]};
 const contrast=(ms,w,k)=>paired(seeds.map(s=>avg(ls.flatMap(l=>ms.map(m=>arms.reduce((total,a,i)=>total+w[i]*Number(get(s,l,m,a)[k]),0))))));
 const effects=Object.fromEntries(Object.entries(weights).map(([name,w])=>[name,
  {net:contrast(challenge,w,'net'),early:contrast(shift,w,'early'),nullNet:contrast(['null'],w,'net'),alive:contrast(challenge,w,'alive'),low:contrast(challenge,w,'low'),nodes:contrast(challenge,w,'nodes'),
  byRegime:Object.fromEntries(modes.map(m=>[m,contrast([m],w,'net')]))}]));
 const groups=Object.fromEntries(ls.flatMap(l=>modes.map(m=>[l+'/'+m,Object.fromEntries(arms.map(a=>[a,Object.fromEntries(['net','early','alive','low','steps','empty','nodes','planned','cues','decisions'].map(k=>[k,avg(seeds.map(s=>Number(get(s,l,m,a)[k])))]))]))])));
 const n=effects.interaction.nullNet;
 const gates={ledger:rows.every(physical),matchedScout:rows.every(r=>r.warm&&r.warm.energy>0&&JSON.stringify(r.warm)===JSON.stringify(get(r.seed,r.layout,r.mode,'direct').warm)),
 allArmsViable:Object.values(groups).every(g=>arms.every(a=>g[a].alive>=56/64)),
 cueOffTelemetry:rows.filter(r=>['directNoCue','withoutCue'].includes(r.arm)).every(r=>r.cues===0),
 nullInteractionNI:n.lo>-.025&&n.hi<.025};
 const p=effects.interaction.net;const interpretation=!Object.values(gates).every(Boolean)?'invalid':p.lo>0?'positive':p.hi<0?'negative':'unresolved';
 return {stage:203,records:rows.length,seedLayoutRegimeCells:512,independentSeeds:64,groups,effects,gates,interpretation,promotion:false,originalEcologyTested:false};
}
if(process.argv[2]==='test'){
 for(const seed of [243900,243901])for(const l of ls)for(const m of modes){
  const rs=arms.map(a=>bench.simulate(seed,l,m,a));
  for(const r of rs){A.ok(physical(r));A.deepEqual(r.warm,rs[0].warm);A.deepEqual(r,bench.simulate(seed,l,m,r.arm,-1));}
  A.equal(rs[0].planned+rs[1].planned,0);A.equal(rs[1].cues+rs[3].cues,0);
  A.ok(rs[2].planned>0&&rs[3].planned>0);
 }
 console.log('LIFE203 parity, match, mirror, ledger and crossed-arm telemetry fixtures passed');
}else if(process.argv[2]==='run'){
 const data=seeds.flatMap(s=>ls.flatMap(l=>modes.flatMap(m=>arms.map(a=>bench.simulate(s,l,m,a)))));
 const target=process.argv[3]||'life203-output';fs.mkdirSync(target,{recursive:true});
 fs.writeFileSync(path.join(target,'world-ledgers.json'),JSON.stringify(data));
 fs.writeFileSync(path.join(target,'summary.json'),JSON.stringify(summarize(data)));
}
