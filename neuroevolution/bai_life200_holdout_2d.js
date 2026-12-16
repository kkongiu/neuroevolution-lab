'use strict';
const fs=require('node:fs'),path=require('node:path'),A=require('node:assert/strict'),crypto=require('node:crypto');
const source=fs.readFileSync(path.join(__dirname,'bai_life199_integrated_2d.js'),'utf8');
A.equal(crypto.createHash('sha256').update(source).digest('hex'),'1cba6d62da842b037405374ddc28b61dc8aa06cb35557761540f6f006f9b686b');
const modes=['novelStable','doubleShift','dropout','null'];
const arms=['integrated','direct','withoutReserve','withoutCue','withoutMemory','oldest','oracle','directFrozen','directFixed','directNoCue'];
const seeds=Array.from({length:64},(_,i)=>240000+i);
const ls=['shelf','fork'],avg=a=>a.reduce((s,n)=>s+n,0)/a.length;
function replace(s,a,b){A.equal(s.split(a).length,2,a);return s.replace(a,b);}
function load(adapt){
 let s=source;
 if(adapt){
  s=replace(s,'const layouts={ridge:[[-8,-2],[3,-7],[6,9]],bent:[[-6,-7],[7,-3],[-1,10]]};','const layouts={shelf:[[-9,-5],[2,-9],[6,5]],fork:[[-3,-7],[8,-1],[-5,10]]};');
  s=replace(s,'const price=t=>t>=W+28&&t<W+150||t>=H+18&&t<H+110?.65:.30;','const price=t=>t>=W+54&&t<W+132?.72:t>=H+7&&t<H+65?.76:.27;');
  const start=s.indexOf('function world('),end=s.indexOf('function posterior(');
  A.ok(start>0&&end>start);
  s=s.slice(0,start)+`
function world(seed,mode,t,site){
 if(mode==='null')return 34;
 const p=[15+mix(seed)%9,27+mix(seed+5)%10,43+mix(seed+9)%11];
 const rot=(mode==='doubleShift'||mode==='dropout')?((t>=H?1:0)+(t>=H+120?1:0)):0;
 return p[(site+seed%3+rot)%3];
}
function observe(seed,t,i,age,mode){
 if(mode==='dropout' && t>=H && t<H+100)return null;
 const ready=age>=world(seed,mode,t,i);
 return rnd(seed,t,i)<(mode==='null'?.5:(ready?.73:.27));
}
`+s.slice(end);
  s=replace(s,"const w=arm==='withoutMemory'?grid.map(()=>1):weights[i];","const w=(arm==='withoutMemory'||arm==='directFixed')?grid.map(()=>1):weights[i];");
  s=replace(s,"(arm!=='withoutCue'&&distance(pos,o.xy)<=17)","(arm!=='withoutCue'&&arm!=='directNoCue'&&distance(pos,o.xy)<=17)");
  s=replace(s,'if(known(i)){','if(known(i)&&(arm!==\'directFrozen\'||scout)){');
  s=replace(s,'let t=0,pos=','let early=0,t=0,pos=');
  s=replace(s,'spend+=debit;energy-=debit;t++;','spend+=debit;energy-=debit;if(t>=H&&t<H+120)early-=debit;t++;');
  s=replace(s,'ticks[i]=t;food++;energy+=meal;','ticks[i]=t;food++;if(t>H&&t<=H+120)early+=meal;energy+=meal;');
  s=replace(s,'warm,planned,decisions,nodes,low,cues,net,alive:','warm,planned,decisions,nodes,low,cues,net,early:early/120,alive:');
 }
 return new Function('require','process',s+'\nreturn {simulate,world,observe};')(require,{argv:[]});
}
const bench=load(true);
function paired(xs){const m=avg(xs),sd=Math.sqrt(xs.reduce((a,x)=>a+(x-m)**2,0)/63),h=1.998341*sd/8;return{mean:m,lo:m-h,hi:m+h};}
function summary(rows){
 const idx=new Map(rows.map(r=>[[r.seed,r.layout,r.mode,r.arm].join('/'),r]));
 A.equal(rows.length,5120);A.equal(idx.size,5120);
 const at=(s,l,m,a)=>{const r=idx.get([s,l,m,a].join('/'));A.ok(r);return r;};
 const challenge=modes.slice(0,3),change=modes.slice(1,3);
 const cmp=(ms,a,b,k='net')=>paired(seeds.map(s=>avg(ls.flatMap(l=>ms.map(m=>Number(at(s,l,m,a)[k])-Number(at(s,l,m,b)[k]))))));
 const effects={
  integratedVsDirect:cmp(challenge,'integrated','direct'),integratedVsOldest:cmp(challenge,'integrated','oldest'),
  integratedVsNoReserve:cmp(challenge,'integrated','withoutReserve','low'),
  reserveNet:cmp(challenge,'integrated','withoutReserve'),
  integratedVsNoCue:cmp(challenge,'integrated','withoutCue'),integratedVsNoMemory:cmp(challenge,'integrated','withoutMemory'),
  survivalVsDirect:cmp(challenge,'integrated','direct','alive'),stressVsDirect:cmp(challenge,'integrated','direct','low'),
  nullVsOldest:cmp(['null'],'integrated','oldest'),
  earlyIntegratedVsDirect:cmp(change,'integrated','direct','early'),
  earlyDirectVsFrozen:cmp(change,'direct','directFrozen','early'),
  directVsFrozen:cmp(change,'direct','directFrozen'),directVsFixed:cmp(challenge,'direct','directFixed'),
  directVsNoCue:cmp(challenge,'direct','directNoCue'),
  oracleVsDirect:cmp(challenge,'oracle','direct')
 };
 const groups=Object.fromEntries(ls.flatMap(l=>modes.map(m=>[l+'/'+m,Object.fromEntries(arms.map(a=>{
   const z=seeds.map(s=>at(s,l,m,a));
   return[a,{net:avg(z.map(r=>r.net)),early:avg(z.map(r=>r.early)),alive:z.filter(r=>r.alive).length,low:avg(z.map(r=>r.low)),nodes:avg(z.map(r=>r.nodes)),planned:avg(z.map(r=>r.planned))}];
 }))])));
 const gates={
   ledgerSpeed:rows.every(r=>Math.abs(44+12*r.food-r.spend-r.loss-r.energy)<1e-7&&r.maxStep<=1+1e-8),
   commonWarmup:rows.every(r=>r.warm&&JSON.stringify(r.warm)===JSON.stringify(at(r.seed,r.layout,r.mode,'oldest').warm)),
   viability:Object.values(groups).every(g=>g.integrated.alive>=56&&g.oracle.alive>=56),
   beatsDirect:effects.integratedVsDirect.lo>0,beatsOldest:effects.integratedVsOldest.lo>0,
   recovery:effects.earlyIntegratedVsDirect.lo>0,
   usefulCue:effects.integratedVsNoCue.lo>0,usefulMemory:effects.integratedVsNoMemory.lo>0,
   reserveSafe:effects.integratedVsNoReserve.hi<0&&effects.reserveNet.lo>-.05,
   noSafetyRegression:effects.survivalVsDirect.lo>-.05&&effects.stressVsDirect.hi<5,
   nullNI:effects.nullVsOldest.lo>-.05
 };
 return {stage:200,records:rows.length,groups,effects,gates,qualifiesWithinBridge:Object.values(gates).every(Boolean),promotion:false,originalEcologyTested:false};
}
if(process.argv[2]==='test'){
 const frozen=load(false);
 for(const l of ['ridge','bent'])for(const m of ['mixed','shift','null'])for(const a of arms.slice(0,7)){
  const r=frozen.simulate(240900,l,m,a);
  A.deepEqual(r,frozen.simulate(240900,l,m,a,-1));
 }
 for(const l of ls)for(const m of modes){
  const r=arms.map(a=>bench.simulate(240900,l,m,a));
  for(const z of r){
   A.deepEqual(z,bench.simulate(240900,l,m,z.arm,-1));
   A.deepEqual(z.warm,r[0].warm);
   A.ok(z.maxStep<=1&&Math.abs(44+12*z.food-z.spend-z.loss-z.energy)<1e-7);
  }
  A.equal(r.find(x=>x.arm==='directNoCue').cues,0);
  A.equal(r.find(x=>x.arm==='directFrozen').planned,0);
 }
 A.equal(bench.observe(240900,450,0,20,'dropout'),null);
 A.notEqual(bench.world(240900,'doubleShift',449,0),bench.world(240900,'doubleShift',450,0));
 A.notEqual(bench.world(240900,'doubleShift',569,0),bench.world(240900,'doubleShift',570,0));
 console.log('LIFE200: pinned source, mirror, matched scouting, two changes, placebo/ablation contracts and movement ledger passed');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(s=>ls.flatMap(l=>modes.flatMap(m=>arms.map(a=>bench.simulate(s,l,m,a)))));
 const p=process.argv[3]||'life200-output';fs.mkdirSync(p,{recursive:true});
 fs.writeFileSync(p+'/world-ledgers.json',JSON.stringify(rows));fs.writeFileSync(p+'/summary.json',JSON.stringify(summary(rows)));
}
