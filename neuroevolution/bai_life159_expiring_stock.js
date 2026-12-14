"use strict";
const A=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const src=fs.readFileSync(path.join(__dirname,"bai_life158_active_memory.js"),"utf8");
const hash=(x)=>crypto.createHash("sha256").update(Buffer.from(x)).digest("hex");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"e6d74fdf623b737d1060c20b43f3fa47031cd191");
const {B,query,choose,memory,sim:oldSim}=new Function("require","__dirname",src.slice(0,src.indexOf("\nif(process.argv[2]"))+"\nreturn {B,query,choose,memory,sim};")(require,__dirname);
const {generate,mask,coins,ci,avg,N,CAP,START}=B;
const modes=["oneRemote","memoryRandom","memoryActive","awareRandom","awareActive","full"];
const costs=[30,45], hazard=1/64, seeds=Array.from({length:64},(_,i)=>175000+i);
const prep=(stock,refill,expiry)=>(stock&~expiry)|refill;
function expiryTape(seed,n){
 // Independent random stream, same masks for every arm and cost.
 const bits=[];for(let i=0;bits.length<3*n;i++){
  const block=crypto.createHash("sha256").update(`life159-expiry/${seed}/${i}`).digest();
  for(const b of block)bits.push(Number((b&63)===0));
 }
 return Array.from({length:n},(_,i)=>bits[3*i]+2*bits[3*i+1]+4*bits[3*i+2]);
}
function predict(bit,age,h){
 const beta=.75*(1-h),stationary=.25/(1-beta);
 return stationary+(bit-stationary)*beta**age;
}
function oracle(ref,ex,cost,start=START){
 let v=new Int32Array(24).fill(-1);v[7]=start;
 let life=0,energy=start;
 for(let t=0;t<ref.length;t++){
  const w=new Int32Array(24).fill(-1);
  let mx=-1;
  for(let s=0;s<24;s++)if(v[s]>0){
   const loc=s>>3, m=prep(s&7,ref[t],ex[t]);
   for(let z=0;z<3;z++){
    const bit=1<<z, has=Number(Boolean(m&bit));
    const next=(z<<3)|(m&~bit),en=Math.min(CAP,v[s]+110*has-40-cost*Number(z!==loc));
    if(en>0&&en>w[next]){w[next]=en;mx=Math.max(mx,en);}
   }
  }
  if(mx<0)break;
  life++;energy=mx;v=w;
 }
 return {life,energy,live:+(life===ref.length)};
}
function sim(tape,ex,draw,cost,k,h){
 const aware=k.startsWith("aware"),active=k.endsWith("Active"),isFull=k==="full";
 const last=[-1,-1,-1],value=[1,1,1],time=[-1,-1,-1],M=memory();
 let loc=0,energy=START,moves=0,food=0,offers=0,waste=0,expired=0,overflow=0,steps=0,readings=0,stock=7;
 let queriedOldPositive=0,queriedOldPositiveEmpty=0;
 for(let t=0;t<tape.length;t++){
  for(let i=0;i<3;i++){
   const bit=1<<i,ref=tape[t].refill[i];
   if(stock&ex[t]&bit){stock&=~bit;expired++;}
   offers+=ref;waste+=Math.max(0,+Boolean(stock&bit)+ref-1);
   if(ref)stock|=bit;
  }
  const obs=i=>+(Boolean(stock&(1<<i)));
  const remember=(i,v)=>{value[i]=v;time[i]=t;M.observe(i,v,t);};
  const prior=[0,1,2].map(i=>aware?predict(value[i],t-time[i],h):
     k==="oneRemote"?(last[i]<0?1:1-.75**(t-last[i])):M.prior(i,t));
  if(isFull){for(let i=0;i<3;i++)prior[i]=obs(i);readings+=3;}
  else {
   prior[loc]=obs(loc);remember(loc,prior[loc]);
   const z=query(prior,loc,draw[t],cost,active);A.notEqual(z,loc);
   const v=obs(z);
   if(value[z]===1&&time[z]>=0){queriedOldPositive++;queriedOldPositiveEmpty+=1-v;}
   prior[z]=v;remember(z,v);readings+=2;
  }
  const a=choose(prior,loc,last,cost), m=+(a!==loc), f=obs(a);
  moves+=m;food+=f;loc=a;stock&=~(1<<a);last[a]=t;remember(a,0);
  energy+=110*f-40-cost*m;overflow+=Math.max(0,energy-CAP);energy=Math.min(CAP,energy);
  steps++;if(energy<=0)break;
 }
 const live=+(steps===tape.length&&energy>0),life=steps-1+live;
 const residual=[0,1,2].reduce((s,z)=>s+Number(Boolean(stock&(1<<z))),0),net=110*food-40*steps-cost*moves;
 A.equal(3+offers,food+waste+expired+residual);A.equal(energy,START+net-overflow);
 A.equal(readings,steps*(isFull?3:2));A.ok(queriedOldPositiveEmpty<=queriedOldPositive);
 return {live,life,steps,energy,moves,food,offers,waste,expired,residual,overflow,net,readings,queriedOldPositive,queriedOldPositiveEmpty};
}
function world(seed){
 const tape=generate(seed,"burst"),ref=tape.map(mask),ex=expiryTape(seed,N),draw=coins(seed,N);
 return [0,hazard].flatMap(h=>costs.map(cost=>{
  const selected=h?ex:new Array(N).fill(0);
  const ceiling=oracle(ref,selected,cost);
  const arms=Object.fromEntries(modes.map(k=>[k,sim(tape,selected,draw,cost,k,h)]));
  for(const a of Object.values(arms))A.ok(a.life<=ceiling.life&&(!a.live||a.energy<=ceiling.energy));
  return {seed,cost,h,refillHash:hash(ref),expiryHash:hash(selected),coinHash:hash(draw),oracle:ceiling,arms};
 }));
}
function summary(rows){
 const cells={};for(const h of [0,hazard])for(const cost of costs){
  const rr=rows.filter(r=>r.h===h&&r.cost===cost);
  A.equal(rr.length,64);A.equal(new Set(rr.map(x=>x.seed)).size,64);
  const arms=Object.fromEntries(modes.map(k=>[k,{
   survivors:rr.reduce((s,r)=>s+r.arms[k].live,0),meanLife:avg(rr.map(r=>r.arms[k].life)),
   meanNet:avg(rr.map(r=>r.arms[k].net/(100*N))),expired:rr.reduce((s,r)=>s+r.arms[k].expired,0),
   queriedOldPositive:rr.reduce((s,r)=>s+r.arms[k].queriedOldPositive,0),
   queriedOldPositiveEmpty:rr.reduce((s,r)=>s+r.arms[k].queriedOldPositiveEmpty,0)
  }]));
  const contrast=(a,b)=>Object.fromEntries([["lifetime","life",N],["survival","live",1],["net","net",100*N]].map(([k,f,d])=>
    [k,ci(rr.map(r=>(r.arms[a][f]-r.arms[b][f])/d))]));
  cells[`${h}/${cost}`]={oracle:rr.reduce((s,r)=>s+r.oracle.live,0),arms,contrasts:{
   frozenVsNoMemory:contrast("memoryActive","oneRemote"),frozenVsRandom:contrast("memoryActive","memoryRandom"),
   awareVsFrozen:contrast("awareActive","memoryActive"),awareVsRandom:contrast("awareActive","awareRandom"),
   awareVsNoMemory:contrast("awareActive","oneRemote")
  }};
 }
 const c=cells[`${hazard}/45`],gates={
  feasible:c.oracle>=32,visible:c.arms.full.survivors>=32,awareViable:c.arms.awareActive.survivors>=32,
  awareBetterThanFrozen:c.contrasts.awareVsFrozen.lifetime.lo>0,
  awarenessStillBenefitsFromActive:c.contrasts.awareVsRandom.lifetime.lo>0,
  awarenessBeatsNoMemory:c.contrasts.awareVsNoMemory.lifetime.lo>0,
  netNotWorseThanFrozen:c.contrasts.awareVsFrozen.net.lo>-.05
 };
 const frozenRetainsBenefit=c.arms.memoryActive.survivors>=32&&c.contrasts.frozenVsNoMemory.lifetime.lo>0&&c.contrasts.frozenVsRandom.lifetime.lo>0;
 return {stage:159,worlds:rows.length,horizon:N,gates,frozenRetainsBenefit,passed:Object.values(gates).every(Boolean),promotion:false,cells};
}
if(process.argv[2]==="test"){
 A.equal(prep(7,1,1),7);A.equal(prep(7,0,1),6);
 A.equal(predict(0,1,hazard),.25);A.equal(predict(1,1,hazard),1-.75*hazard);
 for(let age=0;age<100;age++)A.equal(predict(0,age,0),1-.75**age);
 A.deepEqual(expiryTape(175900,12),expiryTape(175900,12));A.notDeepEqual(expiryTape(175900,128),expiryTape(175901,128));
 // Independent exhaustive action tree for a small example with expiration and refill collisions.
 const r=[2,0,1,4,0,2,7],e=[1,2,4,1,3,4,2];let best=[0,65];
 const dfs=(t,z,m,en)=>{if(t>best[0]||(t===best[0]&&en>best[1]))best=[t,en];if(t===r.length)return;
  const bits=[0,1,2].map(i=>Boolean((m&(1<<i))&&!(e[t]&(1<<i))||r[t]&(1<<i)));
  for(let a=0;a<3;a++){const n=en+110*bits[a]-40-45*Number(a!==z);if(n>0)dfs(t+1,a,bits.reduce((s,x,i)=>s+(i!==a&&x?1<<i:0),0),n);}
 };
 dfs(0,0,7,65);const d=oracle(r,e,45,65);A.deepEqual([d.life,d.energy],best);
 for(const seed of [175900,175901])for(const cost of costs){
  const t=generate(seed,"burst",256),draw=coins(seed,256),z=new Array(256).fill(0);
  for(const k of modes.slice(0,3)){
   const a=sim(t,z,draw,cost,k,0),b=oldSim(t,draw,cost,k);
   for(const f of ["live","life","energy","net","moves","food","readings"])A.equal(a[f],b[f]);
  }
  const a=sim(t,expiryTape(seed,256),draw,cost,"awareActive",hazard);
  A.deepEqual(a,sim(t,expiryTape(seed,256),draw,cost,"awareActive",hazard));
 }
 console.log("LIFE159 pass: stock ordering, belief recurrence, independent exact oracle fixture, original arm parity, ledgers and deterministic replay");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(world);fs.mkdirSync(out,{recursive:true});
 fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summary(rows)));
}else throw Error("test | run OUT");
