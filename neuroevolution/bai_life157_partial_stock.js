"use strict";
const A=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const src=fs.readFileSync(path.join(__dirname,"bai_life156_stock_visibility.js"),"utf8");
const h=s=>crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex");
A.equal(h(src),"a2a5f5ba286b781f01eeeff0f72ae58515dd7196");
const end=src.indexOf("\nif(process.argv[2]");A.ok(end>0);
const {generate,mask,forward,run,ledger,causal,ci,avg,N,CAP,START,profiles,costs}=new Function("require","__dirname",src.slice(0,end)+"\nreturn {generate,mask,forward,run,ledger,causal,ci,avg,N,CAP,START,profiles,costs};")(require,__dirname);
const modes=["hidden","local","oneRemote","placebo","full"],seeds=Array.from({length:64},(_,i)=>173000+i);
const digest=x=>crypto.createHash("sha256").update(Buffer.from(x)).digest("hex");
function coins(seed,n){
 const b=[];for(let i=0;b.length<n;i++){
  const block=crypto.createHash("sha256").update("life157-remote/"+seed+"/"+i).digest();
  for(const v of block)for(let bit=0;bit<8;bit++)b.push((v>>bit)&1);
 }
 return b.slice(0,n);
}
function read(mode,loc,coin,real,shadow){
 if(mode==="full")return [...real];
 const out=[null,null,null];
 if(mode!=="hidden")out[loc]=real[loc];
 if(mode==="oneRemote"||mode==="placebo"){
  const remote=(loc+1+coin)%3;
  out[remote]=(mode==="oneRemote"?real:shadow)[remote];
 }
 return out;
}
function choose(loc,last,t,observed,cost){
 const estimate=i=> observed[i]!==null ? observed[i] : last[i]<0 ? 1 : 1-.75**(t-last[i]);
 let best=0;
 const score=i=>110*estimate(i)-cost*Number(i!==loc);
 for(let i=1;i<3;i++)if(score(i)>score(best)||(score(i)===score(best)&&last[i]<last[best]))best=i;
 return best;
}
function sim(tape,donor,draw,cost,mode){
 let loc=0,energy=START,moves=0,food=0,offers=0,waste=0,overflow=0,steps=0,readings=0,observedPositive=0,remoteBits=0,remoteCorrect=0;
 const stock=[1,1,1],shadow=[1,1,1],last=[-1,-1,-1];
 A.equal(tape.length,donor.length);A.equal(tape.length,draw.length);A.ok(modes.includes(mode));
 for(let t=0;t<tape.length;t++){
  for(let i=0;i<3;i++){
   const ref=tape[t].refill[i],x=stock[i]+ref;offers+=ref;waste+=Math.max(0,x-1);stock[i]=Math.min(1,x);
   shadow[i]=Math.min(1,shadow[i]+donor[t].refill[i]);
  }
  const obs=read(mode,loc,draw[t],stock,shadow);
  for(const bit of obs)if(bit!==null){readings++;observedPositive+=bit;}
  if(mode==="oneRemote"||mode==="placebo"){
   const z=(loc+1+draw[t])%3;remoteBits++;remoteCorrect+=Number(obs[z]===stock[z]);
  }
  const a=choose(loc,last,t,obs,cost),m=Number(a!==loc),f=stock[a];
  moves+=m;food+=f;loc=a;stock[a]=0;shadow[a]=0;last[a]=t;
  energy+=110*f-40-cost*m;overflow+=Math.max(0,energy-CAP);energy=Math.min(CAP,energy);steps++;
  if(energy<=0)break;
 }
 const live=Number(energy>0&&steps===tape.length),life=steps-Number(!live),residual=stock.reduce((a,b)=>a+b,0),net=110*food-40*steps-cost*moves;
 A.equal(3+offers,food+waste+residual);A.equal(energy,START+net-overflow);
 A.equal(readings,steps*({hidden:0,local:1,oneRemote:2,placebo:2,full:3}[mode]));
 return {live,life,steps,energy,moves,food,offers,waste,overflow,residual,net,readings,observedPositive,remoteBits,remoteCorrect};
}
function summary(rows){
 A.equal(rows.length,384);A.equal(new Set(rows.map(r=>[r.seed,r.profile,r.cost].join("/"))).size,384);
 const cells={};for(const profile of profiles)for(const cost of costs){
  const rr=rows.filter(r=>r.profile===profile&&r.cost===cost);A.equal(rr.length,64);
  const arm=k=>({survivors:rr.reduce((s,r)=>s+r[k].live,0),meanLife:avg(rr.map(r=>r[k].life)),
   ...(modes.includes(k)?{meanNet:avg(rr.map(r=>r[k].net/(100*N))),remoteAgreement:rr.reduce((s,r)=>s+r[k].remoteCorrect,0),remoteReadings:rr.reduce((s,r)=>s+r[k].remoteBits,0)}:{})});
  const comparison=k=>({
   survival:ci(rr.map(r=>r.oneRemote.live-r[k].live)),
   onlyRemote:rr.filter(r=>r.oneRemote.live&&!r[k].live).length,onlyOther:rr.filter(r=>!r.oneRemote.live&&r[k].live).length,
   lifetime:ci(rr.map(r=>(r.oneRemote.life-r[k].life)/N)),
   net:ci(rr.map(r=>(r.oneRemote.net-r[k].net)/(100*N)))});
  cells[profile+"/"+cost]={arms:Object.fromEntries([...modes,"timeRamp","oracle"].map(k=>[k,arm(k)])),local:comparison("local"),placebo:comparison("placebo")};
 }
 const c=cells["burst/45"],gates=[c.arms.full.survivors>=32,c.arms.oneRemote.survivors>=32,c.local.lifetime.lo>0,c.placebo.lifetime.lo>0,c.local.net.lo>-.05];
 return {stage:157,worlds:rows.length,horizon:N,cells,gates,decision:gates.every(Boolean)?"one_remote_sufficient_for_fixed_policy_in_primary_cell":"one_remote_did_not_clear_primary_gates",promotion:false};
}
function world(seed,profile){
 const t=generate(seed,profile),d=generate(seed+100000,profile),draw=coins(seed,N),m=t.map(mask);
 return costs.map(cost=>{
  const f=forward(m,cost),oracle={life:f.life,live:Number(f.life===N),energy:f.maxEnergy};
  const v=run(seed,profile,"timeRamp",t,cost);ledger(v);const timeRamp={life:v.steps-Number(!v.live),live:v.live,steps:v.steps,energy:v.energy};
  const arms=Object.fromEntries(modes.map(k=>[k,sim(t,d,draw,cost,k)]));
  for(const a of [...Object.values(arms),timeRamp])A.ok(a.life<=oracle.life&&(!a.live||a.energy<=oracle.energy));
  return {seed,profile,cost,targetHash:digest(m),donorHash:digest(d.map(mask)),coinHash:digest(draw),...arms,timeRamp,oracle};
 });
}
if(process.argv[2]==="test"){
 for(let z=0;z<3;z++)for(const c of [0,1]){
  const i=(z+1+c)%3,j=(z+2-c)%3,real=[0,0,0],donor=[1,1,1];A.notEqual(i,j);
  real[i]=1;const good=read("oneRemote",z,c,real,donor),placebo=read("placebo",z,c,real,donor);
  A.equal(good[z],0);A.equal(good[i],1);A.equal(placebo[i],1);A.equal(good[j],null);A.equal(placebo[j],null);
  real[j]=1;A.deepEqual(read("oneRemote",z,c,real,donor),good);
  real[i]=0;A.deepEqual(read("placebo",z,c,real,donor),placebo);A.equal(read("oneRemote",z,c,real,donor)[i],0);
 }
 for(const p of profiles)for(const c of costs)for(const seed of [173900,173901]){
  const t=generate(seed,p,128),d=generate(seed+100000,p,128),draw=coins(seed,128);A.deepEqual(draw,coins(seed,128));
  for(const k of modes){
   const a=sim(t,d,draw,c,k);A.deepEqual(a,sim(t,d,draw,c,k));
   if(k==="hidden"||k==="full")for(const [field,value] of Object.entries(causal(t,c,k==="full")))A.equal(a[field],value);
   if(k==="oneRemote")A.equal(a.remoteBits,a.remoteCorrect);
  }
 }
 console.log("LIFE157 smoke: sensor masking, shared clock, invariants, baseline parity and determinism passed");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(seed=>profiles.flatMap(p=>world(seed,p)));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summary(rows)));
}else throw Error("test | run OUT");
