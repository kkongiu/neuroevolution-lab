"use strict";
const A=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const src=fs.readFileSync(path.join(__dirname,"bai_life157_partial_stock.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"a633dc6d1abbd9b40043befb78a0ba84aa14667e");
const B=new Function("require","__dirname",src.slice(0,src.indexOf("\nif(process.argv[2]"))+"\nreturn {generate,mask,forward,run,ledger,ci,avg,N,CAP,START,profiles,costs,digest,coins,sim};")(require,__dirname);
const {generate,mask,forward,run,ledger,ci,avg,N,CAP,START,profiles,costs,digest,coins}=B;
const modes=["oneRemote","memoryRandom","activeNoMemory","memoryActive"],seeds=Array.from({length:64},(_,i)=>174000+i);
function memory(){
 const value=[1,1,1],time=[-1,-1,-1];
 return {prior(i,t){return value[i]===1?1:1-.75**(t-time[i]);},observe(i,r,t){A.ok(r===0||r===1);value[i]=r;time[i]=t;},consume(i,t){value[i]=0;time[i]=t;}};
}
function score(p,i,loc,cost){return 110*p-cost*Number(i!==loc);}
function query(prior,loc,coin,cost,active){
 const a=(loc+1)%3,b=(loc+2)%3;
 if(!active)return coin===0?a:b;
 const expected=i=>{const other=Math.max(...prior.map((p,j)=>j===i?-Infinity:score(p,j,loc,cost)));return prior[i]*Math.max(other,score(1,i,loc,cost))+(1-prior[i])*Math.max(other,score(0,i,loc,cost));};
 const x=expected(a),y=expected(b);return x>y?a:y>x?b:coin===0?a:b;
}
function choose(prior,loc,last,cost){
 let best=0;for(let i=1;i<3;i++){const x=score(prior[i],i,loc,cost),y=score(prior[best],best,loc,cost);if(x>y||(x===y&&last[i]<last[best]))best=i;}return best;
}
function sim(tape,draw,cost,mode){
 const useMemory=mode==="memoryRandom"||mode==="memoryActive",active=mode==="activeNoMemory"||mode==="memoryActive",M=memory();
 const stock=[1,1,1],last=[-1,-1,-1],queries=[0,0,0];let loc=0,energy=START,moves=0,food=0,offers=0,waste=0,overflow=0,steps=0,readings=0,observedPositive=0,brier=0;
 A.ok(modes.includes(mode));A.equal(tape.length,draw.length);
 for(let t=0;t<tape.length;t++){
  for(let i=0;i<3;i++){const ref=tape[t].refill[i],x=stock[i]+ref;offers+=ref;waste+=Math.max(0,x-1);stock[i]=Math.min(1,x);}
  const prior=[0,1,2].map(i=>useMemory?M.prior(i,t):last[i]<0?1:1-.75**(t-last[i]));
  const local=stock[loc];prior[loc]=local;M.observe(loc,local,t);
  const z=query(prior,loc,draw[t],cost,active);A.notEqual(z,loc);
  const remote=stock[z];brier+=(prior[z]-remote)**2;queries[z]++;prior[z]=remote;M.observe(z,remote,t);readings+=2;observedPositive+=local+remote;
  const a=choose(prior,loc,last,cost),m=Number(a!==loc),f=stock[a];
  moves+=m;food+=f;loc=a;stock[a]=0;last[a]=t;M.consume(a,t);
  energy+=110*f-40-cost*m;overflow+=Math.max(0,energy-CAP);energy=Math.min(CAP,energy);steps++;if(energy<=0)break;
 }
 const live=Number(energy>0&&steps===tape.length),life=steps-Number(!live),residual=stock.reduce((a,b)=>a+b,0),net=110*food-40*steps-cost*moves;
 A.equal(3+offers,food+waste+residual);A.equal(energy,START+net-overflow);A.equal(readings,2*steps);A.equal(queries.reduce((a,b)=>a+b,0),steps);A.ok(brier>=0&&brier<=steps);
 return {live,life,steps,energy,moves,food,offers,waste,overflow,residual,net,readings,observedPositive,queries,brier};
}
function world(seed,profile){
 const t=generate(seed,profile),d=generate(seed+100000,profile),draw=coins(seed,N),m=t.map(mask);
 return costs.map(cost=>{
  const f=forward(m,cost),oracle={life:f.life,live:Number(f.life===N),energy:f.maxEnergy};
  const v=run(seed,profile,"timeRamp",t,cost);ledger(v);const timeRamp={life:v.steps-Number(!v.live),live:v.live,steps:v.steps,energy:v.energy};
  const arms=Object.fromEntries(modes.map(k=>[k,sim(t,draw,cost,k)]));for(const k of ["local","full"])arms[k]=B.sim(t,d,draw,cost,k);
  for(const a of [...Object.values(arms),timeRamp])A.ok(a.life<=oracle.life&&(!a.live||a.energy<=oracle.energy));
  return {seed,profile,cost,targetHash:digest(m),coinHash:digest(draw),...arms,timeRamp,oracle};
 });
}
function summary(rows){
 A.equal(rows.length,384);A.equal(new Set(rows.map(r=>[r.seed,r.profile,r.cost].join("/"))).size,384);
 const cells={};for(const profile of profiles)for(const cost of costs){
  const rr=rows.filter(r=>r.profile===profile&&r.cost===cost);A.equal(rr.length,64);
  const arms=Object.fromEntries([...modes,"local","full","timeRamp","oracle"].map(k=>[k,{survivors:rr.reduce((s,r)=>s+r[k].live,0),meanLife:avg(rr.map(r=>r[k].life)),...(rr[0][k].net!==undefined?{meanNet:avg(rr.map(r=>r[k].net/(100*N)))}:{}),...(modes.includes(k)?{brier:rr.reduce((s,r)=>s+r[k].brier,0)/rr.reduce((s,r)=>s+r[k].steps,0)}:{})}]));
  const comparisons=Object.fromEntries(["oneRemote","memoryRandom","activeNoMemory"].map(k=>[k,{lifetime:ci(rr.map(r=>(r.memoryActive.life-r[k].life)/N)),survival:ci(rr.map(r=>r.memoryActive.live-r[k].live)),onlyCandidate:rr.filter(r=>r.memoryActive.live&&!r[k].live).length,onlyOther:rr.filter(r=>!r.memoryActive.live&&r[k].live).length,net:ci(rr.map(r=>(r.memoryActive.net-r[k].net)/(100*N)))}]));
  cells[profile+"/"+cost]={arms,comparisons};
 }
 const c=cells["burst/45"],gates=[c.arms.full.survivors>=32,c.arms.memoryActive.survivors>=32,...["oneRemote","memoryRandom","activeNoMemory"].map(k=>c.comparisons[k].lifetime.lo>0),c.comparisons.oneRemote.net.lo>-.05];
 return {stage:158,worlds:rows.length,horizon:N,cells,gates,passed:gates.every(Boolean),promotion:false};
}
if(process.argv[2]==="test"){
 const M=memory();A.equal(M.prior(1,0),1);M.observe(1,0,2);A.equal(M.prior(1,3),.25);M.observe(1,1,3);A.equal(M.prior(1,100),1);M.consume(1,100);A.equal(M.prior(1,101),.25);
 A.equal(query([0,.5,1],0,0,45,true),1);A.equal(query([0,.5,.5],0,1,45,true),2);A.equal(query([1,.3,.8],0,0,45,false),1);
 for(const p of profiles)for(const c of costs)for(const seed of [174900,174901]){
  const t=generate(seed,p,128),d=generate(seed+100000,p,128),draw=coins(seed,128);
  for(const k of modes){const a=sim(t,draw,c,k);A.deepEqual(a,sim(t,draw,c,k));if(k==="oneRemote"){const b=B.sim(t,d,draw,c,k);for(const field of ["live","life","steps","energy","moves","food","offers","waste","overflow","residual","net","readings","observedPositive"])A.equal(a[field],b[field]);}}
 }
 console.log("LIFE158 memory, VOI, exact baseline, sensor budget and replay fixtures passed");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(seed=>profiles.flatMap(p=>world(seed,p)));fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summary(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
