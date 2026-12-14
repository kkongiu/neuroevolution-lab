"use strict";
const A=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const src=fs.readFileSync(path.join(__dirname,"bai_life159_expiring_stock.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"54d1dc8f975de291261fc062f4ce932fca8548c7");
const B=new Function("require","__dirname",src.slice(0,src.indexOf("\nif(process.argv[2]"))+"\nreturn {generate,mask,coins,ci,avg,N,CAP,START,query,choose,predict,oracle,sim,expiryTape,hash};")(require,__dirname);
const {generate,mask,coins,ci,avg,N,CAP,START,query,choose,predict,oracle,hash}=B;
const modes=["memoryActive","awareActive","blindFixed","learnedActive","learnedRandom","learnedFrozen","full"],rates=[0,1/64,1/8],seeds=Array.from({length:64},(_,i)=>176000+i),cost=45;
function expiry(seed,n,h){
 A.ok(rates.includes(h));const bits=[];
 for(let i=0;bits.length<3*n;i++){const block=crypto.createHash("sha256").update("life159-expiry/"+seed+"/"+i).digest();for(const b of block)bits.push(Number((b&63)<64*h));}
 return Array.from({length:n},(_,i)=>bits[3*i]+2*bits[3*i+1]+4*bits[3*i+2]);
}
const ages=[1,2,3,6,12,24],bucket=n=>n<=1?0:n===2?1:n<=4?2:n<=8?3:n<=16?4:5;
function model(frozen){
 const value=[1,1,1],time=[-1,-1,-1],yes=[0,1].map(bit=>ages.map(age=>8*predict(bit,age,1/64))),total=[0,1].map(()=>Array(6).fill(8)),counts=[0,1].map(()=>Array(6).fill(0));
 const prob=(i,t)=>t===time[i]?value[i]:yes[value[i]][bucket(t-time[i])]/total[value[i]][bucket(t-time[i])];
 function observe(i,r,t){A.ok(t>time[i]&&(r===0||r===1));if(!frozen){const bit=value[i],b=bucket(t-time[i]);yes[bit][b]+=r;total[bit][b]++;counts[bit][b]++;}value[i]=r;time[i]=t;}
 function consume(i,t){value[i]=0;time[i]=t;}
 return {prob,observe,consume,report(){return {counts,probabilities:yes.map((row,j)=>row.map((v,k)=>v/total[j][k])),updates:counts.flat().reduce((s,v)=>s+v,0)};}};
}
function learned(tape,ex,draw,k){
 const M=model(k==="learnedFrozen"),active=k!=="learnedRandom",last=[-1,-1,-1];
 let stock=7,loc=0,energy=START,moves=0,food=0,offers=0,waste=0,expired=0,overflow=0,steps=0,readings=0,brier=0;
 for(let t=0;t<tape.length;t++){
  for(let i=0;i<3;i++){const bit=1<<i,ref=tape[t].refill[i];if(stock&ex[t]&bit){stock&=~bit;expired++;}offers+=ref;waste+=Math.max(0,+Boolean(stock&bit)+ref-1);if(ref)stock|=bit;}
  const obs=i=>+Boolean(stock&(1<<i));
  const prior=[0,1,2].map(i=>M.prob(i,t));const local=obs(loc);M.observe(loc,local,t);prior[loc]=local;
  const z=query(prior,loc,draw[t],cost,active);A.notEqual(z,loc);
  const remote=obs(z);brier+=(prior[z]-remote)**2;M.observe(z,remote,t);prior[z]=remote;readings+=2;
  const a=choose(prior,loc,last,cost),m=+(a!==loc),f=obs(a);
  moves+=m;food+=f;loc=a;stock&=~(1<<a);last[a]=t;M.consume(a,t);
  energy+=110*f-40-cost*m;overflow+=Math.max(0,energy-CAP);energy=Math.min(CAP,energy);steps++;if(energy<=0)break;
 }
 const live=+(steps===tape.length&&energy>0),life=steps-1+live,residual=[0,1,2].reduce((s,i)=>s+Number(Boolean(stock&(1<<i))),0),net=110*food-40*steps-cost*moves;
 const belief=M.report();A.equal(belief.updates,k==="learnedFrozen"?0:2*steps);A.ok(brier>=0&&brier<=steps);
 return {live,life,steps,energy,moves,food,offers,waste,expired,residual,overflow,net,readings,brier,belief};
}
function sim(tape,ex,draw,k,h){return k.startsWith("learned")?learned(tape,ex,draw,k):B.sim(tape,ex,draw,cost,k==="blindFixed"?"awareActive":k,k==="blindFixed"?1/64:h);}
function ledger(r,k,horizon){A.equal(r.net,110*r.food-40*r.steps-cost*r.moves);A.equal(3+r.offers,r.food+r.waste+r.expired+r.residual);A.equal(r.energy,START+r.net-r.overflow);A.equal(r.live,+(r.energy>0&&r.steps===horizon));A.equal(r.life,r.steps-1+r.live);A.equal(r.readings,r.steps*(k==="full"?3:2));}
function world(seed){const t=generate(seed,"burst"),ref=t.map(mask),draw=coins(seed,N);return rates.map(h=>{const ex=expiry(seed,N,h),ceiling=oracle(ref,ex,cost),arms=Object.fromEntries(modes.map(k=>[k,sim(t,ex,draw,k,h)]));for(const k of modes){const a=arms[k];ledger(a,k,N);A.ok(a.life<=ceiling.life&&(!a.live||a.energy<=ceiling.energy));}return {seed,h,cost,refillHash:hash(ref),expiryHash:hash(ex),coinHash:hash(draw),oracle:ceiling,arms};});}
function summary(rows){
 A.equal(rows.length,192);A.equal(new Set(rows.map(r=>r.seed+"/"+r.h)).size,192);const cells={};
 for(const h of rates){const rr=rows.filter(r=>r.h===h);A.equal(rr.length,64);
 const arms=Object.fromEntries(modes.map(k=>[k,{survivors:rr.reduce((s,r)=>s+r.arms[k].live,0),meanLife:avg(rr.map(r=>r.arms[k].life)),meanNet:avg(rr.map(r=>r.arms[k].net/(100*N))),...(k.startsWith("learned")?{brier:rr.reduce((s,r)=>s+r.arms[k].brier,0)/rr.reduce((s,r)=>s+r.arms[k].steps,0),updates:rr.reduce((s,r)=>s+r.arms[k].belief.updates,0)}:{})}]));
 const contrasts=Object.fromEntries(["memoryActive","learnedFrozen","learnedRandom","awareActive","blindFixed"].map(k=>[k,Object.fromEntries([["lifetime","life",N],["survival","live",1],["net","net",100*N]].map(([label,f,d])=>[label,ci(rr.map(r=>(r.arms.learnedActive[f]-r.arms[k][f])/d))]))]));
 cells[h]={oracle:rr.reduce((s,r)=>s+r.oracle.live,0),arms,contrasts};}
 const c=cells[1/8],gates={feasible:c.oracle>=32,visible:c.arms.full.survivors>=32,learnedViable:c.arms.learnedActive.survivors>=32,beatsMemory:c.contrasts.memoryActive.lifetime.lo>0,beatsFrozen:c.contrasts.learnedFrozen.lifetime.lo>0,beatsRandom:c.contrasts.learnedRandom.lifetime.lo>0,netNotWorseThanAware:c.contrasts.awareActive.net.lo>-.05};
 return {stage:160,worlds:rows.length,horizon:N,gates,passed:Object.values(gates).every(Boolean),promotion:false,guardFailure:!gates.feasible||!gates.visible,cells};
}
if(process.argv[2]==="test"){
 const M=model(false),p=M.prob(1,0);M.observe(1,0,0);A.equal(M.report().updates,1);A.ok(M.prob(2,0)<p);M.consume(1,0);A.equal(M.prob(1,0),0);A.equal(M.report().updates,1);
 const F=model(true);F.observe(0,0,0);A.equal(F.report().updates,0);A.equal(F.prob(0,1),predict(0,1,1/64));
 for(const seed of [176900,176901]){const n=256,t=generate(seed,"burst",n),draw=coins(seed,n);A.deepEqual(expiry(seed,n,1/64),B.expiryTape(seed,n));A.ok(expiry(seed,n,0).every(x=>x===0));
 for(const h of rates){const ex=expiry(seed,n,h);A.deepEqual(ex,expiry(seed,n,h));for(const k of modes){const a=sim(t,ex,draw,k,h);ledger(a,k,n);A.deepEqual(a,sim(t,ex,draw,k,h));if(["memoryActive","awareActive","full"].includes(k))A.deepEqual(a,B.sim(t,ex,draw,cost,k,h));if(k.startsWith("learned"))A.equal(a.belief.updates,k==="learnedFrozen"?0:2*a.steps);}}}
 console.log("LIFE160 pass: learned/frozen model fixtures, frozen baseline parity, exact sensing budgets, expiry streams and deterministic ledgers");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(world);fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summary(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
