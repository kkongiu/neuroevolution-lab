"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072,CAP=5000,START=2700,profiles=["null","burst"],costs=[15,30,45],seeds=Array.from({length:64},(_,i)=>171000+i);
const src=fs.readFileSync(path.join(__dirname,"bai_life154_matched_clock.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"8cfb804864a7ceb58787582c178d8231975f519b");
const at=src.indexOf("\nfunction summarize(rows)");A.ok(at>0);
const {generate,run,ledger}=new Function("require","__dirname",src.slice(0,at)+"\nreturn {generate,run,ledger};")(require,__dirname);
const mask=t=>t.refill.reduce((m,r,z)=>m|(r>0?1<<z:0),0);
const startState=7, count=3*8;
function transitions(cost){
 return Array.from({length:8},(_,refill)=>Array.from({length:count},(_,s)=>{
  const loc=s>>3,available=(s&7)|refill;
  return Array.from({length:3},(_,a)=>{
   const bit=1<<a;
   return [(a<<3)|(available&~bit),110*Number(Boolean(available&bit))-40-cost*Number(a!==loc)];
  });
 }));
}
function forward(masks,cost,start=START){
 const T=transitions(cost);let v=new Int32Array(count).fill(-1);v[startState]=start;
 const parents=new Int8Array(count*masks.length).fill(-1);let hi=start,end=startState,life=0;
 for(let t=0;t<masks.length;t++){
  const matrix=T[masks[t]],w=new Int32Array(count).fill(-1);let max=-1,best=-1;
  for(let s=0;s<count;s++)if(v[s]>0){
   for(const [next,delta] of matrix[s]){
    const en=Math.min(CAP,v[s]+delta);
    if(en>0&&en>w[next]){
     w[next]=en;parents[t*count+next]=s;
     if(en>max){max=en;best=next;}
    }
   }
  }
  if(best<0)break;
  v=w;life++;hi=max;end=best;
 }
 const route=Array(life);let s=end;
 for(let t=life-1;t>=0;t--){route[t]=s>>3;s=parents[t*count+s];A.ok(s>=0);}
 A.equal(s,startState);
 return {life,maxEnergy:hi,route:route.join("")};
}
function backward(masks,cost){
 // Minimum viable energy for each state at each tick given the full future.
 // Sentinel CAP+1 denotes unreachable even with a full energy reserve.
 let req=new Int32Array(count).fill(1);
 const T=transitions(cost);
 for(let t=masks.length-1;t>=0;t--){
  const w=new Int32Array(count).fill(CAP+1),matrix=T[masks[t]];
  for(let s=0;s<count;s++)for(const [next,delta] of matrix[s]){
   if(req[next]>CAP)continue;
   const need=Math.max(1,req[next]-delta);
   if(need<w[s])w[s]=need;
  }
  req=w;
 }
 return req[startState];
}
function witness(tape,cost,route,start=START){
 let loc=0,energy=start,stock=[1,1,1],moves=0,food=0,overflow=0,offers=0,waste=0,net=0,minEnergy=start;
 for(let t=0;t<route.length;t++){
  const a=Number(route[t]);A.ok(a>=0&&a<3);
  for(let z=0;z<3;z++){
   const ref=tape[t].refill[z];A.ok(Number.isInteger(ref)&&ref>=0);
   const v=stock[z]+ref;offers+=ref;waste+=Math.max(0,v-1);stock[z]=Math.min(1,v);
  }
  const r=stock[a],m=Number(a!==loc),delta=110*r-40-cost*m;
  food+=r;moves+=m;net+=delta;stock[a]=0;loc=a;
  overflow+=Math.max(0,energy+delta-CAP);energy=Math.min(CAP,energy+delta);A.ok(energy>0);
  minEnergy=Math.min(minEnergy,energy);
 }
 const residual=stock.reduce((a,b)=>a+b,0);
 A.equal(3+offers,food+waste+residual);A.equal(energy,start+110*food-40*route.length-cost*moves-overflow);
 return {energy,food,moves,overflow,offers,waste,residual,net,minEnergy};
}
function brute(masks,cost,start){
 let life=0,maxEnergy=start;
 const walk=(t,z,m,e)=>{
  if(t>life){life=t;maxEnergy=e;}else if(t===life)maxEnergy=Math.max(maxEnergy,e);
  if(t===masks.length)return;
  m|=masks[t];
  for(let a=0;a<3;a++){
   const r=(m>>a)&1,ne=Math.min(CAP,e-40-cost*Number(a!==z)+110*r);
   if(ne>0)walk(t+1,a,m&~(1<<a),ne);
  }
 };
 walk(0,0,7,start);
 return {life,maxEnergy};
}
function summarize(rows){
 const stats={};for(const p of profiles)for(const k of costs){
  const rr=rows.filter(x=>x.profile===p&&x.cost===k);A.equal(rr.length,seeds.length);
  const mean=x=>rr.reduce((s,r)=>s+x(r),0)/rr.length;
  stats[p+"/"+k]={feasible:rr.filter(r=>r.oracle.life===N).length,onlineSurvivors:rr.reduce((s,r)=>s+r.online.live,0),meanOracleLife:mean(r=>r.oracle.life),meanOnlineLife:mean(r=>r.online.steps-Number(!r.online.live)),avgWitnessFood:mean(r=>r.oracle.food),avgWitnessMoves:mean(r=>r.oracle.moves),capImpossible:rr.filter(r=>r.minimumInitial>CAP).length};
 }
 const n=stats["burst/45"].feasible;
 return {stage:155,worlds:rows.length,horizon:N,stats,decision:n===0?"none_feasible_in_panel":n<32?"feasible_in_minority":"feasible_in_at_least_half",promotion:false};
}
if(process.argv[2]==="test"){
 let n=0;
 for(const p of profiles)for(const k of costs)for(const s of [171900,171901,171902]){
  const t=generate(s,p,8),m=t.map(mask);
  for(const start of [1,41,85,2700,4999,5000]){
   const {route,...f}=forward(m,k,start);A.deepEqual(f,brute(m,k,start));
   A.equal(witness(t,k,route,start).energy,f.maxEnergy);
   A.equal(f.life===m.length,start>=backward(m,k));n++;
  }
 }
 const empty=Array(100).fill(0);
 A.equal(forward(empty,45,1).life,6); // Three initial meals, then three idle ticks; death is absorbing.
 A.equal(backward(empty,45)>START,true);
 console.log("LIFE155: "+n+" exact exhaustive comparisons, threshold dual, stock and witness ledgers OK");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=[];
 for(const seed of seeds)for(const profile of profiles){
  const tape=generate(seed,profile),m=tape.map(mask);
  for(const cost of costs){
   const f=forward(m,cost),w=witness(tape,cost,f.route),minimumInitial=backward(m,cost);
   const online=run(seed,profile,"timeRamp",tape,cost);ledger(online);
   A.equal(w.energy,f.maxEnergy);A.equal(f.life===N,START>=minimumInitial);
   A.ok(f.life>=online.steps-Number(!online.live));
   A.ok(!online.live||(f.life===N&&w.energy>=online.energy));
   rows.push({seed,profile,cost,minimumInitial,oracle:{...f,...w},online:{live:online.live,steps:online.steps,energy:online.energy},maskSha256:crypto.createHash("sha256").update(Buffer.from(m)).digest("hex")});
  }
 }
 A.equal(new Set(rows.map(r=>[r.seed,r.profile,r.cost].join("/"))).size,384);
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summarize(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
