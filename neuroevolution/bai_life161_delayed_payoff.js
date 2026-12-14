"use strict";
const A=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const N=3072,START=2700,CAP=5000,G=.95,ALPHA=.1,EPS=.10;
const profiles={short:{D:2,Y:260},long:{D:5,Y:440}},costs=[15,45],seeds=Array.from({length:64},(_,i)=>177000+i);
const modes=["greedyImmediate","qLearning","empirical1","empirical3","empirical5","empirical10","exact5","exact10"];
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
function ci(x){A.equal(x.length,64);const mean=avg(x),h=1.998340542520741*Math.sqrt(x.reduce((s,v)=>s+(v-mean)**2,0)/63/64);return {mean,lo:mean-h,hi:mean+h};}
function tape(seed,n){
 const initial=crypto.createHash("sha256").update("life161-initial/"+seed).digest().readUInt32LE(0)%3;
 const draws=Array.from({length:n},(_,t)=>{const b=crypto.createHash("sha256").update("life161-draw/"+seed+"/"+t).digest();return [0,4,8].map(i=>b.readUInt32LE(i)/4294967296);});
 return {initial,draws,hash:crypto.createHash("sha256").update(JSON.stringify([initial,draws])).digest("hex")};
}
function env(profile,cost){
 const {D,Y}=profiles[profile],size=9*(D+2);
 const encode=(loc,crop,medium)=>(loc*(D+2)+crop+1)*3+medium;
 const decode=s=>{const medium=s%3,q=Math.floor(s/3),crop=q%(D+2)-1,loc=Math.floor(q/(D+2));return {loc,crop,medium};};
 function step(s,a){
  const {loc,crop,medium}=decode(s);let nextCrop=crop>0?crop-1:crop,nextMedium=medium>0?medium-1:medium,food=0,invest=0,harvest=0;
  if(a===0)food=55;
  if(a===1){if(crop===-1){nextCrop=D;invest=1;}else if(crop===0){food=Y;nextCrop=-1;harvest=1;}}
  if(a===2&&medium===0){food=100;nextMedium=2;}
  const move=+(a!==loc),reward=food-40-cost*move;
  return {next:encode(a,nextCrop,nextMedium),reward,food,invest,harvest,move};
 }
 return {size,encode,decode,step};
}
function argmax(values,draw){const best=Math.max(...values),ties=values.map((v,i)=>v===best?i:-1).filter(i=>i>=0);return ties[Math.floor(draw*ties.length)];}
function planner(E,known,H){
 const edges=Array.from({length:E.size},()=>Array(3).fill(null));let cache=new Map(),backups=0,learned=0;
 const transition=(s,a)=>known?E.step(s,a):edges[s][a]||{next:s,reward:0};
 function values(s,h){return [0,1,2].map(a=>{backups++;const e=transition(s,a);return e.reward+G*value(e.next,h-1);});}
 function value(s,h){if(!h)return 0;const k=s*(H+1)+h;if(!cache.has(k))cache.set(k,Math.max(...values(s,h)));return cache.get(k);}
 function observe(s,a,e){if(known)return;if(edges[s][a]){A.equal(edges[s][a].next,e.next);A.equal(edges[s][a].reward,e.reward);return;}edges[s][a]={next:e.next,reward:e.reward};learned++;cache=new Map();}
 return {choose(s,d){return argmax(values(s,H),d);},value,observe,report(){return {backups,learned};}};
}
function simulate(profile,cost,mode,T){
 A.ok(modes.includes(mode));const E=env(profile,cost),Q=Array.from({length:E.size},()=>[0,0,0]),experienced=new Set();
 const isQ=mode==="qLearning",empirical=mode.startsWith("empirical"),known=mode.startsWith("exact");
 const P=empirical||known?planner(E,known,Number(mode.match(/\d+$/)[0])):null;
 let s=E.encode(T.initial,-1,0),energy=START,net=0,overflow=0,steps=0,food=0,moves=0,investments=0,harvests=0,qUpdates=0,explores=0,immediateEvaluations=0;
 const start=process.hrtime.bigint();
 for(const [explore,random,tie] of T.draws){
  let a;
  if((empirical||isQ)&&explore<EPS){a=Math.floor(random*3);explores++;}
  else if(isQ)a=argmax(Q[s],tie);
  else if(P)a=P.choose(s,tie);
  else {immediateEvaluations+=3;a=argmax([0,1,2].map(i=>E.step(s,i).reward),tie);}
  const e=E.step(s,a);experienced.add(s*3+a);
  if(isQ){Q[s][a]+=ALPHA*(e.reward+G*Math.max(...Q[e.next])-Q[s][a]);qUpdates++;}
  if(empirical)P.observe(s,a,e);
  steps++;food+=e.food;moves+=e.move;investments+=e.invest;harvests+=e.harvest;net+=e.reward;s=e.next;
  energy+=e.reward;overflow+=Math.max(0,energy-CAP);energy=Math.min(CAP,energy);if(energy<=0)break;
 }
 const cpuWallMs=Number(process.hrtime.bigint()-start)/1e6,live=+(energy>0&&steps===T.draws.length),life=steps-1+live;
 const p=P?P.report():{backups:0,learned:0};
 const row={live,life,steps,energy,net,overflow,food,moves,investments,harvests,uniqueEdges:experienced.size,qUpdates,explores,immediateEvaluations,...p,cpuWallMs};
 ledger(row,cost,T.draws.length,mode);return row;
}
function ledger(r,cost,n,mode){
 A.equal(r.net,r.food-40*r.steps-cost*r.moves);A.equal(r.energy,START+r.net-r.overflow);A.equal(r.live,+(r.energy>0&&r.steps===n));A.equal(r.life,r.steps-1+r.live);
 A.ok(r.harvests<=r.investments&&r.investments-r.harvests<=1&&r.moves<=r.steps&&r.uniqueEdges<=r.steps);
 A.equal(r.qUpdates,mode==="qLearning"?r.steps:0);A.equal(r.learned,mode.startsWith("empirical")?r.uniqueEdges:0);if(!mode.startsWith("empirical")&&mode!=="qLearning")A.equal(r.explores,0);
}
function world(seed){const T=tape(seed,N);return Object.keys(profiles).flatMap(profile=>costs.map(cost=>({seed,profile,cost,tapeHash:T.hash,arms:Object.fromEntries(modes.map(k=>[k,simulate(profile,cost,k,T)]))})));}
function summary(rows){
 A.equal(rows.length,256);A.equal(new Set(rows.map(r=>[r.seed,r.profile,r.cost].join("/"))).size,256);
 const cells={};for(const profile of Object.keys(profiles))for(const cost of costs){
  const rr=rows.filter(r=>r.profile===profile&&r.cost===cost);A.equal(rr.length,64);
  const arms=Object.fromEntries(modes.map(k=>[k,{survivors:rr.reduce((s,r)=>s+r.arms[k].live,0),meanNet:avg(rr.map(r=>r.arms[k].net/(100*N))),...Object.fromEntries(["life","moves","investments","harvests","uniqueEdges","qUpdates","explores","backups","immediateEvaluations","cpuWallMs"].map(f=>[f,avg(rr.map(r=>r.arms[k][f]))]))}]));
  const contrast=(a,b)=>ci(rr.map(r=>(r.arms[a].net-r.arms[b].net)/(100*N)));
  cells[profile+"/"+cost]={arms,contrasts:{task:contrast("exact10","greedyImmediate"),h10v1:contrast("empirical10","empirical1"),h10v3:contrast("empirical10","empirical3"),h10vQ:contrast("empirical10","qLearning"),h10vExact:contrast("empirical10","exact10"),h5vQ:contrast("empirical5","qLearning")}};
 }
 const c=cells["long/45"],gates={taskDiscrimination:c.contrasts.task.lo>0,planningVsOne:c.contrasts.h10v1.lo>0,planningVsThree:c.contrasts.h10v3.lo>0,planningVsQ:c.contrasts.h10vQ.lo>0,viability:c.arms.empirical10.survivors/64>=.95,noninferiorityKnown:c.contrasts.h10vExact.lo>-.05};
 return {stage:161,worlds:rows.length,horizon:N,steps:rows.reduce((s,r)=>s+Object.values(r.arms).reduce((a,v)=>a+v.steps,0),0),gates,passed:Object.values(gates).every(Boolean),promotion:false,cells};
}
if(process.argv[2]==="test"){
 for(const profile of Object.keys(profiles))for(const cost of costs){
  const E=env(profile,cost),{D,Y}=profiles[profile],initial=E.encode(0,-1,0);
  let e=E.step(initial,1);A.equal(e.food,0);A.equal(e.invest,1);A.equal(E.decode(e.next).crop,D);
  for(let i=0;i<D;i++){e=E.step(e.next,0);A.equal(e.food,55);}
  A.equal(E.decode(e.next).crop,0);e=E.step(e.next,1);A.equal(e.food,Y);A.equal(e.harvest,1);A.equal(E.decode(e.next).crop,-1);
  e=E.step(initial,2);A.equal(e.food,100);A.equal(E.decode(e.next).medium,2);e=E.step(e.next,2);A.equal(e.food,0);A.equal(E.decode(e.next).medium,1);
  const exact=planner(E,true,5),one=planner(E,true,1);
  const exhaustive=(s,h)=>h?Math.max(...[0,1,2].map(a=>{const e=E.step(s,a);return e.reward+G*exhaustive(e.next,h-1);})):0;
  for(let s=0;s<E.size;s++){for(let h=1;h<=5;h++)A.ok(Math.abs(exact.value(s,h)-exhaustive(s,h))<1e-10);for(const d of [.1,.5,.9])A.equal(one.choose(s,d),argmax([0,1,2].map(a=>E.step(s,a).reward),d));}
  const learned=planner(E,false,3);A.equal(learned.value(initial,3),0);A.equal(learned.report().learned,0);const observed=E.step(initial,0);learned.observe(initial,0,observed);A.ok(learned.value(initial,3)>0);learned.observe(initial,0,observed);A.equal(learned.report().learned,1);
  for(const seed of [177900,177901]){const T=tape(seed,256);A.deepEqual(T,tape(seed,256));for(const mode of modes){const {cpuWallMs,...a}=simulate(profile,cost,mode,T),{cpuWallMs:ms,...b}=simulate(profile,cost,mode,T);A.deepEqual(a,b);}}
 }
 console.log("LIFE161 pass: delayed payoff timing, DP/exhaustive parity, greedy H1 equivalence, observed-edge isolation, deterministic ledgers");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(world);fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summary(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
