"use strict";
const A=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const src=fs.readFileSync(path.join(__dirname,"bai_life161_delayed_payoff.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"cf09143d6f24192b64c4c40ad9b1ca3f42a68c0c");
const B=new Function("require","__dirname",src.slice(0,src.indexOf("\nif(process.argv[2]"))+"\nreturn {N,START,CAP,G,ALPHA,EPS,profiles,costs,avg,ci,tape,env,argmax,planner};")(require,__dirname);
const {N,START,CAP,G,ALPHA,EPS,profiles,costs,avg,ci,tape,env,argmax}=B;
const modes=["reactiveQ","memoryQ","reactiveH10","memoryH1","memoryH3","memoryH10","fullH10","exactH10"],seeds=Array.from({length:64},(_,i)=>178000+i);
function initial(seed,profile,T,E){const h=crypto.createHash("sha256").update("life162-initial/"+seed+"/"+profile).digest(),D=profiles[profile].D;return E.encode(T.initial,h.readUInt32LE(0)%(D+2)-1,h.readUInt32LE(4)%3);}
function sense(E,s,full=false){const {loc,crop,medium}=E.decode(s);return {loc,crop:full||loc===1?crop:-2,medium:full||loc===2?medium:-1};}
function representation(profile,keep){
 const D=profiles[profile].D,size=12*(D+3),encode=(loc,crop,medium)=>(loc*(D+3)+crop+2)*4+medium+1;
 let crop=-2,medium=-1;
 function read(o){if(!keep){crop=-2;medium=-1;}if(o.crop!==-2)crop=o.crop;if(o.medium!==-1)medium=o.medium;return encode(o.loc,crop,medium);}
 function advance(a){if(!keep)return;if(crop!==-2){if(a===1&&crop===-1)crop=D;else if(a===1&&crop===0)crop=-1;else if(crop>0)crop--;}if(medium!==-1){if(a===2&&medium===0)medium=2;else if(medium>0)medium--;}}
 return {size,encode,read,advance,report:()=>({crop,medium})};
}
function empirical(size,H){
 const model=Array.from({length:size*3},()=>new Map()),counts=new Uint32Array(size*3),rewardSums=new Float64Array(size*3);
 let table=new Float64Array(size*3),backups=0,transitions=0,refreshes=0,uniqueEdges=0;
 function observe(s,a,next,reward){const i=s*3+a,m=model[i];if(!counts[i])uniqueEdges++;if(!m.has(next))transitions++;counts[i]++;rewardSums[i]+=reward;m.set(next,(m.get(next)||0)+1);}
 function refresh(){
  let prev=new Float64Array(size);
  const known=[];for(let i=0;i<counts.length;i++)if(counts[i])known.push(i);
  for(let h=1;h<=H;h++){
   const next=new Float64Array(size);
   for(let i=0;i<size*3;i++)table[i]=G*prev[Math.floor(i/3)];
   for(const i of known){let expected=0;for(const [ns,count] of model[i])expected+=count*prev[ns];table[i]=(rewardSums[i]+G*expected)/counts[i];}
   for(let s=0;s<size;s++)next[s]=Math.max(table[s*3],table[s*3+1],table[s*3+2]);
   backups+=size*3;prev=next;
  }refreshes++;
 }
 return {observe,refresh,choose(s,d){return argmax([table[s*3],table[s*3+1],table[s*3+2]],d);},report:()=>({backups,transitions,refreshes,uniqueEdges})};
}
function simulate(seed,profile,cost,mode,T){
 A.ok(modes.includes(mode));const E=env(profile,cost),isQ=mode.endsWith("Q"),exact=mode==="exactH10",full=mode==="fullH10",R=representation(profile,mode.startsWith("memory"));
 const P=isQ||exact?null:empirical(R.size,Number(mode.match(/\d+$/)[0])),K=exact?B.planner(E,true,10):null,Q=Array.from({length:R.size},()=>[0,0,0]),experienced=new Set();
 let s=initial(seed,profile,T,E),energy=START,net=0,overflow=0,steps=0,food=0,moves=0,investments=0,harvests=0,qUpdates=0,explores=0,unknownDecisions=0;
 let r=R.read(sense(E,s,full));const start=process.hrtime.bigint(),initialState=s;
 for(const [explore,random,tie] of T.draws){
  if(P&&steps%32===0)P.refresh();
  if(!full&&!exact){const m=R.report();unknownDecisions+=+(m.crop===-2||m.medium===-1);}
  let a;if(!exact&&explore<EPS){a=Math.floor(random*3);explores++;}else if(exact)a=K.choose(s,tie);else if(isQ)a=argmax(Q[r],tie);else a=P.choose(r,tie);
  const e=E.step(s,a);R.advance(a);const next=R.read(sense(E,e.next,full));experienced.add((exact?s:r)*3+a);
  if(isQ){Q[r][a]+=ALPHA*(e.reward+G*Math.max(...Q[next])-Q[r][a]);qUpdates++;}
  if(P)P.observe(r,a,next,e.reward);
  steps++;food+=e.food;moves+=e.move;investments+=e.invest;harvests+=e.harvest;net+=e.reward;s=e.next;r=next;
  energy+=e.reward;overflow+=Math.max(0,energy-CAP);energy=Math.min(CAP,energy);if(energy<=0)break;
 }
 const cpuWallMs=Number(process.hrtime.bigint()-start)/1e6,live=+(energy>0&&steps===T.draws.length),life=steps-1+live;
 const p=P?P.report():{backups:K?K.report().backups:0,transitions:0,refreshes:0,uniqueEdges:experienced.size};
 const row={live,life,steps,energy,net,overflow,food,moves,investments,harvests,qUpdates,explores,unknownDecisions,initialState,...p,cpuWallMs};
 ledger(row,cost,T.draws.length,mode);A.equal(row.uniqueEdges,experienced.size);return row;
}
function ledger(r,cost,n,mode){
 A.equal(r.net,r.food-40*r.steps-cost*r.moves);A.equal(r.energy,START+r.net-r.overflow);A.equal(r.live,+(r.energy>0&&r.steps===n));A.equal(r.life,r.steps-1+r.live);
 A.ok(r.harvests<=r.investments+1&&r.investments-r.harvests<=1&&r.moves<=r.steps&&r.uniqueEdges<=r.steps);
 A.equal(r.qUpdates,mode.endsWith("Q")?r.steps:0);if(mode==="exactH10")A.equal(r.explores,0);else if(!mode.endsWith("Q"))A.equal(r.refreshes,Math.ceil(r.steps/32));
}
function world(seed){const T=tape(seed,N);return Object.keys(profiles).flatMap(profile=>costs.map(cost=>({seed,profile,cost,tapeHash:T.hash,arms:Object.fromEntries(modes.map(k=>[k,simulate(seed,profile,cost,k,T)]))})));}
function summary(rows){
 A.equal(rows.length,256);A.equal(new Set(rows.map(r=>[r.seed,r.profile,r.cost].join("/"))).size,256);const cells={};
 for(const profile of Object.keys(profiles))for(const cost of costs){
  const rr=rows.filter(r=>r.profile===profile&&r.cost===cost);A.equal(rr.length,64);
  const arms=Object.fromEntries(modes.map(k=>[k,{survivors:rr.reduce((s,r)=>s+r.arms[k].live,0),meanNet:avg(rr.map(r=>r.arms[k].net/(100*N))),...Object.fromEntries(["life","moves","investments","harvests","uniqueEdges","transitions","qUpdates","explores","backups","unknownDecisions","cpuWallMs"].map(f=>[f,avg(rr.map(r=>r.arms[k][f]))]))}]));
  const contrast=(a,b)=>ci(rr.map(r=>(r.arms[a].net-r.arms[b].net)/(100*N)));
  cells[profile+"/"+cost]={arms,contrasts:{memoryVsReactive:contrast("memoryH10","reactiveH10"),memoryVsOne:contrast("memoryH10","memoryH1"),memoryVsQ:contrast("memoryH10","memoryQ"),memoryVsFull:contrast("memoryH10","fullH10"),memoryVsThree:contrast("memoryH10","memoryH3"),memoryQVsReactiveQ:contrast("memoryQ","reactiveQ")}};
 }
 const c=cells["long/45"],gates={exactViable:c.arms.exactH10.survivors/64>=.95,memoryViable:c.arms.memoryH10.survivors/64>=.95,memoryVsReactive:c.contrasts.memoryVsReactive.lo>0,memoryVsOne:c.contrasts.memoryVsOne.lo>0,memoryVsQ:c.contrasts.memoryVsQ.lo>0,memoryVsFull:c.contrasts.memoryVsFull.lo>-.05};
 return {stage:162,worlds:rows.length,horizon:N,steps:rows.reduce((s,r)=>s+Object.values(r.arms).reduce((a,v)=>a+v.steps,0),0),gates,passed:Object.values(gates).every(Boolean),promotion:false,cells};
}
if(process.argv[2]==="test"){
 for(const profile of Object.keys(profiles))for(const cost of costs){
  const E=env(profile,cost),D=profiles[profile].D,R=representation(profile,true);
  A.deepEqual(sense(E,E.encode(0,0,0)),sense(E,E.encode(0,D,2)));
  R.read(sense(E,E.encode(0,D,2)));A.deepEqual(R.report(),{crop:-2,medium:-1});
  let s=E.encode(1,-1,0);R.read(sense(E,s));R.advance(1);s=E.step(s,1).next;R.read(sense(E,s));A.equal(R.report().crop,D);A.equal(R.report().medium,-1);
  R.advance(2);s=E.step(s,2).next;R.read(sense(E,s));A.deepEqual(R.report(),{crop:E.decode(s).crop,medium:E.decode(s).medium});
  for(const a of [0,1,2,0,2,1,1,0,0,1]){R.advance(a);s=E.step(s,a).next;R.read(sense(E,s));const d=E.decode(s);A.deepEqual(R.report(),{crop:d.crop,medium:d.medium});}
  const F=representation(profile,false),seen=new Set();for(let state=0;state<E.size;state++)seen.add(F.read(sense(E,state,true)));A.equal(seen.size,E.size);
  const P=empirical(2,1);P.refresh();A.equal(P.choose(0,.1),0);P.observe(0,2,1,100);P.refresh();A.equal(P.choose(0,.1),2);P.observe(0,2,0,-300);P.refresh();A.equal(P.choose(0,.1),0);A.equal(P.report().transitions,2);
  for(const seed of [178900,178901]){const T=tape(seed,256);A.deepEqual(T,tape(seed,256));for(const mode of modes){const {cpuWallMs,...a}=simulate(seed,profile,cost,mode,T),{cpuWallMs:ms,...b}=simulate(seed,profile,cost,mode,T);A.deepEqual(a,b);}}
 }
 // Test the output aggregator without running the confirmatory tapes.
 const fake={live:1,net:1,life:2,moves:0,investments:0,harvests:0,uniqueEdges:0,transitions:0,qUpdates:0,explores:0,backups:0,unknownDecisions:0,cpuWallMs:0,steps:2};
 const fixture=Array.from({length:64},(_,i)=>178900+i).flatMap(seed=>Object.keys(profiles).flatMap(profile=>costs.map(cost=>({seed,profile,cost,arms:Object.fromEntries(modes.map(k=>[k,fake]))}))));
 A.equal(summary(fixture).steps,256*8*2);
 console.log("LIFE162 pass: hidden observation boundary, unknown clocks, deterministic memory propagation, full encoding, empirical transition fixture and deterministic ledger");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(world);fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summary(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
