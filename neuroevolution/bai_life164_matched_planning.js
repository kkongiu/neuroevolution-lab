"use strict";
const A=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const src=fs.readFileSync(path.join(__dirname,"bai_life163_history.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"51cff49c9a442075d5a48eb45e84b9c0bb375cd2");
const L=new Function("require","__dirname",src.slice(0,src.indexOf("\nif(process.argv[2]"))+"\nreturn {B,history,simulate,ledger};")(require,__dirname);
const {N,START,CAP,G,EPS,profiles,costs,avg,ci,tape,env,argmax,initial,sense}=L.B;
const H=10,BUDGET=128,REFRESH=32,seeds=Array.from({length:64},(_,i)=>180000+i);
const matched=["raw128","coarse128","struct128"],modes=[...matched,"rawFrozen","structFrozen"];
function coarseHistory(){
 const latest=[null,null],times=[null,null],bucket=n=>n<=1?n:n<=3?2:n<=7?4:8;
 return {read(o,t){const j=o.loc-1;if(j>=0){latest[j]=j===0?o.crop:o.medium;times[j]=t;}
 return JSON.stringify([o.loc,...latest.map((v,i)=>[v,times[i]===null?null:bucket(t-times[i])])]);}};
}
function structural(profile){
 const D=profiles[profile].D; let crop=-2,medium=-1;
 return {read(o){if(o.crop!==-2)crop=o.crop;if(o.medium!==-1)medium=o.medium;
 return JSON.stringify([o.loc,crop,medium]);},
 advance(a){if(crop!==-2){if(a===1&&crop===-1)crop=D;else if(a===1&&crop===0)crop=-1;else if(crop>0)crop--;}
 if(medium!==-1){if(a===2&&medium===0)medium=2;else if(medium>0)medium--;}}};
}
function planner(cap){
 const model=new Map();let q=new Map(),backups=0,edgeReads=0,refreshes=0,capHits=0,maxRows=0,outside=0;
 function add(s){if(!model.has(s))model.set(s,{visits:0,edges:Array.from({length:3},()=>({n:0,reward:0,to:new Map()}))});return model.get(s);}
 function observe(s,a,next,reward){const r=add(s);r.visits++;add(next);const e=r.edges[a];e.n++;e.reward+=reward;e.to.set(next,(e.to.get(next)||0)+1);}
 function refresh(current){
  add(current);
  const rest=[...model.keys()].filter(k=>k!==current)
    .sort((a,b)=>model.get(b).visits-model.get(a).visits||(a<b?-1:a>b?1:0));
  const keys=[current,...rest.slice(0,cap-1)];
  capHits+=+(model.size>cap);maxRows=Math.max(maxRows,keys.length);
  let prev=new Map();for(let i=0;i<H;i++){
   const next=new Map(),now=new Map();
   for(const k of keys){
    const row=model.get(k).edges.map(e=>{if(!e.n)return G*(prev.get(k)||0);
     let weighted=0;for(const [ns,count] of e.to){edgeReads++;weighted+=count*(prev.get(ns)||0);}
     return (e.reward+G*weighted)/e.n;
    });
    now.set(k,row);next.set(k,Math.max(...row));backups+=3;
   }
   q=now;prev=next;
  }refreshes++;
 }
 return {observe,refresh,choose(s,d){if(!q.has(s))outside++;return argmax(q.get(s)||[0,0,0],d);},
 report:()=>({backups,edgeReads,refreshes,capHits,maxRows,outside,representations:model.size})};
}
function simulate(seed,profile,cost,k,T){
 if(k==="rawFrozen")return L.simulate(seed,profile,cost,"historyH10",T);
 if(k==="structFrozen")return L.simulate(seed,profile,cost,"memoryH10",T);
 const E=env(profile,cost),M=k==="raw128"?L.history():k==="coarse128"?coarseHistory():structural(profile),P=planner(BUDGET);
 let s=initial(seed,profile,T,E),energy=START,overflow=0,steps=0,food=0,moves=0,net=0,investments=0,harvests=0,explores=0;
 const initialState=s,start=process.hrtime.bigint();let r=M.read(sense(E,s),0);
 for(const [explore,random,tie] of T.draws){
  if(steps%REFRESH===0)P.refresh(r);
  const a=explore<EPS?(explores++,Math.floor(3*random)):P.choose(r,tie);
  const e=E.step(s,a);M.advance?.(a);const next=M.read(sense(E,e.next),steps+1);
  P.observe(r,a,next,e.reward);s=e.next;r=next;
  steps++;food+=e.food;moves+=e.move;net+=e.reward;investments+=e.invest;harvests+=e.harvest;
  energy+=e.reward;overflow+=Math.max(0,energy-CAP);energy=Math.min(energy,CAP);if(energy<=0)break;
 }
 const cpuWallMs=Number(process.hrtime.bigint()-start)/1e6,live=+(steps===T.draws.length&&energy>0),p=P.report();
 A.equal(energy,START+net-overflow);A.equal(net,food-40*steps-cost*moves);A.ok(Math.abs(investments-harvests)<=1);
 A.ok(p.backups<=p.refreshes*BUDGET*3*H&&p.maxRows<=BUDGET);A.equal(p.refreshes,Math.ceil(steps/REFRESH));
 A.ok(p.capHits<=p.refreshes&&p.outside<=steps-explores);
 return {initialState,live,life:steps-1+live,steps,energy,overflow,food,moves,net,investments,harvests,explores,cpuWallMs,...p};
}
function world(seed){const T=tape(seed,N);return Object.keys(profiles).flatMap(profile=>costs.map(cost=>({seed,profile,cost,tapeHash:T.hash,arms:Object.fromEntries(modes.map(k=>[k,simulate(seed,profile,cost,k,T)]))})));}
function summary(rows){
 const cells={};for(const profile of Object.keys(profiles))for(const cost of costs){
  const rr=rows.filter(r=>r.profile===profile&&r.cost===cost);A.equal(rr.length,64);A.equal(new Set(rr.map(x=>x.seed)).size,64);
  const arms=Object.fromEntries(modes.map(k=>[k,{survivors:rr.reduce((s,r)=>s+r.arms[k].live,0),meanNet:avg(rr.map(r=>r.arms[k].net/(100*N))),
    ...Object.fromEntries(["life","backups","cpuWallMs",...(matched.includes(k)?["edgeReads","capHits","outside","representations","maxRows"]:[])].map(f=>[f,avg(rr.map(r=>r.arms[k][f]))]))}]));
  const diff=(a,b)=>ci(rr.map(r=>(r.arms[a].net-r.arms[b].net)/(100*N)));
  cells[profile+"/"+cost]={arms,contrasts:{coarseVsRaw:diff("coarse128","raw128"),coarseVsStruct:diff("coarse128","struct128"),
    rawVsRawFrozen:diff("raw128","rawFrozen"),structVsStructFrozen:diff("struct128","structFrozen")}};
 }
 const c=cells["long/45"],gates={structViable:c.arms.struct128.survivors>=61,coarseViable:c.arms.coarse128.survivors>=61,
   coarseBetterThanRaw:c.contrasts.coarseVsRaw.lo>0,coarseNotInferiorToStruct:c.contrasts.coarseVsStruct.lo>-.05};
 return {stage:164,worlds:rows.length,horizon:N,planningStateCap:BUDGET,steps:rows.reduce((s,r)=>s+Object.values(r.arms).reduce((a,v)=>a+v.steps,0),0),gates,passed:Object.values(gates).every(Boolean),promotion:false,cells};
}
if(process.argv[2]==="test"){
 const C=coarseHistory();A.equal(C.read({loc:1,crop:4},0),'[1,[4,0],[null,null]]');
 A.equal(C.read({loc:0},2),C.read({loc:0},3));A.equal(C.read({loc:0},8),C.read({loc:0},12));
 const P=planner(2);P.observe("a",2,"b",100);P.observe("a",2,"c",100);P.refresh("a");A.equal(P.choose("a",.1),2);
 A.equal(P.report().maxRows,2);A.equal(P.report().backups,2*3*H);A.equal(P.report().capHits,1);
 for(const seed of [180900,180901])for(const profile of Object.keys(profiles))for(const cost of costs){
  const T=tape(seed,256);
  for(const k of modes){const {cpuWallMs,...a}=simulate(seed,profile,cost,k,T),{cpuWallMs:ms,...b}=simulate(seed,profile,cost,k,T);A.deepEqual(a,b);}
 }
 const a=simulate(180900,"long",45,"coarse128",tape(180900,256));
 const fake=Array.from({length:64},(_,i)=>180900+i).flatMap(seed=>Object.keys(profiles).flatMap(profile=>costs.map(cost=>({seed,profile,cost,arms:Object.fromEntries(modes.map(k=>[k,a]))}))));
 A.equal(summary(fake).steps,256*5*a.steps);
 console.log("LIFE164 pass: opaque coarse history, shared planner cap, accounting, deterministic trial and summary");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(world);fs.mkdirSync(out,{recursive:true});
 fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summary(rows)));
}else throw Error("test | run OUT");
