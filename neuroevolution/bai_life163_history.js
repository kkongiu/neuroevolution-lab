"use strict";
const A=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const src=fs.readFileSync(path.join(__dirname,"bai_life162_hidden_clocks.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"e7df84554d470390895fdd24b917acbe674d4838");
const B=new Function("require","__dirname",src.slice(0,src.indexOf("\nif(process.argv[2]"))+"\nreturn {N,START,CAP,G,ALPHA,EPS,profiles,costs,avg,ci,tape,env,argmax,initial,sense,simulate};")(require,__dirname);
const {N,START,CAP,G,ALPHA,EPS,profiles,costs,avg,ci,tape,env,argmax,initial,sense}=B;
const modes=["historyQ","historyH1","historyH3","historyH10","reactiveH10","memoryH10","fullH10","exactH10"],seeds=Array.from({length:64},(_,i)=>179000+i);
function history(){
 const last=[null,null],times=[null,null];
 return {read(o,t){if(o.loc===1){last[0]=o.crop;times[0]=t;}if(o.loc===2){last[1]=o.medium;times[1]=t;}
  return JSON.stringify([o.loc,...last.map((v,i)=>[v,times[i]===null?null:Math.min(8,t-times[i])])]);}};
}
function learner(H){
 const states=new Map();let table=new Map(),backups=0,transitions=0,uniqueEdges=0,refreshes=0;
 function add(s){if(!states.has(s))states.set(s,Array.from({length:3},()=>({n:0,reward:0,to:new Map()})));return states.get(s);}
 function observe(s,a,next,reward){const e=add(s)[a];add(next);if(!e.n)uniqueEdges++;if(!e.to.has(next))transitions++;e.n++;e.reward+=reward;e.to.set(next,(e.to.get(next)||0)+1);}
 function refresh(){let prev=new Map();for(let h=1;h<=H;h++){
  const v=new Map(),q=new Map();
  for(const [s,edges] of states){const row=edges.map(e=>{if(!e.n)return G*(prev.get(s)||0);let sum=0;for(const [ns,count] of e.to)sum+=count*(prev.get(ns)||0);return (e.reward+G*sum)/e.n;});backups+=3;q.set(s,row);v.set(s,Math.max(...row));}prev=v;table=q;
 }refreshes++;}
 return {observe,refresh,choose(s,d){return argmax(table.get(s)||[0,0,0],d);},report:()=>({backups,transitions,uniqueEdges,refreshes,representations:states.size})};
}
function simulate(seed,profile,cost,mode,T){
 if(!mode.startsWith("history"))return B.simulate(seed,profile,cost,mode,T);
 const E=env(profile,cost),H=history(),isQ=mode==="historyQ",P=isQ?null:learner(Number(mode.match(/\d+$/)[0])),Q=new Map(),seen=new Set(),edges=new Set();
 const q=s=>{if(!Q.has(s))Q.set(s,[0,0,0]);return Q.get(s);};
 let s=initial(seed,profile,T,E),energy=START,net=0,overflow=0,steps=0,food=0,moves=0,investments=0,harvests=0,qUpdates=0,explores=0;
 const initialState=s,start=process.hrtime.bigint();let r=H.read(sense(E,s),0);seen.add(r);
 for(const [explore,random,tie] of T.draws){
  if(P&&steps%32===0)P.refresh();
  let a;if(explore<EPS){a=Math.floor(random*3);explores++;}else a=isQ?argmax(q(r),tie):P.choose(r,tie);
  const e=E.step(s,a),next=H.read(sense(E,e.next),steps+1);seen.add(next);edges.add(r+"/"+a);
  if(isQ){q(r)[a]+=ALPHA*(e.reward+G*Math.max(...q(next))-q(r)[a]);qUpdates++;}
  else P.observe(r,a,next,e.reward);
  steps++;food+=e.food;moves+=e.move;investments+=e.invest;harvests+=e.harvest;net+=e.reward;s=e.next;r=next;
  energy+=e.reward;overflow+=Math.max(0,energy-CAP);energy=Math.min(CAP,energy);if(energy<=0)break;
 }
 const cpuWallMs=Number(process.hrtime.bigint()-start)/1e6,live=+(energy>0&&steps===T.draws.length),life=steps-1+live;
 const p=P?P.report():{backups:0,transitions:0,refreshes:0,uniqueEdges:edges.size,representations:seen.size};
 A.equal(p.uniqueEdges,edges.size);A.equal(p.representations,seen.size);
 const row={live,life,steps,energy,net,overflow,food,moves,investments,harvests,qUpdates,explores,initialState,...p,cpuWallMs};ledger(row,cost,T.draws.length,mode);return row;
}
function ledger(r,cost,n,mode){
 A.equal(r.net,r.food-40*r.steps-cost*r.moves);A.equal(r.energy,START+r.net-r.overflow);A.equal(r.live,+(r.energy>0&&r.steps===n));A.equal(r.life,r.steps-1+r.live);
 A.ok(r.harvests<=r.investments+1&&r.investments-r.harvests<=1&&r.moves<=r.steps&&r.uniqueEdges<=r.steps);
 if(mode.startsWith("history")){A.equal(r.qUpdates,mode==="historyQ"?r.steps:0);if(mode!=="historyQ")A.equal(r.refreshes,Math.ceil(r.steps/32));}
}
function world(seed){const T=tape(seed,N);return Object.keys(profiles).flatMap(profile=>costs.map(cost=>({seed,profile,cost,tapeHash:T.hash,arms:Object.fromEntries(modes.map(k=>[k,simulate(seed,profile,cost,k,T)]))})));}
function summary(rows){
 A.equal(rows.length,256);A.equal(new Set(rows.map(r=>[r.seed,r.profile,r.cost].join("/"))).size,256);const cells={};
 for(const profile of Object.keys(profiles))for(const cost of costs){
  const rr=rows.filter(r=>r.profile===profile&&r.cost===cost);A.equal(rr.length,64);
  const arms=Object.fromEntries(modes.map(k=>[k,{survivors:rr.reduce((s,r)=>s+r.arms[k].live,0),meanNet:avg(rr.map(r=>r.arms[k].net/(100*N))),...Object.fromEntries(["life","moves","investments","harvests","uniqueEdges","transitions","qUpdates","explores","backups","cpuWallMs",...(k.startsWith("history")?["representations"]:[])].map(f=>[f,avg(rr.map(r=>r.arms[k][f]))]))}]));
  const contrast=(a,b)=>ci(rr.map(r=>(r.arms[a].net-r.arms[b].net)/(100*N)));
  cells[profile+"/"+cost]={arms,contrasts:{historyVsReactive:contrast("historyH10","reactiveH10"),historyVsOne:contrast("historyH10","historyH1"),historyVsQ:contrast("historyH10","historyQ"),historyVsStructural:contrast("historyH10","memoryH10"),historyVsThree:contrast("historyH10","historyH3"),historyVsFull:contrast("historyH10","fullH10")}};
 }
 const c=cells["long/45"],gates={exactViable:c.arms.exactH10.survivors/64>=.95,historyViable:c.arms.historyH10.survivors/64>=.95,historyVsReactive:c.contrasts.historyVsReactive.lo>0,historyVsOne:c.contrasts.historyVsOne.lo>0,historyVsQ:c.contrasts.historyVsQ.lo>0,historyVsStructural:c.contrasts.historyVsStructural.lo>-.05};
 return {stage:163,worlds:rows.length,horizon:N,steps:rows.reduce((s,r)=>s+Object.values(r.arms).reduce((a,v)=>a+v.steps,0),0),gates,passed:Object.values(gates).every(Boolean),promotion:false,cells};
}
if(process.argv[2]==="test"){
 const H=history();H.read({loc:1,crop:5,medium:-1},0);A.equal(H.read({loc:0,crop:-2,medium:-1},1),'[0,[5,1],[null,null]]');A.equal(H.read({loc:0,crop:-2,medium:-1},20),'[0,[5,8],[null,null]]');
 const P=learner(1);P.refresh();A.equal(P.choose("a",.1),0);P.observe("a",2,"b",100);P.refresh();A.equal(P.choose("a",.1),2);P.observe("a",2,"a",-300);P.refresh();A.equal(P.choose("a",.1),0);A.equal(P.report().transitions,2);
 for(const profile of Object.keys(profiles))for(const cost of costs){
  const E=env(profile,cost),h1=history(),h2=history();A.equal(h1.read(sense(E,E.encode(0,0,0)),0),h2.read(sense(E,E.encode(0,profiles[profile].D,2)),0));
  for(const seed of [179900,179901]){const T=tape(seed,256);A.deepEqual(T,tape(seed,256));for(const mode of modes){const {cpuWallMs,...a}=simulate(seed,profile,cost,mode,T),{cpuWallMs:ms,...b}=simulate(seed,profile,cost,mode,T);A.deepEqual(a,b);ledger(a,cost,256,mode);if(!mode.startsWith("history")){const {cpuWallMs:t,...c}=B.simulate(seed,profile,cost,mode,T);A.deepEqual(a,c);}}}
 }
 const sample=Object.fromEntries(modes.map(k=>[k,simulate(179900,"long",45,k,tape(179900,16))]));const fake=seeds.flatMap(seed=>Object.keys(profiles).flatMap(profile=>costs.map(cost=>({seed,profile,cost,arms:sample}))));A.equal(summary(fake).steps,Object.values(sample).reduce((s,r)=>s+r.steps,0)*256);
 console.log("LIFE163 pass: opaque observation history, capped age, hidden-state boundary, transition isolation, frozen parity, deterministic ledger and summary fixture");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(world);fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summary(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
