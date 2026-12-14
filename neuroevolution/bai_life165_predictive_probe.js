"use strict";
const A=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const src=fs.readFileSync(path.join(__dirname,"bai_life161_delayed_payoff.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"cf09143d6f24192b64c4c40ad9b1ca3f42a68c0c");
const {env,ci,avg}=new Function("require","__dirname",src.slice(0,src.indexOf("\nif(process.argv[2]"))+"\nreturn {env,ci,avg};")(require,__dirname);
const delays=[1,2,3,4,5,6,7,8], training=Array.from({length:64},(_,i)=>181000+i),test=Array.from({length:64},(_,i)=>182000+i);
const bits=(seed)=>crypto.createHash("sha256").update("life165/context/"+seed).digest();
function feedback(seed,delay,plan,regime){
 const b=bits(seed),profile=b[0]&1?"short":"long",E=env(profile,[15,45][b[1]&1]);
 let s=E.encode(b[2]%3,-1,b[3]%3);
 const a=regime==="null"?(b[4]&1):plan;
 s=E.step(s,a).next;
 for(let t=1;t<delay;t++)s=E.step(s,0).next;
 return Number(E.step(s,1).food>0);
}
function cases(seeds){return seeds.flatMap(seed=>["informative","null"].flatMap(regime=>delays.flatMap(delay=>
 [0,1].map(plan=>({seed,regime,delay,plan,y:feedback(seed,delay,plan,regime)})))));}
function fit(rows,action){
 const stats=new Map();
 const key=(regime,delay,plan)=>[regime,delay,action?plan:"pooled"].join("/");
 for(const {regime,delay,plan,y} of rows){
  const k=key(regime,delay,plan),v=stats.get(k)||[0,0];v[0]+=y;v[1]++;stats.set(k,v);
 }
 return (regime,delay,plan)=>{
  const v=stats.get(key(regime,delay,plan));A.ok(v?.[1]>0);
  return (v[0]+.5)/(v[1]+1);
 };
}
function evaluate(train,holdout){
 const conditional=fit(train,true),pool=fit(train,false);
 return holdout.map(({seed,regime,delay,plan,y})=>{
  const p=conditional(regime,delay,plan),q=pool(regime,delay,plan);
  return {seed,regime,delay,plan,y,p,q,actionBrier:(p-y)**2,pooledBrier:(q-y)**2};
 });
}
function summarize(rows){
 A.equal(rows.length,2048);A.equal(new Set(rows.map(r=>[r.seed,r.regime,r.delay,r.plan].join("/"))).size,rows.length);
 const metric=(regime,filter=()=>true)=>{
  const rr=rows.filter(x=>x.regime===regime&&filter(x)), ids=[...new Set(rr.map(x=>x.seed))].sort((a,b)=>a-b);
  A.equal(ids.length,64);
  return {probes:rr.length,actionBrier:avg(rr.map(x=>x.actionBrier)),pooledBrier:avg(rr.map(x=>x.pooledBrier)),
   observedReadiness:[0,1].map(k=>avg(rr.filter(r=>r.plan===k).map(r=>r.y))),
   advantage:ci(ids.map(i=>avg(rr.filter(x=>x.seed===i).map(x=>x.pooledBrier-x.actionBrier))))};
 };
 const info=metric("informative"),late=metric("informative",x=>x.delay>=6),nulls=metric("null");
 const groups={};for(const r of rows.filter(x=>x.regime==="null")){
  const k=r.seed+"/"+r.delay; if(k in groups)A.equal(groups[k],r.y);else groups[k]=r.y;
 }
 const gates={informative:info.advantage.lo>.04,late:late.advantage.lo>.10,nullEquivalent:nulls.advantage.lo>-.015&&nulls.advantage.hi<.015,
   direction:late.observedReadiness[1]>.95&&late.observedReadiness[0]===0};
 return {stage:165,trainingSeeds:[training[0],training.at(-1)],holdoutSeeds:[test[0],test.at(-1)],info,late,nulls,gates,passed:Object.values(gates).every(Boolean),promotion:false};
}
if(process.argv[2]==="test"){
 for(const s of [183900,183901,183902,183903])for(const d of delays){
  A.equal(feedback(s,d,0,"informative"),0);
  A.equal(feedback(s,d,0,"null"),feedback(s,d,1,"null"));
  if(d>=6)A.equal(feedback(s,d,1,"informative"),1);
 }
 const train=cases([183900,183901]),sample=cases([183902,183903]);
 const a=evaluate(train,sample),b=evaluate(train,sample.map(x=>({...x,y:1-x.y})));
 A.deepEqual(a.map(x=>[x.p,x.q]),b.map(x=>[x.p,x.q]));
 const f=Array.from({length:64},(_,i)=>183910+i);A.equal(summarize(evaluate(train,cases(f))).info.probes,1024);
 console.log("LIFE165 probe ordering, action intervention, null pairing and held-out label isolation passed");
}else if(process.argv[2]==="run"&&process.argv[3]){
 A.ok(training.every(s=>!test.includes(s)));const out=process.argv[3],train=cases(training),rows=evaluate(train,cases(test));
 fs.mkdirSync(out,{recursive:true});
 for(const [f,d] of Object.entries({training:train,worlds:rows,summary:summarize(rows)}))fs.writeFileSync(path.join(out,f+".json"),JSON.stringify(d));
}else throw Error("test | run OUT");
