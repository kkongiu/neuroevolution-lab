"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072, seeds=Array.from({length:32},(_,i)=>156000+i), costs=[15,45], arms=["TD8","TD0","TD8NoHistory","contextual","failure2"], patterns=["stable","switch","null"];
const hash=s=>crypto.createHash("sha256").update(s).digest("hex");
function load(){
 const filename=path.join(__dirname,"bai_life140_td.js"),src=fs.readFileSync(filename,"utf8");
 A.equal(hash(src),"70a01ea34821b8be7d0d11cfd5f1d6061d3f9370811d00770b99e915cd9bed78");
 const marker="\nif(require.main===module)"; A.equal(src.split(marker).length,2);
 return new Function("require","__dirname",src.split(marker)[0]+"\nreturn {base,run};")(require,__dirname);
}
function make(w,seed,n,pattern){
 const pos=w(seed,n,"positive"),nil=w(seed,n,"null");
 A.equal(pos.length,n);A.equal(nil.length,n);
 return pos.map((t,i)=>{
  const mode=pattern==="null"||(pattern==="switch"&&Math.floor(i/512)%2===1);
  A.deepEqual(t.cue,nil[i].cue); A.equal(t.draw,nil[i].draw);
  return mode?nil[i]:t;
 });
}
function evaluate(lib,b,seed,pattern,arm,T,cost){
 const r=lib.run(b,seed,pattern,arm,T,1,cost);
 const prefixes=Array.from({length:T.length/512},(_,i)=>lib.run(b,seed,pattern,arm,T.slice(0,(i+1)*512),1,cost));
 A.deepEqual(prefixes.at(-1),r);
 for(let i=1;i<prefixes.length;i++)A.ok(prefixes[i].steps>=prefixes[i-1].steps&&prefixes[i].food>=prefixes[i-1].food);
 return {...r,epochs:prefixes.map((p,i)=>{
  const before=prefixes[i-1]??{net:0,food:0,steps:0,moves:0};
  return {net:p.net-before.net,food:p.food-before.food,steps:p.steps-before.steps,moves:p.moves-before.moves};
 })};
}
function summarize(rows){
 const map=new Map(rows.map(r=>[[r.seed,r.cost,r.signal,r.arm].join("/"),r]));
 A.equal(rows.length,960);A.equal(map.size,960);const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
 for(const r of rows){
  A.ok(seeds.includes(r.seed)&&costs.includes(r.cost)&&patterns.includes(r.signal)&&arms.includes(r.arm));
  A.equal(r.scheduled,N);A.equal(r.epochs.length,6);
  for(const name of ["food","net","steps","moves"])A.equal(r.epochs.reduce((s,p)=>s+p[name],0),r[name]);
 }
 const get=(s,k,p,a)=>map.get([s,k,p,a].join("/"));
 const energy=r=>r.net/100/N, live=r=>r.live, returned=r=>(r.epochs[2].net+r.epochs[4].net)/100/1024;
 const g=(name,k,p,b,metric,lo)=>{
  const v=seeds.map(s=>metric(get(s,k,p,"TD8"))-metric(get(s,k,p,b)));
  const m=avg(v),h=2.0395134463964077*Math.sqrt(v.reduce((a,x)=>a+(x-m)**2,0)/31/32);
  return {name,mean:m,ci:[m-h,m+h],lo,pass:m-h>lo};
 };
 const gates=[g("switch high survival/contextual",45,"switch","contextual",live,-.05),
 g("switch high energy/TD0",45,"switch","TD0",energy,0),g("switch normal energy/TD0",15,"switch","TD0",energy,0),
 g("recovery epochs high energy/TD8NoHistory",45,"switch","TD8NoHistory",returned,0),
 g("null high energy/TD0",45,"null","TD0",energy,-.025)];
 return {stage:141,gates,passed:gates.every(g=>g.pass),trials:rows.length,scheduled:N*rows.length,steps:rows.reduce((s,r)=>s+r.steps,0),
 means:Object.fromEntries(patterns.flatMap(p=>costs.map(k=>[p+"/"+k,Object.fromEntries(arms.map(a=>{
   const v=seeds.map(s=>get(s,k,p,a));return[a,{energy:avg(v.map(energy)),survival:avg(v.map(live)),epochSteps:v[0].epochs.map((_,i)=>avg(v.map(r=>r.epochs[i].steps)))}];
 }))])))};
}
const lib=load(),b=lib.base(),w=b.world();
if(process.argv[2]==="test"){
 const s=156900, t=make(w,s,1536,"switch");
 A.deepEqual(t.slice(0,512),w(s,1536,"positive").slice(0,512));
 A.deepEqual(t.slice(512,1024),w(s,1536,"null").slice(512,1024));
 A.deepEqual(t.slice(1024),w(s,1536,"positive").slice(1024));
 for(const arm of arms)A.deepEqual(evaluate(lib,b,s,"switch",arm,t,45),evaluate(lib,b,s,"switch",arm,t,45));
 console.log("LIFE141: frozen replay, paired cues/draws, boundaries and prefix ledger verified");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3];
 const rows=seeds.flatMap(s=>patterns.flatMap(p=>{const t=make(w,s,N,p);return costs.flatMap(k=>arms.map(a=>evaluate(lib,b,s,p,a,t,k)));}));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summarize(rows),null,2);fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
