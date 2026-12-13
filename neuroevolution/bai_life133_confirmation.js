"use strict";
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict"),crypto=require("node:crypto");
const T95=2.0395134463964077;
const seeds=Array.from({length:32},(_,i)=>146000+i),ticks=2400;
const testedBlob="d71d57fe53cb7563e55f63c2acce9abf70efe25c";
function pinned(){
 const s=fs.readFileSync(path.join(__dirname,"bai_life133_retention.js"),"utf8");
 assert.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),testedBlob);
 const cut=s.lastIndexOf("if(require.main===module)");assert.ok(cut>0);
 return new Function("require","__dirname",s.slice(0,cut)+"\nreturn {harness,experiment,profiles,arms};")(require,__dirname);
}
const H=pinned(),{profiles,arms}=H,metrics=["fitness","survival","net","gross"];
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const tuple=(...v)=>v.join("/");
function run(delay,positive){
 assert.ok([8,32].includes(delay)&&typeof positive==="boolean");
 const x=H.experiment(H.harness(),"hidden",delay,positive,seeds,ticks);
 return {...x,phase:"confirmation"};
}
function index(cells){
 assert.equal(cells.length,4);const runs=new Map();
 for(const x of cells){
  assert.equal(x.stage,133);assert.equal(x.phase,"confirmation");assert.equal(x.condition,"hidden");assert.equal(x.ticks,ticks);
  assert.ok([8,32].includes(x.delay)&&typeof x.positive==="boolean");
  assert.deepEqual(x.seeds,seeds);assert.deepEqual(x.profiles,profiles);assert.deepEqual(x.arms,arms);
  const k=tuple(x.delay,x.positive);assert.ok(!runs.has(k));
  assert.equal(x.trials,448);assert.equal(x.rows.length,448);
  assert.equal(x.decisions,x.rows.reduce((n,r)=>n+r.steps,0));
  const rows=new Map();
  for(const r of x.rows){
   const key=tuple(r.seed,r.profile,r.arm);
   assert.ok(seeds.includes(r.seed)&&profiles.includes(r.profile)&&arms.includes(r.arm)&&!rows.has(key));
   assert.ok(metrics.every(m=>Number.isFinite(r[m])));
   assert.ok(r.survival>=0&&r.survival<=1);
   assert.ok([r.steps,r.scheduled,r.peak,r.initialStock,r.supplied,r.consumed,r.finalStock].every(v=>Number.isSafeInteger(v)&&v>=0));
   assert.ok(r.peak<=8&&r.steps<=r.scheduled&&r.initialStock+r.supplied-r.consumed===r.finalStock);
   rows.set(key,r);
  }
  runs.set(k,rows);
 }
 return runs;
}
function combine(cells){
 const runs=index(cells);
 const contrasts=[...["fixedFast","fixedSlow","uniformRetention","matchedImmediate"].map(comparator=>[true,comparator,"fitness",0]),[false,"eventOnly","fitness",-.03],[true,"failure2","survival",-.05],[true,"failure2","net",-.005]];
 function compare([positive,comparator,metric,margin],delays=[8,32]){
   const differences=seeds.map(seed=>avg(delays.flatMap(d=>profiles.map(p=>{
    const rows=runs.get(tuple(d,positive));
    return rows.get(tuple(seed,p,"adaptiveRetention"))[metric]-rows.get(tuple(seed,p,comparator))[metric];
   }))));
   const mean=avg(differences),half=T95*Math.sqrt(differences.reduce((sum,v)=>sum+(v-mean)**2,0)/((seeds.length-1)*seeds.length));
   return {positive,comparator,metric,margin,mean,ci:[mean-half,mean+half],differences,pass:mean-half>margin};
 }
 const gates=contrasts.map(c=>compare(c));
 const means=Array.from(runs,([cell,rows])=>({cell,arms:Object.fromEntries(arms.map(a=>[a,Object.fromEntries(metrics.map(m=>[m,avg(Array.from(rows.values()).filter(r=>r.arm===a).map(r=>r[m]))]))]))}));
 const byDelay=Object.fromEntries([8,32].map(d=>[d,contrasts.map(c=>{const {pass,...v}=compare(c,[d]);return v;})]));
 return {stage:133,phase:"confirmation",retentionBlob:testedBlob,scope:"synthetic ecology only",seeds,trials:1792,decisions:cells.reduce((n,c)=>n+c.decisions,0),passed:gates.every(g=>g.pass),gates,byDelay,means};
}
function test(){
 const grid=[8,32].flatMap(delay=>[true,false].map(positive=>{
  const rows=seeds.flatMap(seed=>profiles.flatMap(profile=>arms.map(arm=>({seed,profile,arm,fitness:arm==="adaptiveRetention"?.6:.5,survival:.8,net:0,gross:.3,initialStock:1,supplied:3,consumed:2,finalStock:2,peak:8,steps:16,scheduled:20}))));
  return {stage:133,phase:"confirmation",condition:"hidden",delay,positive,seeds,profiles,arms,ticks,trials:448,decisions:448*16,rows};
 }));
 const res=combine(grid);
 assert.equal(res.passed,true);assert.equal(res.gates.length,7);assert.equal(res.trials,1792);
 assert.ok(Math.abs(res.gates[0].mean-(.6-.5))<1e-14);
 const strict=structuredClone(grid);strict.forEach(x=>x.rows.forEach(r=>{r.fitness=.5;}));assert.equal(combine(strict).gates[0].pass,false);
 assert.throws(()=>combine([grid[0],grid[0],grid[2],grid[3]]));
 const bad=structuredClone(grid);bad[0].rows[0].finalStock++;assert.throws(()=>combine(bad));
 const duplicate=structuredClone(grid);duplicate[0].rows[1]=duplicate[0].rows[0];assert.throws(()=>combine(duplicate));
 const world=H.experiment(H.harness(),"hidden",32,true,[145101],128);assert.equal(world.trials,14);
 console.log("LIFE133 confirmation: synthetic contrasts, exact ties, duplicate cell/trial rejection, ledger rejection, and pinned simulator fixture OK");
}
if(require.main===module){
 const [cmd,arg,signal]=process.argv.slice(2);
 if(cmd==="test")test();
 else if(cmd==="run"&&["positive","negative"].includes(signal))console.log(JSON.stringify(run(Number(arg),signal==="positive")));
 else if(cmd==="combine")console.log(JSON.stringify(combine(process.argv.slice(3).map(p=>JSON.parse(fs.readFileSync(p,"utf8")))),null,2));
 else throw Error("test | run 8|32 positive|negative | combine FILE...");
}
