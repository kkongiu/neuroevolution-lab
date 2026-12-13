"use strict";
// Observational replay only: does not edit the pinned controller or simulator.
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),hash=require("node:crypto").createHash;
const fname=path.join(__dirname,"bai_life133_retention.js");
const source=fs.readFileSync(fname,"utf8");
const pin="d71d57fe53cb7563e55f63c2acce9abf70efe25c";
assert.equal(hash("sha1").update("blob "+Buffer.byteLength(source)+"\0").update(source).digest("hex"),pin);
const anchor=" S.weight=w;";
assert.equal(source.split(anchor).length,2);
const sym="bai.life133.retention.observer";
function api(s){
 const cut=s.lastIndexOf("if(require.main===module)");assert.ok(cut>0);
 return new Function("require","__dirname",s.slice(0,cut)+"\nreturn {harness,experiment,profiles};")(require,__dirname);
}
const original=api(source),probe=api(source.replace(anchor,()=>anchor+'if(mode==="adaptiveRetention")globalThis[Symbol.for("'+sym+'")](w);'));
const token=Symbol.for(sym),seedList=[147000,147001,147002,147003],conditions=[];
assert.ok(!globalThis[token]);
try{
 for(const delay of [8,32])for(const positive of [true,false]){
  const values=[];
  globalThis[token]=w=>{assert.ok(Number.isFinite(w)&&w>0&&w<1);values.push(w);};
  const baseline=original.experiment(original.harness(),"hidden",delay,positive,seedList,2400);
  const observed=probe.experiment(probe.harness(),"hidden",delay,positive,seedList,2400);
  assert.deepEqual(observed,baseline);
  const expected=observed.rows.filter(r=>r.arm==="adaptiveRetention").reduce((n,r)=>n+r.steps,0);
  assert.equal(values.length,expected);
  values.sort((a,b)=>a-b);
  const n=values.length,q=p=>values[Math.floor(p*(n-1))],within=p=>values.filter(w=>Math.abs(w-.5)<=p).length;
  conditions.push({delay,positive,rows:observed.trials,n,min:q(0),p01:q(.01),median:q(.5),p99:q(.99),max:q(1),within01:within(.01),within05:within(.05),meanAbsoluteDifference:values.reduce((sum,w)=>sum+Math.abs(w-.5),0)/n,probeRowsEqual:true});
 }
}finally{delete globalThis[token];}
console.log(JSON.stringify({retentionBlob:pin,scope:"observational replay, fresh diagnostic seeds; not validation",seeds:seedList,conditions},null,2));
