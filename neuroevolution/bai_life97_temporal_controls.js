"use strict";

const assert=require("node:assert/strict"),crypto=require("node:crypto"),fs=require("node:fs"),path=require("node:path");
const from=name=>fs.readFileSync(path.join(__dirname,name),"utf8");
const blob=s=>crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex");
const src=from("bai_life91_96_sensory.js"),src77=from("bai_life77_robustness.js");
assert.equal(blob(src),"1978362ebf9f88f2399358158260ef3452d9e7db");
assert.equal(blob(src77),"f420cd677d9ff69bd3a11b022d1e62fed66a8c62");
const {setup,environment,mapper,distance,bits,range,diagnostic}=new Function("require","module",src+
 "\nreturn {setup,environment,mapper,distance,bits,range,diagnostic};")();
const S=setup(src77),profiles=["clean","noisy","ambiguous","interleaved","drift","reversal"];
const seeds=range(16).map(i=>56500+i);
const arms=["fixed","fixedTemporal","update","updateTemporal","life96"];
const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;

function assigned(seed,cues,updates,temporal){
 const proto=S.base.shuffle(range(64),S.base.rng(seed*3457+103)).slice(0,28).map(bits);
 let prev=-1,switches=0,allMissing=0; const ids=[];
 for(const cue of cues){
   const missing=cue.every(v=>v===-1);let slot=0;
   if(missing){allMissing++;if(temporal&&prev>=0)slot=prev;}
   else{
     let best=Infinity;
     for(let i=0;i<28;i++){
       const value=distance(cue,proto[i])-(temporal&&i===prev?.10:0);
       if(value<best){best=value;slot=i;}
     }
     if(updates)for(let i=0;i<6;i++)if(cue[i]!==-1)proto[slot][i]=.92*proto[slot][i]+.08*cue[i];
   }
   if(prev>=0&&slot!==prev)switches++;prev=slot;ids.push(slot);
 }
 return {ids,switches,allMissing,bank:proto.length,allocations:0};
}
function run(seed,profile){
 const {E,cues}=environment(S.base,seed,profile);
 const T=S.base.tape(seed,E).map((o,i)=>({...o,rareReturn:E.stream[i].rareReturn}));
 const truth=T.map(o=>o.id);const r=T.filter(o=>o.rareReturn&&o.j<8).length;
 assert.ok(r>=8&&r<=64);
 const rows=[];
 for(const name of arms){
   const map=name==="life96"?mapper(S.base,seed,"temporal32",cues,null):
     assigned(seed,cues,name.startsWith("update"),name.endsWith("Temporal"));
   if(name==="fixed")assert.equal(JSON.stringify(map.ids),JSON.stringify(mapper(S.base,seed,"randomCodebook",cues,null).ids));
   const out=S.run(seed,profile,"triple_selective",{...E,finalUseful:[]},T.map((o,i)=>({...o,id:map.ids[i]})));
   assert.equal(out.all.n,T.length);assert.equal(out.rare.n,r);assert.ok(out.peak<=8&&map.bank<=28);
   rows.push({seed,profile,name,steps:T.length,rareN:r,peak:out.peak,bank:map.bank,switches:map.switches,
              rare:out.rare.reward,gross:out.all.reward,...diagnostic(map.ids,truth)});
 }
 return rows;
}
function fixtures(){
 const seed=56499,cues=[[1,0,1,-1,0,0],[1,1,1,0,-1,0],[-1,-1,-1,-1,-1,-1],[0,0,1,1,1,0]];
 for(const u of [false,true])for(const t of [false,true]){
   const all=assigned(seed,cues,u,t);
   assert.deepEqual(all.ids.slice(0,3),assigned(seed,cues.slice(0,3),u,t).ids);
   assert.equal(all.bank,28);
   assert.equal(all.ids[2],t?all.ids[1]:0);
 }
 run(seed,"interleaved");
}
function ci(d){
 const m=avg(d),sem=Math.sqrt(d.reduce((s,x)=>s+(x-m)**2,0)/15/16);
 return {m,ci:[m-2.131*sem,m+2.131*sem],d};
}
function evaluate(){
 const rows=seeds.flatMap(s=>profiles.flatMap(p=>run(s,p)));
 const idx=new Map(rows.map(r=>[[r.seed,r.profile,r.name].join("/"),r]));
 assert.equal(idx.size,480);
 const T=(seed,p,arm,k)=>idx.get([seed,p,arm].join("/"))[k];
 const defs={continuityFixed:[["fixedTemporal",1],["fixed",-1]],
   learningWithContinuity:[["updateTemporal",1],["fixedTemporal",-1]],
   interaction:[["updateTemporal",1],["update",-1],["fixedTemporal",-1],["fixed",1]],
   historicalVsFixedTemporal:[["life96",1],["fixedTemporal",-1]]};
 const summary={};
 for(const [key,weights] of Object.entries(defs)){
  summary[key]={};
  for(const [label,ps] of [["pooled",profiles],...profiles.map(p=>[p,[p]])]){
   summary[key][label]=Object.fromEntries(["rare","gross"].map(k=>[k,ci(seeds.map(s=>avg(
    ps.map(p=>weights.reduce((z,[a,w])=>z+w*T(s,p,a,k),0)))))]));
  }
 }
 return {rows,summary,n:rows.length,decisions:rows.reduce((s,r)=>s+r.steps,0),fixedEquivalences:96};
}
fixtures();
console.log(JSON.stringify(process.argv.includes("--self-test")?{fixtures:"pass"}:evaluate()));
