"use strict";
// LIFE125 prospective protocol ee803eb84edafa08d03e32aa90dd3d75d417b80e.
const PIN="7d8fd6423c0b574ffdd6c55b8a22dbbb0dc0217b";
function evaluate(src,shared,selection){
 const match='const ecology=new Function("configs","range","check","near","avg","brain","policy",e+"\\n;return ecology;")(configs,range,check,(a,b)=>Math.abs(a-b)<1e-8,avg,brain,E.policy);';
 const replacement=`function matchedPolicy(D,seed,name,G,tie,position){
   if(!["stockReflex","stockOutcomeReflex","noMemoryCost"].includes(name))return E.policy(D,seed,name,G,tie,position);
   let pending=null,prev=0,steps=0;
   return {
     choose(cue,o,obs){
       check(pending===null&&typeof obs.stock==="boolean"&&Number.isFinite(obs.energy)&&Number.isFinite(obs.motion));
       const K=G.length,score=G.map((_,i)=>name==="noMemoryCost"?.5-Number(i!==0)*obs.motion*(1+2*Math.max(0,1-obs.energy/20))-.30*Number(i===0&&!obs.stock):Number((obs.stock&&(name==="stockReflex"||prev))?i===0:i!==0));
       const best=score.map((v,i)=>v===Math.max(...score)?i:-1).filter(i=>i>=0);
       const a=o.explore<.10?Math.floor(o.pick*K):best[Math.floor(o.tie*best.length)];
       pending=a;return {a,p:.5};
     },
     feedback(a,y){check(pending===a&&(y===0||y===1));prev=y;pending=null;steps++;},
     audit(){check(pending===null);return {steps,bank:0,peak:0,evictions:0};}
   };
 }
 const ecology=new Function("configs","range","check","near","avg","brain","policy",e+"\\n;return ecology;")(configs,range,check,(a,b)=>Math.abs(a-b)<1e-8,avg,brain,matchedPolicy);`;
 if(shared.split(match).length!==2)throw Error("shared anchor");
 const M=new Function(shared.replace(match,replacement)+"\n;return {setup,run,summarize,gates,range,check};")();
 M.check(selection.name==="stockHomeo"&&JSON.stringify(selection.params)===JSON.stringify({shape:.5,cost:1,homeo:2,stock:.30}));
 const L=M.setup(src),seeds=M.range(32).map(i=>59800+i),ps=["mortality","shared","stress"],arms=["vector","instinct","candidate","candidateFrozen","stockReflex","stockOutcomeReflex","noMemoryCost"],rows=[];
 let equivalence=0;
 for(const seed of seeds)for(const p of ps){
   const rr={};for(const a of arms){const opt=a==="candidate"||a==="candidateFrozen"?selection.params:null;const r=M.run(L,seed,a,p,2400,opt,a==="candidateFrozen");rr[a]=r;rows.push(r);}
   for(const k of ["gross","survival","aliveFraction","net","steps","scheduled","cost","gain","harm","overflow","moveRate","foodRate","post","shift","harmRate","visited","initialStock","supplied","consumed","finalStock","energy","feedback"])M.check(Math.abs(rr.candidateFrozen[k]-rr.noMemoryCost[k])<1e-8,"frozen equivalence "+k+" "+seed+" "+p);
   equivalence++;
 }
 const out={stage:125,selection,equivalence,...M.summarize(rows,seeds,ps,arms)};
 out.gates=M.gates(out,"candidate",[["fitness_no_memory","noMemoryCost","fitness",0],["fitness_stock_reflex","stockReflex","fitness",0],["survival_stock_reflex","stockReflex","survival",-.05],["food_stock_reflex","stockReflex","gross",-.02]]);out.passed=out.gates.every(g=>g.pass);return out;
}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 const paths=["bai_life77_robustness.js","bai_life91_96_sensory.js","bai_life98_102_consequence.js","bai_life106_107_multi.js","bai_life109_118_ecology_run.js","bai_homeostasis_es_shared.js"];
 const src=paths.map(p=>fs.readFileSync(path.join(__dirname,p),"utf8")),hash=s=>crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),pins=new Function(src[5]+"\n;return PINS;")();
 if(hash(src[5])!==PIN||pins.some((p,i)=>hash(src[i])!==p))throw Error("pin");
 console.log(JSON.stringify(evaluate(src.slice(0,5),src[5],JSON.parse(fs.readFileSync(process.argv[2],"utf8")).selected)));
}
