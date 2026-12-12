"use strict";
// LIFE127 protocol c6912e3fc8f18d6a188034d4cb49caa71601e188.
const PIN="7d8fd6423c0b574ffdd6c55b8a22dbbb0dc0217b";
const CONDITIONS={visible:[0,0],noisy:[.2,0],intermittent:[0,.5],combined:[.2,.5],hidden:[0,1]};
function build(src,shared,condition){
 const anchor='const ecology=new Function("configs","range","check","near","avg","brain","policy",e+"\\n;return ecology;")(configs,range,check,(a,b)=>Math.abs(a-b)<1e-8,avg,brain,E.policy);';
 const replacement=`function reflexPolicy(D,seed,name,G,tie,position){
   if(!["stockReflex","failure2","failure1"].includes(name))return E.policy(D,seed,name,G,tie,position);
   let pending=null,fail=0,steps=0;
   return {
     choose(cue,o,obs){
       check(pending===null&&typeof obs.stock==="boolean");
       const K=G.length,stay=obs.stock&&(name==="stockReflex"||fail<(name==="failure2"?2:1));
       const a=o.explore<.10?Math.floor(o.pick*K):stay?0:1+Math.floor(o.tie*(K-1));pending=a;return {a,p:.5};
     },
     feedback(a,y){check(pending===a&&(y===0||y===1));if(a!==0)fail=0;fail=y?0:fail+1;pending=null;steps++;},
     audit(){check(pending===null);return {steps,bank:0,peak:0,evictions:0};}
   };
 }
 const ecology=new Function("configs","range","check","near","avg","brain","policy",e+"\\n;return ecology;")(configs,range,check,(a,b)=>Math.abs(a-b)<1e-8,avg,brain,reflexPolicy);`;
 if(shared.split(anchor).length!==2)throw Error("anchor");let s=shared.replace(anchor,replacement);
 const [flip,drop]=CONDITIONS[condition],a="stock:stock[a.pos]>0";if(s.split(a).length!==2)throw Error("stock anchor");s=s.replace(a,"stock:(()=>{const u=s=>{let x=(Math.imul(seed,0x9e3779b1)^Math.imul(t+1,0x85ebca6b)^Math.imul(i+1,0xc2b2ae35)^s)>>>0;x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);return ((x^(x>>>16))>>>0)/4294967296;};return u(0x13579bdf)<DROP?true:Boolean(Number(stock[a.pos]>0)^Number(u(0x2468ace0)<FLIP));})()".replace("DROP",String(drop)).replace("FLIP",String(flip)));
 const M=new Function(s+"\n;return {setup,run,summarize,gates,range,check,avg};")();
 return {M,L:M.setup(src)};
}
function evaluate(src,shared,selection){
 const seeds=Array.from({length:32},(_,i)=>127000+i),ps=["shared","stress"],arms=["candidate","candidateFrozen","instinct","failure2","stockReflex","failure1"],results={};
 for(const condition of Object.keys(CONDITIONS)){
  const {M,L}=build(src,shared,condition);M.check(selection.name==="stockHomeo"&&JSON.stringify(selection.params)===JSON.stringify({shape:.5,cost:1,homeo:2,stock:.30}));
  const rows=[];for(const seed of seeds)for(const p of ps)for(const a of arms)rows.push(M.run(L,seed,a,p,2400,a.startsWith("candidate")?selection.params:null,a==="candidateFrozen"));
  const out=M.summarize(rows,seeds,ps,arms);out.gates=M.gates(out,"candidate",[["fitness_frozen","candidateFrozen","fitness",0],["fitness_failure2","failure2","fitness",0],["survival_failure2","failure2","survival",-.05],["food_failure2","failure2","gross",-.02]]);out.passed=out.gates.every(g=>g.pass);results[condition]=out;
 }
 const list=Object.values(results);return {stage:127,selection,conditions:CONDITIONS,results,trials:list.reduce((s,r)=>s+r.trials,0),decisions:list.reduce((s,r)=>s+r.decisions,0),scheduled:list.reduce((s,r)=>s+r.scheduled,0),passed:results.combined.passed};
}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 const paths=["bai_life77_robustness.js","bai_life91_96_sensory.js","bai_life98_102_consequence.js","bai_life106_107_multi.js","bai_life109_118_ecology_run.js","bai_homeostasis_es_shared.js"];
 const src=paths.map(p=>fs.readFileSync(path.join(__dirname,p),"utf8")),hash=s=>crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),pins=new Function(src[5]+"\n;return PINS;")();
 if(hash(src[5])!==PIN||pins.some((p,i)=>hash(src[i])!==p))throw Error("pin");
 console.log(JSON.stringify(evaluate(src.slice(0,5),src[5],JSON.parse(fs.readFileSync(process.argv[2],"utf8")).selected)));
}
