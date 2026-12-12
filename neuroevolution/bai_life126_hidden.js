"use strict";
// LIFE126 protocol 04c6e9b6cee4ba310edacabbb3923ae02a349c31.
const PIN="7d8fd6423c0b574ffdd6c55b8a22dbbb0dc0217b";
function build(src,shared,hidden){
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
 if(hidden){const a="stock:stock[a.pos]>0";if(s.split(a).length!==2)throw Error("stock anchor");s=s.replace(a,"stock:true");}
 const M=new Function(s+"\n;return {setup,run,summarize,gates,range,check,avg};")();
 return {M,L:M.setup(src)};
}
function evaluate(src,shared,selection){
 const {M,L}=build(src,shared,false),H=build(src,shared,true);M.check(selection.name==="stockHomeo"&&JSON.stringify(selection.params)===JSON.stringify({shape:.5,cost:1,homeo:2,stock:.30}));
 const seeds=M.range(32).map(i=>60000+i),ps=["shared","stress"],arms=["candidate","candidateFrozen","instinct","failure2","stockReflex","failure1"],results={};
 for(const [condition,X] of [["visible",{M,L}],["hidden",H]]){
   const rows=[];for(const seed of seeds)for(const p of ps)for(const a of arms){const opt=a.startsWith("candidate")?selection.params:null;rows.push(X.M.run(X.L,seed,a,p,2400,opt,a==="candidateFrozen"));}
   results[condition]=M.summarize(rows,seeds,ps,arms);
 }
 const out=results.hidden;out.gates=M.gates(out,"candidate",[["fitness_frozen","candidateFrozen","fitness",0],["fitness_failure2","failure2","fitness",0],["survival_failure2","failure2","survival",-.05],["food_failure2","failure2","gross",-.02]]);out.passed=out.gates.every(g=>g.pass);
 // Controlled delayed cue: same exogenous uniform rewards for all chosen actions; negative target independent of cue.
 const diagnostic=[],rng=L.D.base.rng;
 for(const seed of M.range(32).map(i=>60100+i))for(const delay of [2,8,16])for(const condition of ["positive","negative"]){
   const r=rng(seed*2579+delay*13),sums={memoryless:0,latch:0,trace:0},correct={memoryless:0,latch:0,trace:0};let ticks=0;
   for(let j=0;j<512;j++){const cue=Number(r()<.5),independent=Number(r()<.5),target=condition==="positive"?cue:independent,explore=r()<.1,pick=Number(r()<.5),tie=Number(r()<.5),u=r();let trace=cue?1:-1;for(let t=0;t<delay;t++){trace*=Math.pow(.5,.25);ticks++;}
     const choices={memoryless:explore?pick:tie,latch:explore?pick:cue,trace:explore?pick:Math.abs(trace)>=.125?Number(trace>0):tie};
     for(const a of Object.keys(choices)){const ok=choices[a]===target;correct[a]+=Number(ok);sums[a]+=Number(u<(ok?.85:.15));}
   }
   for(const a of Object.keys(sums))diagnostic.push({seed,delay,condition,arm:a,reward:sums[a]/512,accuracy:correct[a]/512,decisions:512,neutralTicks:ticks});
 }
 function diagStat(condition,delay,a,b){const d=M.range(32).map(i=>{const rr=diagnostic.filter(x=>x.seed===60100+i&&x.condition===condition&&x.delay===delay);return rr.find(x=>x.arm===a).reward-rr.find(x=>x.arm===b).reward;}),mean=M.avg(d),half=2.040*Math.sqrt(d.reduce((s,v)=>s+(v-mean)**2,0)/31/32);return {mean,ci:[mean-half,mean+half],differences:d};}
 const diagSummary={};for(const condition of ["positive","negative"])for(const delay of [2,8,16]){const rr=diagnostic.filter(x=>x.condition===condition&&x.delay===delay);diagSummary[condition+"/"+delay]={means:Object.fromEntries(["memoryless","latch","trace"].map(a=>[a,M.avg(rr.filter(x=>x.arm===a).map(x=>x.reward))])),latch:diagStat(condition,delay,"latch","memoryless"),trace:diagStat(condition,delay,"trace","memoryless")};}
 const diagnosticPassed=[2,8,16].every(d=>diagSummary["positive/"+d].latch.ci[0]>0&&diagSummary["negative/"+d].latch.ci[0]>-.03&&diagSummary["negative/"+d].latch.ci[1]<.03);
 return {stage:126,selection,results,trials:results.visible.trials+out.trials,decisions:results.visible.decisions+out.decisions,scheduled:results.visible.scheduled+out.scheduled,diagnostic:{rows:diagnostic,summary:diagSummary,decisions:diagnostic.reduce((s,r)=>s+r.decisions,0),passed:diagnosticPassed},passed:out.passed};
}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 const paths=["bai_life77_robustness.js","bai_life91_96_sensory.js","bai_life98_102_consequence.js","bai_life106_107_multi.js","bai_life109_118_ecology_run.js","bai_homeostasis_es_shared.js"];
 const src=paths.map(p=>fs.readFileSync(path.join(__dirname,p),"utf8")),hash=s=>crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),pins=new Function(src[5]+"\n;return PINS;")();
 if(hash(src[5])!==PIN||pins.some((p,i)=>hash(src[i])!==p))throw Error("pin");
 console.log(JSON.stringify(evaluate(src.slice(0,5),src[5],JSON.parse(fs.readFileSync(process.argv[2],"utf8")).selected)));
}
