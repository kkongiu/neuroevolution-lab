"use strict";
// ES007 protocol c327c0d634cf240a26fbb96bd64fe20565ff30e0.
const PIN="7d8fd6423c0b574ffdd6c55b8a22dbbb0dc0217b";
function build(src,shared){
 const anchor='const ecology=new Function("configs","range","check","near","avg","brain","policy",e+"\\n;return ecology;")(configs,range,check,(a,b)=>Math.abs(a-b)<1e-8,avg,brain,E.policy);';
 const replacement=`function reflexPolicy(D,seed,name,G,tie,position){
   if(name!=="stockReflex")return E.policy(D,seed,name,G,tie,position);
   let pending=null,steps=0;
   return {
     choose(cue,o,obs){check(pending===null&&typeof obs.stock==="boolean");const K=G.length,a=o.explore<.10?Math.floor(o.pick*K):obs.stock?0:1+Math.floor(o.tie*(K-1));pending=a;return {a,p:.5};},
     feedback(a,y){check(pending===a&&(y===0||y===1));pending=null;steps++;},
     audit(){check(pending===null);return {steps,bank:0,peak:0,evictions:0};}
   };
 }
 const ecology=new Function("configs","range","check","near","avg","brain","policy",e+"\\n;return ecology;")(configs,range,check,(a,b)=>Math.abs(a-b)<1e-8,avg,brain,reflexPolicy);`;
 if(shared.split(anchor).length!==2)throw Error("anchor");const M=new Function(shared.replace(anchor,replacement)+"\n;return {setup,run,decode,encode,defaults,propose,update,summarize,range,avg,check};")();
 return {M,L:M.setup(src)};
}
function execute(src,shared,replicate){
 const {M,L}=build(src,shared);M.check(Number.isInteger(replicate)&&replicate>=0&&replicate<6);
 let center=M.encode(M.defaults),best={es:null,random:null},rows=[],history=[],decisions=0,scheduled=0;
 const ps=["mortality","shared","stress","novel"];
 for(let gen=0;gen<10;gen++){
   const r=L.D.base.rng(69000+replicate*100+gen),rr=L.D.base.rng(70000+replicate*100+gen),p=M.propose(center,r),scores=[];
   for(const method of ["es","random"]){const genomes=method==="es"?p.genomes:M.range(30).map(()=>M.range(8).map(()=>rr()));
    for(let i=0;i<30;i++){
      const genome=genomes[i],opt=M.decode(genome),rrs=ps.map((p,j)=>M.run(L,60200+j,method,p,600,opt)),score=M.avg(rrs.map(x=>x.fitness));
      const row={gen,method,i,genome,score,components:rrs.map(x=>({profile:x.profile,fitness:x.fitness,gross:x.gross,survival:x.survival,alive:x.aliveFraction,net:x.net,steps:x.steps,scheduled:x.scheduled}))};
      rows.push(row);decisions+=rrs.reduce((s,x)=>s+x.steps,0);scheduled+=rrs.reduce((s,x)=>s+x.scheduled,0);
      if(method==="es")scores.push(score);if(!best[method]||score>best[method].score)best[method]=row;
    }
   }center=M.update(center,p.eps,scores);history.push({gen,center:center.slice(),bestES:best.es.score,bestRandom:best.random.score,meanES:M.avg(scores)});
 }
 M.check(rows.length===600&&scheduled===2520000);
 const train={best,center,history,rows,trials:rows.length*4,decisions,scheduled};
 const seeds=M.range(16).map(i=>60300+i),arms=["es","random","esFrozen","randomFrozen","stockReflex"],vr=[];
 for(const seed of seeds)for(const p of ps)for(const a of arms){const method=a.startsWith("es")?"es":a.startsWith("random")?"random":null;vr.push(M.run(L,seed,a,p,2400,method?M.decode(best[method].genome):null,a.endsWith("Frozen")));}
 const validation=M.summarize(vr,seeds,ps,arms);
 return {stage:"ES007",replicate,train,validation,fitnessDifference:validation.means.pooled.es.fitness-validation.means.pooled.random.fitness};
}
function combine(reps){
 const check=v=>{if(!v)throw Error("audit");},avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
 reps=reps.slice().sort((a,b)=>a.replicate-b.replicate);check(reps.length===6);
 for(let i=0;i<6;i++){const r=reps[i];check(r.replicate===i&&r.train.rows.length===600&&r.train.history.length===10&&r.validation.rows.length===320&&r.train.scheduled===2520000);for(const method of ["es","random"]){const rows=r.train.rows.filter(x=>x.method===method);check(rows.length===300);check(new Set(rows.map(x=>x.gen+"/"+x.i)).size===300);check(JSON.stringify(rows.reduce((a,b)=>b.score>a.score?b:a))===JSON.stringify(r.train.best[method]));}}
 function stat(a,b,metric){const differences=reps.map(r=>r.validation.means.pooled[a][metric]-r.validation.means.pooled[b][metric]),mean=avg(differences),half=2.571*Math.sqrt(differences.reduce((s,v)=>s+(v-mean)**2,0)/5/6);return {differences,mean,ci:[mean-half,mean+half],wins:differences.filter(v=>v>0).length};}
 const arms=reps[0].validation.arms,metrics=["fitness","survival","gross","net","moveRate"],means=Object.fromEntries(arms.map(a=>[a,Object.fromEntries(metrics.map(m=>[m,avg(reps.map(r=>r.validation.means.pooled[a][m]))]))]));
 const contrasts={};for(const [a,b] of [["es","random"],["es","stockReflex"],["random","stockReflex"],["es","esFrozen"],["random","randomFrozen"]])contrasts[a+" vs "+b]=Object.fromEntries(metrics.map(m=>[m,stat(a,b,m)]));
 const primary=contrasts["es vs random"].fitness;
 return {stage:"ES007",replicates:6,generationsPerRun:10,genomesPerMethod:1800,trainTrials:reps.reduce((s,r)=>s+r.train.trials,0),validationTrials:reps.reduce((s,r)=>s+r.validation.trials,0),decisions:reps.reduce((s,r)=>s+r.train.decisions+r.validation.decisions,0),scheduled:reps.reduce((s,r)=>s+r.train.scheduled+r.validation.scheduled,0),means,contrasts,primary,conditionalSuperiority:primary.ci[0]>0,summary:reps.map(r=>({replicate:r.replicate,training:{es:r.train.best.es.score,random:r.train.best.random.score},validation:r.validation.means.pooled,difference:r.fitnessDifference}))};
}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 if(process.argv[2]==="combine"){console.log(JSON.stringify(combine(process.argv.slice(3).map(p=>JSON.parse(fs.readFileSync(p,"utf8"))))));}else{
 const paths=["bai_life77_robustness.js","bai_life91_96_sensory.js","bai_life98_102_consequence.js","bai_life106_107_multi.js","bai_life109_118_ecology_run.js","bai_homeostasis_es_shared.js"];
 const src=paths.map(p=>fs.readFileSync(path.join(__dirname,p),"utf8")),hash=s=>crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),pins=new Function(src[5]+"\n;return PINS;")();
 if(hash(src[5])!==PIN||pins.some((p,i)=>hash(src[i])!==p))throw Error("pin");
 console.log(JSON.stringify(execute(src.slice(0,5),src[5],Number(process.argv[2]))));}
}
