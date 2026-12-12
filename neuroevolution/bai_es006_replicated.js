"use strict";
// ES006 prospective protocol 6e850fe7aa0bfb86b5addfa6683b1c6b0f5fbf60.
const PIN="7d8fd6423c0b574ffdd6c55b8a22dbbb0dc0217b";
function execute(src,shared,replicate){
 if(!Number.isInteger(replicate)||replicate<0||replicate>=6)throw Error("replicate");
 const anchor="const r=L.D.base.rng(59700+gen),rr=L.D.base.rng(61700+gen)";
 if(shared.split(anchor).length!==2)throw Error("anchor");
 const M=new Function(shared.replace(anchor,"const r=L.D.base.rng("+(66000+replicate*100)+"+gen),rr=L.D.base.rng("+(67000+replicate*100)+"+gen)")+"\n;return {train,setup,run,decode,summarize,range,check};")();
 const train=M.train(src,null,10);M.check(train.next===10&&train.rows.length===600&&train.scheduled===1440000);
 const L=M.setup(src),seeds=M.range(16).map(i=>59900+i),ps=["shared","stress"],arms=["es","random"],rows=[];
 for(const seed of seeds)for(const p of ps)for(const a of arms)rows.push(M.run(L,seed,a,p,2400,M.decode(train.best[a].genome)));
 const validation=M.summarize(rows,seeds,ps,arms);
 return {stage:"ES006",replicate,train,validation,fitnessDifference:validation.means.pooled.es.fitness-validation.means.pooled.random.fitness};
}
function combine(reps){
 const check=(v)=>{if(!v)throw Error("audit");},avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
 reps=reps.slice().sort((a,b)=>a.replicate-b.replicate);check(reps.length===6);
 for(let i=0;i<6;i++){const r=reps[i];check(r.replicate===i&&r.train.rows.length===600&&r.train.next===10&&r.validation.rows.length===64&&r.train.scheduled===1440000);for(const method of ["es","random"]){const rows=r.train.rows.filter(x=>x.method===method);check(rows.length===300);check(new Set(rows.map(x=>x.gen+"/"+x.i)).size===300);check(JSON.stringify(rows.reduce((a,b)=>b.score>a.score?b:a))===JSON.stringify(r.train.best[method]));}}
 const differences=reps.map(r=>r.fitnessDifference),mean=avg(differences),half=2.571*Math.sqrt(differences.reduce((s,v)=>s+(v-mean)**2,0)/5/6);
 const summary=reps.map(r=>({replicate:r.replicate,training:{es:r.train.best.es.score,random:r.train.best.random.score},validation:r.validation.means.pooled,difference:r.fitnessDifference}));
 return {stage:"ES006",replicates:6,generationsPerRun:10,genomesPerMethod:1800,trainTrials:reps.reduce((s,r)=>s+r.train.trials,0),validationTrials:reps.reduce((s,r)=>s+r.validation.trials,0),decisions:reps.reduce((s,r)=>s+r.train.decisions+r.validation.decisions,0),scheduled:reps.reduce((s,r)=>s+r.train.scheduled+r.validation.scheduled,0),summary,differences,mean,ci:[mean-half,mean+half],wins:differences.filter(v=>v>0).length,conditionalSuperiority:mean-half>0};
}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 if(process.argv[2]==="combine"){console.log(JSON.stringify(combine(process.argv.slice(3).map(p=>JSON.parse(fs.readFileSync(p,"utf8"))))));}else{
 const paths=["bai_life77_robustness.js","bai_life91_96_sensory.js","bai_life98_102_consequence.js","bai_life106_107_multi.js","bai_life109_118_ecology_run.js","bai_homeostasis_es_shared.js"];
 const src=paths.map(p=>fs.readFileSync(path.join(__dirname,p),"utf8")),hash=s=>crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),pins=new Function(src[5]+"\n;return PINS;")();
 if(hash(src[5])!==PIN||pins.some((p,i)=>hash(src[i])!==p))throw Error("pin");
 console.log(JSON.stringify(execute(src.slice(0,5),src[5],Number(process.argv[2]))));}
}
