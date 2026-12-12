"use strict";
// ES009 protocol 2f4c9b938a795e5a287464ef87f538e49b1a9b85. LIFE128 build pinned bb0c11f.
const PIN="7d8fd6423c0b574ffdd6c55b8a22dbbb0dc0217b";
const CONDITIONS={visible:[0,0],noisy:[.2,0],intermittent:[0,.5],combined:[.2,.5],hidden:[0,1]};
function build(src,shared,condition){
 const brainAnchor=" const brain=new Function(";if(shared.split(brainAnchor).length!==2)throw Error("brain anchor");shared=shared.replace(brainAnchor," b=edit(b,\"let prev=0;\",\"let prev=0;const len=opt.length??0,prior=opt.prior??8,decay=opt.decay??.995,events=[0,0,0],hn=Array.from({length:125},()=>G.map(()=>0)),hs=Array.from({length:125},()=>G.map(()=>0));\");\n b=edit(b,\"const score=p.map((v,i)=>\",\"const key=events.slice(3-len).reduce((s,v)=>s*5+v,0);if(len)for(let i=0;i<K;i++){hn[key][i]*=decay;hs[key][i]*=decay;}const pred=len?p.map((v,i)=>(prior*v+hs[key][i])/(prior+hn[key][i])):p;const score=pred.map((v,i)=>\");\n b=edit(b,\"pending={a,id,local,context,experts,p:p[a]};return {a,p:p[a]};\",\"pending={a,id,local,context,experts,p:pred[a],key};return {a,p:pred[a]};\");\n b=edit(b,\"gn[a]++;gs[a]+=y;sn[a]++;ss[a]+=y;mapper.feedback(a,actual);prev=actual;pending=null;\",\"gn[a]++;gs[a]+=y;sn[a]++;ss[a]+=y;if(len){hn[pending.key][a]++;hs[pending.key][a]+=y;events.shift();events.push(1+2*Number(a!==0)+actual);}mapper.feedback(a,actual);prev=actual;pending=null;\");\n"+brainAnchor);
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
const clamp=x=>Math.max(0,Math.min(1,x)),range=n=>Array.from({length:n},(_,i)=>i),avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
const base={shape:.5,cost:1,homeo:2,stock:.30},fixed={...base,length:2,prior:8,decay:.995,explore:.10};
function decode(g){return {...base,length:Math.min(3,1+Math.floor(clamp(g[0])*3)),prior:1+31*clamp(g[1]),decay:.94+.06*clamp(g[2]),explore:.02+.23*clamp(g[3])};}
function normal(r){return Math.sqrt(-2*Math.log(Math.max(1e-15,r())))*Math.cos(2*Math.PI*r());}
function propose(center,r){const eps=range(10).map(()=>range(4).map(()=>normal(r)));return {eps,genomes:eps.flatMap(v=>[1,-1].map(s=>center.map((x,j)=>clamp(x+s*.15*v[j]))))};}
function update(center,eps,scores){const ranks=range(20).sort((a,b)=>scores[a]-scores[b]||a-b),u=Array(20);for(let i=0;i<20;){let j=i+1;while(j<20&&scores[ranks[j]]===scores[ranks[i]])j++;for(let k=i;k<j;k++)u[ranks[k]]=(((i+j-1)/2)/19-.5);i=j;}return center.map((x,j)=>clamp(x+(.12/.15)/20*eps.reduce((s,v,i)=>s+(u[2*i]-u[2*i+1])*v[j],0)));}
function execute(src,shared,replicate){
 const conditions=["hidden","combined"],ps=["shared","stress"],worlds=conditions.flatMap(condition=>ps.map(profile=>({condition,profile}))),X=Object.fromEntries(conditions.map(c=>[c,build(src,shared,c)])),{M,L}=X.hidden;
 M.check(Number.isInteger(replicate)&&replicate>=0&&replicate<6);
 let center=[.5,7/31,(.995-.94)/.06,.08/.23],best={es:null,random:null},rows=[],history=[],decisions=0,scheduled=0;
 const run=(condition,profile,seed,name,H,opt)=>{const x=X[condition];return x.M.run(x.L,seed,name,profile,H,opt);};
 for(let gen=0;gen<6;gen++){const r=L.D.base.rng(135100+replicate*100+gen),rr=L.D.base.rng(136100+replicate*100+gen),p=propose(center,r),scores=[];
 for(const method of ["es","random"]){const genomes=method==="es"?p.genomes:range(20).map(()=>range(4).map(()=>rr()));for(let i=0;i<20;i++){const genome=genomes[i],opt=decode(genome),components=worlds.map(({condition,profile},j)=>{const x=run(condition,profile,133000+j,method,600,opt);return {condition,profile,fitness:x.fitness,survival:x.survival,gross:x.gross,steps:x.steps,scheduled:x.scheduled};}),score=avg(components.map(x=>x.fitness)),row={gen,method,i,genome,score,components};rows.push(row);decisions+=components.reduce((s,x)=>s+x.steps,0);scheduled+=components.reduce((s,x)=>s+x.scheduled,0);if(method==="es")scores.push(score);if(!best[method]||score>best[method].score)best[method]=row;}}center=update(center,p.eps,scores);history.push({gen,center:center.slice(),bestES:best.es.score,bestRandom:best.random.score});}
 M.check(rows.length===240&&history.length===6);
 const train={best,center,history,rows,trials:rows.length*4,decisions,scheduled},seeds=range(16).map(i=>134000+i),arms=["es","random","esOff","randomOff","fixed","failure2"],validation={};
 for(const condition of conditions){const vr=[];for(const seed of seeds)for(const profile of ps)for(const a of arms){const method=a.startsWith("es")?"es":a.startsWith("random")?"random":null,opt=method?decode(best[method].genome):a==="fixed"?fixed:null;if(opt&&a.endsWith("Off"))opt.length=0;vr.push(run(condition,profile,seed,a,2400,opt));}
 validation[condition]=M.summarize(vr,seeds,ps,arms);M.check(vr.every(r=>r.initialStock+r.supplied-r.consumed===r.finalStock&&r.peak<=8&&r.steps<=r.scheduled));}
 const pooled=Object.fromEntries(arms.map(a=>[a,Object.fromEntries(["fitness","survival","gross","net"].map(k=>[k,avg(conditions.map(c=>validation[c].means.pooled[a][k]))]))]));
 return {stage:"ES009",replicate,train,validation,pooled,fitnessDifference:pooled.es.fitness-pooled.random.fitness};
}
function combine(reps){reps=reps.slice().sort((a,b)=>a.replicate-b.replicate);if(reps.length!==6)throw Error("replicate count");for(let i=0;i<6;i++){const r=reps[i];if(r.replicate!==i||r.train.rows.length!==240||r.train.history.length!==6||Object.values(r.validation).some(v=>v.rows.length!==192))throw Error("budget");for(const a of ["es","random"]){const rows=r.train.rows.filter(x=>x.method===a);if(rows.length!==120||new Set(rows.map(x=>x.gen+"/"+x.i)).size!==120||JSON.stringify(rows.reduce((a,b)=>b.score>a.score?b:a))!==JSON.stringify(r.train.best[a]))throw Error("selection");}}
 const arms=Object.keys(reps[0].pooled),metrics=["fitness","survival","gross","net"],conditions=["hidden","combined"];
 const means=Object.fromEntries(["pooled",...conditions].map(c=>[c,Object.fromEntries(arms.map(a=>[a,Object.fromEntries(metrics.map(k=>[k,avg(reps.map(r=>c==="pooled"?r.pooled[a][k]:r.validation[c].means.pooled[a][k]))]))]))]));
 const contrasts={};for(const [a,b] of [["es","random"],["es","fixed"],["es","esOff"],["es","failure2"],["random","fixed"],["random","randomOff"]]){const differences=reps.map(r=>r.pooled[a].fitness-r.pooled[b].fitness),mean=avg(differences),h=2.571*Math.sqrt(differences.reduce((s,x)=>s+(x-mean)**2,0)/5/6);contrasts[a+" vs "+b]={differences,mean,ci:[mean-h,mean+h],wins:differences.filter(v=>v>0).length};}
 return {stage:"ES009",means,contrasts,genomes:1440,replicates:6,trainTrials:reps.reduce((s,r)=>s+r.train.trials,0),validationTrials:reps.reduce((s,r)=>s+Object.values(r.validation).reduce((a,v)=>a+v.trials,0),0),decisions:reps.reduce((s,r)=>s+r.train.decisions+Object.values(r.validation).reduce((a,v)=>a+v.decisions,0),0),selected:reps.map(r=>({replicate:r.replicate,es:decode(r.train.best.es.genome),random:decode(r.train.best.random.genome)}))};
}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 if(process.argv[2]==="combine")console.log(JSON.stringify(combine(process.argv.slice(3).map(p=>JSON.parse(fs.readFileSync(p,"utf8"))))));
 else {const names=["bai_life77_robustness.js","bai_life91_96_sensory.js","bai_life98_102_consequence.js","bai_life106_107_multi.js","bai_life109_118_ecology_run.js","bai_homeostasis_es_shared.js"],src=names.map(p=>fs.readFileSync(path.join(__dirname,p),"utf8")),hash=s=>crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),pins=new Function(src[5]+"\n;return PINS;")();if(hash(src[5])!==PIN||pins.some((p,i)=>hash(src[i])!==p))throw Error("pin");console.log(JSON.stringify(execute(src.slice(0,5),src[5],Number(process.argv[2]))));}}
