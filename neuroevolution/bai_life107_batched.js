"use strict";
// LIFE103–108 protocol 4bf9db30b973f2e7e137ecfd350f156e13485665.
const PIN77="f420cd677d9ff69bd3a11b022d1e62fed66a8c62",PIN96="1978362ebf9f88f2399358158260ef3452d9e7db",PIN102="aad7baead401c7f0c3702e76a6868cbff298db1b";
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length,range=n=>Array.from({length:n},(_,i)=>i);
const assert={equal(a,b){if(a!==b)throw Error("assert "+a+" != "+b);},ok(a){if(!a)throw Error("assert failed");}};
function edit(s,a,b){assert.equal(s.split(a).length,2);return s.replace(a,b);}
function generalize(s){
 s=edit(s,"const G=E.global.slice(),gn=[32,32]","const G=E.global.slice(),K=G.length,gn=G.map(()=>32)");
 s=edit(s,"actionCounts=[0,0],outcomeCounts=[0,0]","actionCounts=G.map(()=>0),outcomeCounts=G.map(()=>0)");
 s=edit(s,"n:[0,0],s:[0,0]","n:G.map(()=>0),s:G.map(()=>0)");
 s=edit(s,"if(evidence&&b)for(let a=0;a<2;a++)","if(evidence&&b)for(let a=0;a<K;a++)");
 s=edit(s,":[.5,.5],w=",":G.map(()=>.5),w=");
 s=edit(s,"for(let a=0;a<2;a++){gn[a]","for(let a=0;a<K;a++){gn[a]");
 s=edit(s,"const explore=o.explore<.10,a=explore?Math.floor(o.pick*2):p[0]===p[1]?Math.floor(o.tie*2):Number(p[1]>p[0]),y=o.y[a];","const explore=o.explore<.10,best=p.map((v,i)=>v===Math.max(...p)?i:-1).filter(i=>i>=0),a=explore?Math.floor(o.pick*K):best[Math.floor(o.tie*best.length)],y=o.y[a];");
 return s;
}
function setup(source,sensory,consequence){
 const C=new Function(consequence+"\n;return {setup,env,agent,transition};")(),old=C.setup(source,sensory);
 let q=consequence.slice(0,consequence.indexOf("const profiles="));
 q=edit(q,"const all=M(),early=M(),post=M(),useful=M(),shift=M(),rare=M(),late=M();const assigned=[];","const all=M(),early=M(),post=M(),useful=M(),shift=M(),rare=M(),late=M(),first=M(),later=M();const assigned=[];");
 q=edit(q,"if(o.lateReturn&&o.j<8)record(late,a,p[a],y,o);","if(o.lateReturn&&o.j<8)record(late,a,p[a],y,o);if(o.rareReturn&&o.j===0)record(first,a,p[a],y,o);if(o.rareReturn&&o.j>0&&o.j<8)record(later,a,p[a],y,o);");
 q=edit(q,"out.assigned=assigned;return out;","out.assigned=assigned;out.first={...first,reward:first.n?first.food/first.n:0};out.later={...later,reward:later.n?later.food/later.n:0};return out;");
 const Q=new Function(q+"\n;return {setup,env,agent,transition,modes};")();
 const S=Q.setup(generalize(source),sensory);
 return {...S,C,old,Q};
}
const binaryProfiles=["clean","noisy","ambiguous","interleaved","drift","reversal","alias"],multiProfiles=["clean","noisy","ambiguous","interleaved","alias"],finalProfiles=["clean","noisy","interleaved","alias","shifted"];
function env(S,seed,p,K){
 const z=S.C.env(S.old,seed,p==="shifted"?"noisy":p);
 if(K===2&&p!=="shifted")return z;
 const G=Array.from({length:K},(_,a)=>a===0?.75:.25);
 const stream=z.E.stream.map(o=>{
   let probs=o.probs;
   if(K>2){const id=o.id,preferred=id>=24?1+(id-24)%(K-1):id<8?1+id%(K-1):0,hi=id>=24?.85:id<8?.55:p==="shifted"?.60:.75,lo=id>=24?.15:id<8?.45:p==="shifted"?.40:.25;probs=G.map((_,a)=>a===preferred?hi:lo);}
   else if(p==="shifted"&&o.id>=8&&o.id<24)probs=[.60,.40];
   return {...o,probs};
 });
 const E={...z.E,global:G,stream};
 const T=S.old.old.base.tape(seed,E).map((o,i)=>({...o,rareReturn:z.T[i].rareReturn,lateReturn:z.T[i].lateReturn}));
 return {...z,E,T};
}
function agent(S,seed,name,G,truth=null){
 const K=G.length,cap=Math.floor(28/K);
 if(name==="oracle"||name==="dual"){const x=S.Q.agent(S,seed,name,G,name==="oracle"?truth:null);return {assign:c=>x.assign(c),feedback(a,y){assert.ok(Number.isInteger(a)&&a>=0&&a<K);x.feedback(0,y);},audit:()=>x.audit()};}
 S.Q.modes.bounded={cap,smooth:true,reset:true};
 const base=S.Q.agent(S,seed,"bounded",G),rand=S.old.old.base.rng(seed*1769+819);
 let t=0,awaiting=false,state=0,res=0,outcome=0,previous=0,count=0;
 const means=G.slice(),trace=G.map(()=>0),delay=Array(32).fill(0);
 return {
   assign(cue){
     assert.ok(!awaiting);awaiting=true;const slot=base.assign(cue);let key=0;
     if(name==="unsplit")key=slot;
     else {
       if(name==="random")state=Math.floor(rand()*K);
       if(name==="persistent"&&rand()<.2)state=1-state;
       if(name==="actionOnly")state=previous;
       if(name==="outcomeOnly")state=Math.min(K-1,Math.floor((outcome+.5)*K));
       if(name==="signed"||name==="learnedSigned"||name==="flipped"||name==="delayed")state=Number(res>0)^(name==="flipped"&&t>0?1:0);
       if(name==="vector"||name==="learnedVector")state=trace.indexOf(Math.max(...trace));
       key=K*slot+state;
     }
     t++;assert.ok(key>=0&&key<28);return key;
   },
   feedback(a,y){
     assert.ok(awaiting&&Number.isInteger(a)&&a>=0&&a<K&&(y===0||y===1));awaiting=false;
     base.feedback(0,y); // unsplit base ignores action; only wrapper uses selected action
     const baseline=name==="learnedSigned"||name==="learnedVector"?means[a]:G[a],err=y-baseline;
     if(name==="signed"||name==="learnedSigned"||name==="flipped")res=.65*res+.35*(a===1?1:-1)*err;
     if(name==="delayed"){const i=count%32,old=delay[i];delay[i]=(a===1?1:-1)*err;res=.65*res+.35*old;}
     if(name==="vector"||name==="learnedVector"){for(let j=0;j<K;j++)trace[j]*=.65;trace[a]+=.35*err;}
     if(name==="learnedSigned"||name==="learnedVector")means[a]=.98*means[a]+.02*y;
     outcome=.65*outcome+.35*(y-.5);previous=a;count++;
   },
   audit(){assert.ok(!awaiting&&count===t);return {...base.audit(),feedbackCount:count};}
 };
}
function spec(stage){
 if(stage===103)return [binaryProfiles,[2],["signed","unsplit","random","persistent","actionOnly"],16];
 if(stage===104)return [binaryProfiles,[2],["signed","persistent","outcomeOnly","delayed","flipped","unsplit"],16];
 if(stage===105)return [binaryProfiles,[2],["signed","learnedSigned","vector","learnedVector","random","unsplit"],16];
 if(stage===106)return [multiProfiles,[3,4],["unsplit","random","actionOnly","outcomeOnly","vector","learnedVector","oracle","dual"],16];
 if(stage===107)return [finalProfiles,[2,3,4],["unsplit","random","actionOnly","outcomeOnly","vector","learnedVector","oracle","dual"],32];
 throw Error("stage");
}
function evaluate(stage,source,sensory,consequence,batch=null){
 const S=setup(source,sensory,consequence),[profiles,Ks,arms,N]=spec(stage),lo=57100+(stage-103)*100,seeds=range(N).map(i=>lo+i).filter((_,i)=>batch===null||Math.floor(i/8)===batch),rows=[];
 let equivalence=0,firstChecks=0;
 for(const seed of seeds)for(const p of profiles)for(const K of Ks){
   const {E,cues,T}=env(S,seed,p,K),truth=T.map(o=>o.id);
   for(const name of arms){
     const A=agent(S,seed,name,E.global,truth),o=S.run(seed,p,name==="dual"?"global_dual":"triple_selective",{...E,finalUseful:[]},T,A,cues),audit=A.audit();
     assert.equal(audit.feedbackCount,T.length);assert.equal(o.all.n,T.length);assert.equal(o.first.n+o.later.n,o.rare.n);firstChecks++;
     assert.ok(o.peak<=8&&audit.bank<=Math.floor(28/K)&&o.assigned.every(id=>id>=0&&id<28));
     if(stage===103&&name==="signed"){
       const oldA=S.C.agent(S.old,seed,"resetSplit14",E.global),old=S.old.run(seed,p,"triple_selective",{...E,finalUseful:[]},T,oldA,cues);
       const {first,later,...rest}=o;assert.equal(JSON.stringify(rest),JSON.stringify(old));equivalence++;
     }
     rows.push({seed,profile:p,K,arm:name,gross:o.all.reward,rare:o.rare.reward,first:o.first.reward,later:o.later.reward,late:o.late.reward,brier:o.all.brier,post:o.post.reward,expected:o.all.expected,evictions:o.evictions,peak:o.peak,steps:o.all.n,rareSteps:o.rare.n,firstSteps:o.first.n,laterSteps:o.later.n,bank:audit.bank,...S.diagnostic(o.assigned,truth)});
   }
 }
 assert.equal(rows.length,seeds.length*profiles.length*Ks.length*arms.length);
 if(batch!==null)return {stage,batch,seeds,profiles,Ks,arms,trials:rows.length,decisions:rows.reduce((s,r)=>s+r.steps,0),equivalence,firstChecks,rows};
 return summarize(stage,rows,seeds,profiles,Ks,arms,N,equivalence,firstChecks);
}
function summarize(stage,rows,seeds,profiles,Ks,arms,N,equivalence,firstChecks){
 assert.equal(rows.length,N*profiles.length*Ks.length*arms.length);assert.equal(seeds.length,N);
 const lookup=new Map(rows.map(r=>[r.seed+"/"+r.profile+"/"+r.K+"/"+r.arm,r]));assert.equal(lookup.size,rows.length);
 const metrics=["gross","rare","first","later","late","brier","post","expected","evictions","bank","purity","collision"],means={};
 const slices=[["pooled",profiles,Ks],...profiles.map(p=>[p,[p],Ks]),...Ks.map(k=>["K"+k,profiles,[k]]),["hard",profiles.filter(p=>p==="interleaved"||p==="alias"),Ks]];
 for(const [label,ps,ks] of slices)means[label]=Object.fromEntries(arms.map(a=>{const rr=rows.filter(r=>r.arm===a&&ps.includes(r.profile)&&ks.includes(r.K));return [a,Object.fromEntries(metrics.map(k=>[k,avg(rr.map(r=>r[k]))]))];}));
 function contrast(a,b,m,ps=profiles,ks=Ks){const d=seeds.map(seed=>avg(ps.flatMap(p=>ks.map(k=>lookup.get(seed+"/"+p+"/"+k+"/"+a)[m]-lookup.get(seed+"/"+p+"/"+k+"/"+b)[m])))),v=avg(d),h=(N===32?2.040:2.131)*Math.sqrt(d.reduce((z,x)=>z+(x-v)**2,0)/(N-1)/N);return {mean:v,ci:[v-h,v+h],differences:d};}
 const comparisons={};for(const a of arms)for(const b of arms)if(a!==b){const key=a+" vs "+b;comparisons[key]={};for(const [label,ps,ks] of slices)comparisons[key][label]=Object.fromEntries(["gross","rare","first","later","brier"].map(m=>{const {differences,...stat}=contrast(a,b,m,ps,ks);return [m,stat];}));}
 let gates=null,passed=false;
 if(stage===107){
   const g=(name,b,m,ps,ks,margin)=>({name,control:b,metric:m,profiles:ps,Ks:ks,margin,...contrast("learnedVector",b,m,ps,ks)});
   gates=[g("rare_superiority_random","random","rare",profiles,Ks,0),g("rare_superiority_unsplit","unsplit","rare",profiles,Ks,0),g("gross_NI_unsplit","unsplit","gross",profiles,Ks,-.005),g("hard_rare_superiority_random","random","rare",["interleaved","alias"],Ks,0),g("multi_action_rare_superiority_random","random","rare",profiles,[3,4],0)].map(x=>({...x,pass:x.ci[0]>x.margin}));
   gates.push({name:"capacity_ledger",pass:rows.every(r=>r.peak<=8&&r.bank<=Math.floor(28/r.K)&&r.rareSteps===r.firstSteps+r.laterSteps)});passed=gates.every(g=>g.pass);
 }
 return {stage,seeds,profiles,Ks,arms,trials:rows.length,decisions:rows.reduce((s,r)=>s+r.steps,0),equivalence,firstChecks,means,comparisons,gates,passed,rows};
}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 const read=(name,pin)=>{const s=fs.readFileSync(path.join(__dirname,name),"utf8");assert.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),pin);return s;};
 const stage=Number(process.argv[2]);if(process.argv[3]==="combine"){const batches=process.argv.slice(4).map(p=>JSON.parse(fs.readFileSync(p,"utf8")));console.log(JSON.stringify(combine(batches)));}else console.log(JSON.stringify(evaluate(stage,read("bai_life77_robustness.js",PIN77),read("bai_life91_96_sensory.js",PIN96),read("bai_life98_102_consequence.js",PIN102),process.argv[3]===undefined?null:Number(process.argv[3]))));
}

function combine(batches){const [profiles,Ks,arms,N]=spec(107);assert.equal(batches.length,4);batches=batches.slice().sort((a,b)=>a.batch-b.batch);for(let i=0;i<4;i++){const b=batches[i];assert.equal(b.batch,i);assert.equal(JSON.stringify(b.seeds),JSON.stringify(range(8).map(j=>57500+i*8+j)));assert.equal(JSON.stringify(b.profiles),JSON.stringify(profiles));assert.equal(JSON.stringify(b.Ks),JSON.stringify(Ks));assert.equal(JSON.stringify(b.arms),JSON.stringify(arms));}return summarize(107,batches.flatMap(b=>b.rows),batches.flatMap(b=>b.seeds),profiles,Ks,arms,N,batches.reduce((s,b)=>s+b.equivalence,0),batches.reduce((s,b)=>s+b.firstChecks,0));}
