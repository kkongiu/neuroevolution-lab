"use strict";
const fs=require("node:fs"),path=require("node:path"),hash=require("node:crypto").createHash,assert=require("node:assert/strict");
const prior=require("./bai_life132_credit.js");
const arms=["adaptiveRetention","fixedFast","fixedSlow","uniformRetention","matchedImmediate","eventOnly","failure2"];
const profiles=["shared","stress"],seeds=Array.from({length:4},(_,i)=>145000+i);
function retained(scores,trace,context,experts,policy,prob,a,r,mode){
 const clip=(v,l,h)=>Math.max(l,Math.min(h,v)), mat=()=>[[0,0,0],[0,0,0]];
 if(!trace.retention)trace.retention={banks:[.9,.99].map(lambda=>({lambda,trace:mat(),utility:mat(),coef:Array(7).fill(0),loss:0})),weight:.5};
 const S=trace.retention,[f,s]=S.banks;
 // Weights at time t depend only on losses through t-1.
 const w=1/(1+Math.exp(clip(10*(f.loss-s.loss),-30,30)));
 S.weight=w;
 for(const b of S.banks){
   const x=[1,...b.trace.flat().map(v=>clip((1-b.lambda)*v,0,4))];
   const prediction=clip(x.reduce((sum,v,i)=>sum+v*b.coef[i],0),-.49,.49);
   const err=r-prediction,norm=x.reduce((sum,v)=>sum+v*v,0);
   b.loss=.98*b.loss+.02*err*err;
   b.coef=b.coef.map((v,i)=>clip(.999*v+.12*err*x[i]/norm,-1,1));
   for(let c=0;c<2;c++)for(const j of experts){
      b.trace[c][j]=clip(b.lambda*b.trace[c][j]+(c===context?policy[j][a]/prob[a]:0),0,100);
      b.utility[c][j]=clip(.995*b.utility[c][j]+.08*r*(1-b.lambda)*b.trace[c][j],-4,4);
   }
 }
 const blend={adaptiveRetention:w,fixedFast:1,fixedSlow:0,uniformRetention:.5,matchedImmediate:0}[mode];
 if(blend===undefined)throw Error("retention mode");
 for(let c=0;c<2;c++)for(const j of experts){
   scores[c][j]=mode==="matchedImmediate"?clip(.995*scores[c][j]+(c===context?.08*.01*r*policy[j][a]/prob[a]:0),-4,4):blend*f.utility[c][j]+(1-blend)*s.utility[c][j];
 }
}
function harness(){
 const s=fs.readFileSync(path.join(__dirname,"bai_life132_credit.js"),"utf8");
 assert.equal(hash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),"5ff7ddae8f26658ec78693c88b8bd9301752c2fe");
 const before="if(opt.creditLambda!==undefined){('+credit.toString()+')(utility,trace,qkey,activeExperts(mode),arb.policies,arb.prob,a,r,opt.creditLambda);}else{";
 const after="if(opt.retention!==undefined){('+retained.toString()+')(utility,trace,qkey,activeExperts(mode),arb.policies,arb.prob,a,r,opt.retention);}else{";
 assert.equal(s.split(before).length,2);
 const cut=s.indexOf("if(require.main===module)");assert.ok(cut>0);
 return new Function("require","__dirname","retained",s.slice(0,cut).replace(before,()=>after)+"\nreturn {harness,inputs};")(require,__dirname,retained);
}
function experiment(H,condition,delay,positive,ss,ticks){
 const src=H.inputs(),h=H.harness(),{M,L}=h.build(src.slice(0,5),src[5],condition,delay,positive),rows=[];
 for(const seed of ss)for(const profile of profiles)for(const arm of arms){
   const base=arms.indexOf(arm)<5?"utility":arm;
   const opts=h.opts(base,8);
   rows.push({...M.run(L,seed,base,profile,ticks,base==="utility"?{...opts,retention:arm}:opts),arm});
 }
 assert.equal(new Set(rows.map(r=>[r.seed,r.profile,r.arm].join("/"))).size,ss.length*profiles.length*arms.length);
 assert.ok(rows.every(r=>r.initialStock+r.supplied-r.consumed===r.finalStock&&r.peak<=8&&r.steps<=r.scheduled&&Number.isFinite(r.fitness)&&Number.isFinite(r.survival)));
 return {stage:133,phase:"development",condition,delay,positive,seeds:ss,profiles,arms,ticks,trials:rows.length,decisions:rows.reduce((n,r)=>n+r.steps,0),rows};
}
function test(){
 const z=()=>[[0,0,0],[0,0,0]],sc=z(),t=z(),pol=[[1,0],[0,1],[.5,.5]],p=[.5,.5];
 retained(sc,t,0,[0,1,2],pol,p,0,.4,"matchedImmediate");
 assert.equal(sc[0][0],.08*.01*.4*2);assert.equal(sc[1][0],0);
 for(let i=0;i<2000;i++)retained(sc,t,i%2,[0,1,2],pol,p,i%2,(i%3-1)*.4,"adaptiveRetention");
 assert.ok(sc.flat().every(v=>Number.isFinite(v)&&Math.abs(v)<=4));
 assert.ok(t.retention.banks.every(b=>b.trace.flat().every(v=>v>=0&&v<=100)&&b.coef.every(v=>Number.isFinite(v)&&Math.abs(v)<=1)));
 assert.ok(t.retention.weight>0&&t.retention.weight<1);
 const H=harness();
 for(const d of [8,32]){
   const a=experiment(H,"hidden",d,true,[145100],128);
   assert.deepEqual(a,experiment(H,"hidden",d,true,[145100],128));
 }
 // Verify our immediate arm reproduces the pinned LIFE132 normalized update.
 const expected=prior.harness();const s=H.inputs();const {M,L}=expected.build(s.slice(0,5),s[5],"hidden",8,true);
 const H2=H.harness(),P=H2.build(s.slice(0,5),s[5],"hidden",8,true),opt=expected.opts("utility",8);
 const old=fs.readFileSync(path.join(__dirname,"bai_life132_validation.js"),"utf8");
 assert.equal(hash("sha1").update("blob "+Buffer.byteLength(old)+"\0").update(old).digest("hex"),"c63b079c9a437cb9800ac3d42aff916f0734abf9");
 const V=new Function("require","__dirname",old.slice(0,old.lastIndexOf("if(require.main===module)"))+"\nreturn setup();")(require,__dirname);
 const Q=V.harness().build(s.slice(0,5),s[5],"hidden",8,true);
 const r=Q.M.run(Q.L,145100,"utility","shared",128,{...opt,matchedImmediate:true});
 const candidate=P.M.run(P.L,145100,"utility","shared",128,{...opt,retention:"matchedImmediate"});
 assert.deepEqual(candidate,r);
 const a=P.M.run(P.L,145100,"utility","shared",128,opt);
 const b=M.run(L,145100,"utility","shared",128,opt);
 assert.deepEqual(a,b);
 const fixed=z(),u=z();
 retained(fixed,u,0,[0,1,2],pol,p,0,.4,"fixedFast");
 assert.equal(fixed[0][0],u.retention.banks[0].utility[0][0]);
 console.log("LIFE133: bounded states, fixed-arm routing, unchanged no-option path, deterministic 8/32, and normalized immediate step OK");
}
function combine(paths){
 const cells=paths.map(p=>JSON.parse(fs.readFileSync(p,"utf8"))),keys=new Set();
 assert.equal(cells.length,4);
 for(const c of cells){
   assert.equal(c.stage,133);assert.equal(c.phase,"development");assert.equal(c.condition,"hidden");assert.equal(c.ticks,2400);
   assert.ok([8,32].includes(c.delay)&&typeof c.positive==="boolean");
   const key=c.delay+"/"+c.positive;assert.ok(!keys.has(key));keys.add(key);
   assert.deepEqual(c.seeds,seeds);assert.deepEqual(c.profiles,profiles);assert.deepEqual(c.arms,arms);
   assert.equal(c.rows.length,56);assert.equal(c.trials,c.rows.length);
   for(const seed of seeds)for(const p of profiles)for(const a of arms)assert.equal(c.rows.filter(r=>r.seed===seed&&r.profile===p&&r.arm===a).length,1);
   assert.ok(c.rows.every(r=>r.initialStock+r.supplied-r.consumed===r.finalStock&&r.peak<=8&&r.steps<=r.scheduled&&[r.net,r.fitness,r.survival].every(Number.isFinite)));
   assert.equal(c.decisions,c.rows.reduce((n,r)=>n+r.steps,0));
 }
 const metrics=["fitness","survival","net","gross"];
 const summary={stage:133,phase:"development",promotion:"not_evaluated",trials:cells.reduce((n,c)=>n+c.trials,0),decisions:cells.reduce((n,c)=>n+c.decisions,0),cells:cells.map(c=>({delay:c.delay,positive:c.positive,means:Object.fromEntries(arms.map(a=>[a,Object.fromEntries(metrics.map(m=>[m,c.rows.filter(r=>r.arm===a).reduce((n,r)=>n+r[m],0)/(seeds.length*profiles.length)]))]))}))};
 console.log(JSON.stringify(summary,null,2));
}
if(require.main===module){const [cmd,raw,signal]=process.argv.slice(2);
 if(cmd==="test")test();
 else if(cmd==="combine")combine(process.argv.slice(3));
 else if(cmd==="develop"&&[8,32].includes(Number(raw))&&["positive","negative"].includes(signal))console.log(JSON.stringify(experiment(harness(),"hidden",Number(raw),signal==="positive",seeds,2400)));
 else throw Error("test | develop 8|32 positive|negative | combine FILE...");
}
