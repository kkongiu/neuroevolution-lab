"use strict";
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto"),assert=require("node:assert/strict");
const PIN="c752dcd33d9a0cd086f3bbc6b742fe36336f5129";
const hash=s=>crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex");
function credit(scores,traces,context,experts,policies,prob,a,r,lambda){
 if(!(lambda>=0&&lambda<1)||!Number.isFinite(r)||!(prob[a]>0))throw Error("credit input");
 const clamp=(x,l,h)=>Math.max(l,Math.min(h,x));
 for(let c=0;c<2;c++)for(const j of experts){
   traces[c][j]=clamp(lambda*traces[c][j]+(c===context?policies[j][a]/prob[a]:0),0,100);
   if(lambda===0&&c!==context)continue;
   scores[c][j]=clamp(.995*scores[c][j]+.08*r*(1-lambda)*traces[c][j],-4,4);
 }
}
function harness(){
 let s=fs.readFileSync(path.join(__dirname,"bai_life131_utility.js"),"utf8");
 assert.equal(hash(s),PIN);
 const once=(a,b)=>{assert.equal(s.split(a).length,2,a);s=s.replace(a,()=>b);};
 once('utility=[[0,0,0],[0,0,0]],activeExperts','utility=[[0,0,0],[0,0,0]],trace=[[0,0,0],[0,0,0]],activeExperts');
 const original='for(const j of activeExperts(mode)){utility[qkey][j]=clamp(.995*utility[qkey][j]+.08*r*arb.policies[j][a]/arb.prob[a],-4,4);}';
 once(original,'if(opt.creditLambda!==undefined){('+credit.toString()+')(utility,trace,qkey,activeExperts(mode),arb.policies,arb.prob,a,r,opt.creditLambda);}else{'+original+'}');
 const cut=s.indexOf('if(typeof require!=="undefined"&&require.main===module)');
 assert.ok(cut>0);
 return new Function(s.slice(0,cut)+"\n;return {build,opts,ARMS};")();
}
function inputs(){
 const names=["bai_life77_robustness.js","bai_life91_96_sensory.js","bai_life98_102_consequence.js","bai_life106_107_multi.js","bai_life109_118_ecology_run.js","bai_homeostasis_es_shared.js"];
 const src=names.map(p=>fs.readFileSync(path.join(__dirname,p),"utf8"));
 assert.equal(hash(src[5]),"7d8fd6423c0b574ffdd6c55b8a22dbbb0dc0217b");
 const pins=new Function(src[5]+"\n;return PINS;")();
 pins.forEach((p,i)=>assert.equal(hash(src[i]),p));
 return src;
}
function selfTest(){
 const z=()=>[[0,0,0],[0,0,0]],p={0:[1,0],1:[0,1],2:[.5,.5]},q=[.5,.5];
 let s=z(),e=z();
 credit(s,e,0,[0,1,2],p,q,0,.4,0);assert.equal(s[0][0],.08*.4*2);assert.equal(s[1][0],0);
 s=z();e=z();credit(s,e,0,[0],p,q,0,0,.9);credit(s,e,1,[0],p,q,1,.4,.9);assert.ok(s[0][0]>0);assert.equal(s[1][0],0);
 for(let i=0;i<10000;i++)credit(s,e,0,[0],p,q,0,.49,.99);
 assert.ok(s.flat().every(x=>Number.isFinite(x)&&Math.abs(x)<=4));assert.ok(e.flat().every(x=>x>=0&&x<=100));
 const H=harness(),src=inputs();let fixtures=0;
 for(const [condition,delay,informative] of [["hidden",8,true],["hidden",32,false],["combined",8,true]]){
 const {M,L}=H.build(src.slice(0,5),src[5],condition,delay,informative);
 for(const profile of ["shared","stress"])for(const arm of ["utility","utilityNoTemporal"]){
 const opt=H.opts(arm,delay);
 const a=M.run(L,142000,arm,profile,128,opt),b=M.run(L,142000,arm,profile,128,{...opt,creditLambda:0});
 assert.deepEqual(a,b);fixtures++;
 }}
 console.log(JSON.stringify({stage:132,unitChecks:"passed",equivalenceFixtures:fixtures}));
}
function develop(condition,delay,informative){
 const H=harness(),src=inputs(),{M,L}=H.build(src.slice(0,5),src[5],condition,delay,informative);
 const seeds=Array.from({length:8},(_,i)=>142000+i),profiles=["shared","stress"],rows=[];
 const arms=["adaptive","uniformPolicy","temporalOnly","eventOnly","failure2","utility","utilityNoTemporal"],lambdas=[.8,.9,.95,.98,.99];
 for(const seed of seeds)for(const profile of profiles){
 for(const arm of arms)rows.push(M.run(L,seed,arm,profile,2400,H.opts(arm,delay)));
 for(const lambda of lambdas)for(const arm of ["utility","utilityNoTemporal"]){
 const r=M.run(L,seed,arm,profile,2400,{...H.opts(arm,delay),creditLambda:lambda});rows.push({...r,arm:arm+"@"+lambda});
 }}
 assert.ok(rows.every(r=>r.initialStock+r.supplied-r.consumed===r.finalStock&&r.peak<=8&&r.steps<=r.scheduled));
 console.log(JSON.stringify({stage:132,phase:"development",condition,delay,informative,seeds,profiles,trials:rows.length,ledgers:true,rows}));
}
if(require.main===module){if(process.argv[2]==="test")selfTest();else if(process.argv[2]==="develop")develop(process.argv[3],Number(process.argv[4]),process.argv[5]!=="negative");else throw Error("use test or develop CONDITION DELAY positive|negative");}
module.exports={credit,harness,selfTest,develop};
