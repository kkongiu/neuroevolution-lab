"use strict";
// LIFE114 opt-in adapter contract: not wired into original continuous FlyLoop.
// Historical worker e25c8f8469a4fd7a4c3fb7bcd36becacf9d6ad4e uses 8 local normalized inputs.
// Caller owns physics, reflexes, safety, and must deliver chosen post-action outcome.
const PINS=["f420cd677d9ff69bd3a11b022d1e62fed66a8c62","1978362ebf9f88f2399358158260ef3452d9e7db","aad7baead401c7f0c3702e76a6868cbff298db1b","c203e8af060bbc48fac94ba999f697e290f878ff","34a3888ea47fd6ead7ff58e6d7f58e2d90bc2ec8"];
const range=n=>Array.from({length:n},(_,i)=>i),check=(x,msg="contract")=>{if(!x)throw Error(msg);};
function load(src){check(src.length===5);const E=new Function(src[4]+"\n;return {setup,brain};")();return {E,D:E.setup(...src.slice(0,4))};}
function createAdapter(L,seed,arm="vector"){
 const G=[.5,.5,.5,.5],r=L.D.base.rng(seed*9173+71),tie=L.D.base.shuffle(range(28),L.D.base.rng(seed*2579+33));
 const B=L.E.brain(G,tie,L.D.C.agent(L.D.S,seed,arm,G));let pending=null,steps=0,feedbackCount=0;
 const motors=[[0,0],[1,0],[0,-1],[0,1]];
 return {
  step(input){
   check(pending===null,"feedback required");
   check(Array.isArray(input)&&input.length===8&&input.every(v=>Number.isFinite(v)&&v>=-1&&v<=1),"8 normalized local observations required");
   // Six-bit bridge: first four channels, mean of pair 4/5, mean of pair 6/7.
   const v=[...input.slice(0,4),(input[4]+input[5])/2,(input[6]+input[7])/2];
   const cue=v.map(x=>Math.abs(x)<.25?-1:Number(x>0));
   const a=B.choose(cue,{explore:r(),pick:r(),tie:r()}).a;
   pending=a;steps++;return {action:a,motor:motors[a].slice()};
  },
  feedback(action,y){
   check(pending!==null&&pending===action&&(y===0||y===1),"chosen action and binary outcome required");
   B.feedback(action,y);feedbackCount++;pending=null;
  },
  audit(){check(pending===null&&steps===feedbackCount);const a=B.audit();check(a.steps===steps&&a.peak<=8&&a.bank<=7);return {...a,feedbackCount};}
 };
}
function evaluate(src){
 const L=load(src),rows=[];let rejectionChecks=0,prefixChecks=0;
 const expectReject=fn=>{let rejected=false;try{fn();}catch(e){rejected=true;}check(rejected);rejectionChecks++;};
 for(const seed of range(16).map(i=>58600+i)){
  const a=createAdapter(L,seed),b=createAdapter(L,seed),r=L.D.base.rng(seed*8117+173);
  expectReject(()=>a.feedback(0,0));expectReject(()=>a.step([0]));expectReject(()=>a.step([NaN,0,0,0,0,0,0,0]));
  const counts=[0,0,0,0];let food=0;
  for(let t=0;t<256;t++){
   const input=range(8).map(()=>2*r()-1),x=a.step(input),z=b.step(input);check(JSON.stringify(x)===JSON.stringify(z));prefixChecks++;
   check(x.motor.length===2&&x.motor.every(v=>v>=-1&&v<=1));counts[x.action]++;
   if(t===0){expectReject(()=>a.step(input));expectReject(()=>a.feedback((x.action+1)%4,0));expectReject(()=>a.feedback(x.action,2));}
   // Exogenous fixture outcome, not world physics or an efficacy test.
   const y=Number(r()<.5);a.feedback(x.action,y);b.feedback(z.action,y);food+=y;
  }
  expectReject(()=>a.feedback(0,0));const audit=a.audit();check(JSON.stringify(audit)===JSON.stringify(b.audit()));rows.push({seed,counts,fixtureFood:food,...audit});
 }
 return {stage:114,scope:"adapter contract only; original FlyLoop not executed",trials:rows.length,decisions:rows.reduce((s,r)=>s+r.steps,0),rejectionChecks,prefixChecks,rows};
}
if(typeof module!=="undefined")module.exports={load,createAdapter,evaluate};
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 const paths=["bai_life77_robustness.js","bai_life91_96_sensory.js","bai_life98_102_consequence.js","bai_life106_107_multi.js","bai_life109_118_ecology_run.js"];
 const src=paths.map((p,i)=>{const s=fs.readFileSync(path.join(__dirname,p),"utf8");check(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex")===PINS[i]);return s;});console.log(JSON.stringify(evaluate(src)));
}
