"use strict";
const A=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const N=3072, seeds=Array.from({length:32},(_,i)=>157000+i), costs=[15,45], patterns=["stable","switch","null"];
const hash=x=>crypto.createHash("sha256").update(x).digest("hex");
function frozenTape(){
 const s=fs.readFileSync(path.join(__dirname,"bai_life141_shift.js"),"utf8");
 A.equal(hash(s),"cabbf08355fef9b3e747681a814b2008ec62f1d42ca8a0ab51ce672fd63c1212");
 const end="\nif(process.argv[2]===\"test\")";A.equal(s.split(end).length,2);
 return new Function("require","__dirname",s.split(end)[0]+"\nreturn {make,w};")(require,__dirname);
}
const mask=r=>r.reduce((x,k,i)=>x|(k<<i),0);
function step(s,l,e,a,next,cost){
 const pre=s|next,r=(pre>>a)&1, nas=pre&~(1<<a);
 return [nas,Math.min(5000,e+110*r-40-cost*Number(a!==l))];
}
function dp(tape,cost){
 let frontier=new Int16Array(24);frontier.fill(-1);frontier[21]=2700;
 const peaks=[];let updates=0,steps=0;
 for(const t of tape){
  const next=mask(t.refill),f=new Int16Array(24);f.fill(-1);
  for(let i=0;i<24;i++)if(frontier[i]>0)for(let a=0;a<3;a++){
   const [ns,e]=step(i/3|0,i%3,frontier[i],a,next,cost), j=3*ns+a;
   updates++;if(e>0&&e>f[j])f[j]=e;
  }
  frontier=f;steps++;const p=Math.max(...f);
  if(steps%512===0||steps===tape.length||p<1)peaks.push([steps,p]);
  if(p<1)break;
 }
 return {steps,live:Number(Math.max(...frontier)>0),reserve:Math.max(...frontier),peaks,updates};
}
function greedy(tape,cost){
 let s=7,l=0,e=2700,steps=0,meals=0,moves=0;
 for(const t of tape){
  const next=mask(t.refill),base=s|next;
  // All moves have the same price. Prefer a tie that stays on the current cell.
  const a=[l,0,1,2].filter((v,i,a)=>a.indexOf(v)===i).reduce((j,k)=>step(s,l,e,k,next,cost)[1]>step(s,l,e,j,next,cost)[1]?k:j);
  [s,e]=step(s,l,e,a,next,cost);meals+=(base>>a)&1;moves+=Number(a!==l);l=a;steps++;
  if(e<1)break;
 }
 return {steps,live:Number(e>0),reserve:e,meals,moves};
}
function brute(tape,cost){
 let states=[[7,0,2700]];
 for(const t of tape)states=states.flatMap(([s,l,e])=>[0,1,2].map(a=>{const [ns,ne]=step(s,l,e,a,mask(t.refill),cost);return [ns,a,ne];}).filter(x=>x[2]>0));
 return Math.max(-1,...states.map(x=>x[2]));
}
function verdict(rows){
 const map={};
 for(const p of patterns)for(const k of costs){
  const r=rows.filter(x=>x.pattern===p&&x.cost===k);A.equal(r.length,32);A.equal(new Set(r.map(x=>x.seed)).size,32);
  for(const x of r){
   A.ok(x.dp.steps>=x.greedy.steps);
   if(x.greedy.live)A.ok(x.dp.live&&x.dp.reserve>=x.greedy.reserve);
  }
  const exact=r.reduce((n,r)=>n+r.dp.live,0),now=r.reduce((n,r)=>n+r.greedy.live,0);
  map[p+"/"+k]={clairvoyantSurvivors:exact,stockGreedySurvivors:now,worlds:32,infeasible:32-exact};
 }
 const h=map["switch/45"];
 return {stage:142,n:rows.length,cells:map,interpretation:h.clairvoyantSurvivors===0?"energetically infeasible on all sampled tapes":h.stockGreedySurvivors>=24?"online full-stock sensing suffices on most tapes":h.clairvoyantSurvivors>=24?"physically feasible on most tapes without establishing learnability":"mixed feasibility; separate feasible tapes from impossible ones"};
}
const {make,w}=frozenTape();
if(process.argv[2]==="test"){
 for(let i=0;i<6;i++)for(const p of patterns)for(const c of costs){
  const t=make(w,157900+i,6,p);A.equal(dp(t,c).reserve,brute(t,c));A.ok(dp(t,c).reserve>=greedy(t,c).reserve);
 }
 const t=Array.from({length:128},()=>({refill:[0,0,0]}));A.equal(dp(t,45).live,0);A.equal(greedy(t,45).live,0);A.equal(dp(t,45).steps,74);
 console.log("LIFE142: exact DP agrees with exhaustive paths on small fixtures; no-refill extinction and bounds verified");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(seed=>patterns.flatMap(pattern=>{
  const tape=make(w,seed,N,pattern),digest=hash(JSON.stringify(tape));return costs.map(cost=>({seed,pattern,cost,digest,dp:dp(tape,cost),greedy:greedy(tape,cost)}));
 }));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(verdict(rows),null,2);fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
