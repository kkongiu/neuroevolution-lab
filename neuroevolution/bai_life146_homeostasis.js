"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072,seeds=Array.from({length:64},(_,i)=>161000+i),costs=[15,45],patterns=["stable","switch","null"],arms=["localFixed","costAdaptive","blind","fixedPhys","adaptivePhys","adaptiveMemory"],avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const s=fs.readFileSync(path.join(__dirname,"bai_life144_cost.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),"e317fb82421fd65db4d24dd4489b6fe5897898cf");
const end=s.indexOf("\nfunction summarize(rows)");A.ok(end>0);
const B=new Function("require","__dirname",s.slice(0,end)+"\nreturn {run,B};")(require,__dirname);
function run(seed,signal,arm,tape,cost){
 if(["localFixed","costAdaptive"].includes(arm))return B.run(seed,signal,arm,tape,cost);
 const stock=[1,1,1],Q=new Map();let energy=2700,loc=0,previous=0,net=0,steps=0,food=0,moves=0,added=0,discard=0,live=1;
 const early={steps:0,moves:0,food:0,net:0};
 for(const {cue,draw,refill} of tape){
  steps++;for(let i=0;i<3;i++){added+=refill[i];const total=stock[i]+refill[i];discard+=Math.max(0,total-1);stock[i]=Math.min(1,total);}
  const key=[Number(stock[loc]>0),Number(cue[0]===cue[1]),(cue[0]-loc+3)%3,(cue[1]-loc+3)%3];
  if(arm!=="blind")key.push(energy<1500?0:energy<3500?1:2);
  if(arm==="adaptiveMemory")key.push(previous);
  const k=key.join("/");if(!Q.has(k))Q.set(k,[0,0,0]);const q=Q.get(k),best=Math.max(...q),ties=q.filter(v=>v===best).length,eps=arm==="fixedPhys"&&energy<1500?.05:.15;
  const p=q.map(v=>eps/3+(v===best?(1-eps)/ties:0));
  const rel=draw<p[0]?0:draw<p[0]+p[1]?1:2,a=(loc+rel)%3;
  const r=Number(stock[a]>0),m=Number(a!==loc),delta=110*r-40-cost*m;
  stock[a]-=r;food+=r;moves+=m;net+=delta;energy=Math.min(5000,energy+delta);
  q[rel]+=.08*(delta/100-q[rel]);previous=r;loc=a;
  if(steps<=128){early.steps++;early.moves+=m;early.food+=r;early.net+=delta;}
  if(energy<=0){live=0;break;}
 }
 return {seed,signal,arm,cap:1,cost,scheduled:tape.length,steps,food,moves,live,net,added,discard,residual:stock.reduce((a,b)=>a+b,0),energy,early};
}
function ledger(r){
 A.equal(r.net,110*r.food-40*r.steps-r.cost*r.moves);A.equal(3+r.added,r.discard+r.food+r.residual);A.equal(r.live,Number(r.energy>0));if(r.live)A.equal(r.steps,r.scheduled);
 A.equal(r.early.net,110*r.early.food-40*r.early.steps-r.cost*r.early.moves);A.equal(r.early.steps,Math.min(128,r.steps));
}
function summarize(rows){
 A.equal(rows.length,2304);const map=new Map(rows.map(r=>[[r.seed,r.cost,r.signal,r.arm].join("/"),r]));A.equal(map.size,rows.length);
 for(const r of rows){A.ok(seeds.includes(r.seed)&&costs.includes(r.cost)&&patterns.includes(r.signal)&&arms.includes(r.arm));A.equal(r.scheduled,N);ledger(r);}
 const get=(s,k,p,a)=>map.get([s,k,p,a].join("/")),e=r=>r.net/100/N,l=r=>r.live;
 const gate=(name,a,b,m,lo)=>{const d=seeds.map(s=>m(get(s,45,"switch",a))-m(get(s,45,"switch",b))),mean=avg(d),h=1.998340542520741*Math.sqrt(d.reduce((s,v)=>s+(v-mean)**2,0)/63/64);return {name,mean,ci:[mean-h,mean+h],lo,pass:mean-h>lo}};
 const absolute=avg(seeds.map(s=>l(get(s,45,"null","adaptiveMemory"))));
 const gates=[gate("phys/blind energy","adaptivePhys","blind",e,0),gate("phys/blind survival","adaptivePhys","blind",l,-.05),gate("phys/fixedPhys energy","adaptivePhys","fixedPhys",e,-.025),gate("memory/phys energy","adaptiveMemory","adaptivePhys",e,0),gate("memory/localFixed survival","adaptiveMemory","localFixed",l,-.05),{name:"null45 memory absolute survival",mean:absolute,lo:.5,pass:absolute>=.5}];
 const means={};for(const p of patterns)for(const k of costs){means[p+"/"+k]={};for(const a of arms){const rr=seeds.map(s=>get(s,k,p,a));means[p+"/"+k][a]={energy:avg(rr.map(e)),survival:avg(rr.map(l)),deaths:rr.filter(r=>!r.live).length,food:avg(rr.map(r=>r.food/N)),moves:avg(rr.map(r=>r.moves/N)),early:Object.fromEntries(["steps","moves","food","net"].map(x=>[x,avg(rr.map(r=>r.early[x]))]))};}}
 return {stage:146,trials:rows.length,scheduled:N*rows.length,steps:rows.reduce((s,r)=>s+r.steps,0),gates,passed:gates.every(g=>g.pass),means};
}
if(process.argv[2]==="test"){
 for(const p of patterns)for(const k of costs){const t=B.B.make(B.B.w,161900,1536,p);for(const a of arms){const r=run(161900,p,a,t,k);ledger(r);A.deepEqual(r,run(161900,p,a,t,k));if(["localFixed","costAdaptive"].includes(a))A.deepEqual(r,B.run(161900,p,a,t,k));}}
 console.log("LIFE146 replay, reference equivalence and ledgers OK");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(s=>patterns.flatMap(p=>{const t=B.B.make(B.B.w,s,N,p);return costs.flatMap(k=>arms.map(a=>run(s,p,a,t,k)));}));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summarize(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
