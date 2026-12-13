"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072,seeds=Array.from({length:64},(_,i)=>162000+i),costs=[15,45],patterns=["stable","switch","null"],arms=["blind","adaptivePhys","localFixed","sharedResidual","sharedHormone","sharedConstant"],avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const s=fs.readFileSync(path.join(__dirname,"bai_life146_homeostasis.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),"85920f03d8e537a436f9c634f532b1ff335fef50");
const end=s.indexOf("\nfunction summarize(rows)");A.ok(end>0);
const B=new Function("require","__dirname",s.slice(0,end)+"\nreturn {run,B,ledger};")(require,__dirname);
function run(seed,signal,arm,tape,cost){
 if(["blind","adaptivePhys","localFixed"].includes(arm))return B.run(seed,signal,arm,tape,cost);
 const stock=[1,1,1],Q=new Map(),R=Array.from({length:3},()=>[0,0,0]),occupancy=[0,0,0];
 let energy=2700,loc=0,net=0,steps=0,food=0,moves=0,added=0,discard=0,live=1;
 const early={steps:0,moves:0,food:0,net:0};
 for(const {cue,draw,refill} of tape){
  steps++;for(let i=0;i<3;i++){added+=refill[i];const total=stock[i]+refill[i];discard+=Math.max(0,total-1);stock[i]=Math.min(1,total);}
  const k=[Number(stock[loc]>0),Number(cue[0]===cue[1]),(cue[0]-loc+3)%3,(cue[1]-loc+3)%3].join("/");
  const bin=energy<1500?0:energy<3500?1:2;occupancy[bin]++;
  if(!Q.has(k))Q.set(k,[0,0,0]);const q=Q.get(k),v=arm==="sharedResidual"?q.map((x,i)=>x+R[bin][i]):q,best=Math.max(...v),ties=v.filter(x=>x===best).length,eps=.15;
  const p=v.map(x=>eps/3+(x===best?(1-eps)/ties:0));
  const rel=draw<p[0]?0:draw<p[0]+p[1]?1:2,a=(loc+rel)%3;
  const r=Number(stock[a]>0),m=Number(a!==loc),delta=110*r-40-cost*m;
  const alpha=arm==="sharedHormone"?Math.max(.04,Math.min(.12,.04+.08*(1-energy/5000))):.08;
  const err=delta/100-v[rel];q[rel]+=alpha*err;if(arm==="sharedResidual")R[bin][rel]+=.02*err;
  stock[a]-=r;food+=r;moves+=m;net+=delta;energy=Math.min(5000,energy+delta);loc=a;
  if(steps<=128){early.steps++;early.moves+=m;early.food+=r;early.net+=delta;}
  if(energy<=0){live=0;break;}
 }
 return {seed,signal,arm,cap:1,cost,scheduled:tape.length,steps,food,moves,live,net,added,discard,residual:stock.reduce((a,b)=>a+b,0),energy,early,occupancy,updates:steps,visited:Q.size};
}
function summarize(rows){
 A.equal(rows.length,2304);const map=new Map(rows.map(r=>[[r.seed,r.cost,r.signal,r.arm].join("/"),r]));A.equal(map.size,rows.length);
 for(const r of rows){A.ok(seeds.includes(r.seed)&&costs.includes(r.cost)&&patterns.includes(r.signal)&&arms.includes(r.arm));A.equal(r.scheduled,N);B.ledger(r);if(r.occupancy){A.equal(r.occupancy.reduce((a,b)=>a+b,0),r.steps);A.equal(r.updates,r.steps);A.ok(r.visited<=18);}}
 const get=(s,k,p,a)=>map.get([s,k,p,a].join("/")),e=r=>r.net/100/N,l=r=>r.live;
 const gate=(name,a,b,m,lo)=>{const d=seeds.map(s=>m(get(s,45,"switch",a))-m(get(s,45,"switch",b))),mean=avg(d),h=1.998340542520741*Math.sqrt(d.reduce((s,v)=>s+(v-mean)**2,0)/63/64);return {name,mean,ci:[mean-h,mean+h],lo,pass:mean-h>lo}};
 const absolute=avg(seeds.map(s=>l(get(s,45,"null","sharedHormone"))));
 const gates=[gate("residual/phys energy","sharedResidual","adaptivePhys",e,0),gate("residual/blind energy","sharedResidual","blind",e,-.025),gate("residual/blind survival","sharedResidual","blind",l,-.05),gate("hormone/constant energy","sharedHormone","sharedConstant",e,0),gate("hormone/constant survival","sharedHormone","sharedConstant",l,-.05),{name:"null45 hormone absolute survival",mean:absolute,lo:.5,pass:absolute>=.5}];
 const means={};for(const p of patterns)for(const k of costs){means[p+"/"+k]={};for(const a of arms){const rr=seeds.map(s=>get(s,k,p,a));means[p+"/"+k][a]={energy:avg(rr.map(e)),survival:avg(rr.map(l)),deaths:rr.filter(r=>!r.live).length,food:avg(rr.map(r=>r.food/N)),moves:avg(rr.map(r=>r.moves/N)),early:Object.fromEntries(["steps","moves","food","net"].map(x=>[x,avg(rr.map(r=>r.early[x]))])),...(rr[0].occupancy?{occupancy:[0,1,2].map(i=>avg(rr.map(r=>r.occupancy[i]))),updates:avg(rr.map(r=>r.updates)),visited:avg(rr.map(r=>r.visited))}:{})};}}
 return {stage:147,trials:rows.length,scheduled:N*rows.length,steps:rows.reduce((s,r)=>s+r.steps,0),gates,passed:gates.every(g=>g.pass),means};
}
if(process.argv[2]==="test"){
 for(const p of patterns)for(const k of costs){const t=B.B.B.make(B.B.B.w,162900,1536,p);for(const a of arms){const r=run(162900,p,a,t,k);B.ledger(r);A.deepEqual(r,run(162900,p,a,t,k));if(a==="sharedConstant"){const {occupancy,updates,visited,...rest}=r;A.deepEqual({...rest,arm:"blind"},B.run(162900,p,"blind",t,k));}}}
 console.log("LIFE147 deterministic replay, sharedConstant exact blind equivalence and ledgers OK");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=seeds.flatMap(s=>patterns.flatMap(p=>{const t=B.B.B.make(B.B.B.w,s,N,p);return costs.flatMap(k=>arms.map(a=>run(s,p,a,t,k)));}));
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));const report=JSON.stringify(summarize(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
