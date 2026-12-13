"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072,seeds=Array.from({length:32},(_,i)=>153000+i),caps=[1,4],costs=[15,45],signals=["positive","null"],arms=["adaptive","uniform","failure2","costAdaptive","costUniform","stay"];
const clip=(x,l,h)=>Math.max(l,Math.min(x,h)),avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
function policy(arm,cost){
 let z=0,k=0,fails=0;
 return {select({cue,loc},draw){
 const adapt=arm==="adaptive"||arm==="costAdaptive",aware=arm==="costAdaptive"||arm==="costUniform";
 const w=adapt?clip(.5+z/.65,.05,.95):.5;
 const cp=[0,0,0],sp=[0,0,0];cp[cue[0]]+=w;cp[cue[1]]+=1-w;sp[loc]=1;
 const m=aware?clip(.5+k/.65,.05,.95):arm==="stay"?0:1;
 const p=cp.map((x,i)=>.05+.85*(m*x+(1-m)*sp[i]));
 if(arm==="failure2"){p.fill(.05);p[(loc+Number(fails>=2))%3]+=.85;}
 const action=draw<p[0]?0:draw<p[0]+p[1]?1:2;
 return {action,q:p[action],diff:cp[action]-sp[action]};
 },feedback(cue,a,r,q,moved,diff){
 if(arm==="adaptive"||arm==="costAdaptive")z=clip(.94*z+.06*(r-.35)*(Number(a===cue[0])-Number(a===cue[1]))/q,-1,1);
 if(arm==="costAdaptive"||arm==="costUniform")k=clip(.94*k+.06*((110*r-40-cost*Number(moved))/100-.1)*diff/q,-1,1);
 if(moved)fails=0;fails=r?0:fails+1;
 }};
}
function world(){
 let s=fs.readFileSync(path.join(__dirname,"bai_life135_stock_bridge.js"),"utf8");
 A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),"2e5e6ab828f5065cc8141c162d934b7ea0a2cc88");
 const a='(signal==="null"?.30:i===cue[active]?.78:.15)';A.equal(s.split(a).length,2);s=s.replace(a,'(.85*'+a+')');
 return new Function("require",s.slice(0,s.indexOf("if(require.main===module)"))+"\n;return world;")(require);
}
function run(seed,signal,arm,tape,cap,cost){
 const stock=Array(3).fill(Math.min(2,cap)),P=policy(arm,cost);
 let net=0,energy=2700,steps=0,food=0,moves=0,loc=0,added=0,discard=0,live=1;
 for(const {cue,draw,refill} of tape){
 steps++;for(let i=0;i<3;i++){added+=refill[i];const total=stock[i]+refill[i];discard+=Math.max(0,total-cap);stock[i]=Math.min(cap,total);}
 const {action,q,diff}=P.select({cue,loc},draw),moved=action!==loc;
 const reward=Number(stock[action]>0);stock[action]-=reward;food+=reward;moves+=Number(moved);
 const delta=110*reward-40-cost*Number(moved);net+=delta;energy=Math.min(5000,energy+delta);loc=action;
 P.feedback(cue,action,reward,q,moved,diff);if(energy<=0){live=0;break;}
 }
 const residual=stock.reduce((a,b)=>a+b,0);A.equal(3*Math.min(2,cap)+added,discard+food+residual);A.equal(net,110*food-40*steps-cost*moves);
 return {seed,signal,arm,cap,cost,scheduled:tape.length,steps,food,moves,live,net,added,discard,residual,energy};
}
function summarize(rows){
 A.equal(rows.length,1536);const map=new Map(rows.map(r=>[[r.seed,r.cap,r.cost,r.signal,r.arm].join("/"),r]));A.equal(map.size,1536);
 const f=r=>r.food/N,e=r=>r.net/100/N,l=r=>r.live;
 const delta=(seed,signal,b,metric)=>metric(map.get([seed,1,45,signal,"costAdaptive"].join("/")))-metric(map.get([seed,1,45,signal,b].join("/")));
 const gate=(name,fn,lo)=>{const d=seeds.map(fn),mean=avg(d),h=2.0395134463964077*Math.sqrt(d.reduce((s,v)=>s+(v-mean)**2,0)/31/32);return {name,mean,ci:[mean-h,mean+h],lo,pass:mean-h>lo}};
 const controls=["adaptive","costUniform","failure2"];
 const gates=[...controls.map(a=>gate("energy/"+a,s=>delta(s,"positive",a,e),0)),...controls.map(a=>gate("survival/"+a,s=>delta(s,"positive",a,l),-.05)),gate("null energy",s=>delta(s,"null","costUniform",e),-.025)];
 const means={};for(const c of caps)for(const k of costs)for(const s of signals){means[c+"/"+k+"/"+s]={};for(const a of arms){const rr=seeds.map(seed=>map.get([seed,c,k,s,a].join("/")));means[c+"/"+k+"/"+s][a]={food:avg(rr.map(f)),survival:avg(rr.map(l)),energy:avg(rr.map(e)),moves:avg(rr.map(r=>r.moves/N))};}}
 return {stage:138,trials:rows.length,scheduled:rows.length*N,steps:rows.reduce((s,r)=>s+r.steps,0),gates,passed:gates.every(g=>g.pass),means};
}
function test(){const w=world(),t=w(153900,128,"positive");A.deepEqual(t,w(153900,128,"positive"));for(const c of caps)for(const k of costs)for(const a of arms){const r=run(153900,"positive",a,t,c,k);A.deepEqual(r,run(153900,"positive",a,t,c,k));}console.log("LIFE138 deterministic replay and ledger OK");}
function main(out){const w=world(),rows=[];for(const seed of seeds)for(const signal of signals){const t=w(seed,N,signal);for(const cap of caps)for(const cost of costs)for(const arm of arms)rows.push(run(seed,signal,arm,t,cap,cost));}const s=summarize(rows);fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(s,null,2));console.log(JSON.stringify(s));}
if(require.main===module){if(process.argv[2]==="test")test();else if(process.argv[2]==="run"&&process.argv[3])main(process.argv[3]);else throw Error("test|run OUT");}
