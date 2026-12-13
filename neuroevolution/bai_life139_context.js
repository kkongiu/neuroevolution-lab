"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072,seeds=Array.from({length:32},(_,i)=>154000+i),caps=[1,4],costs=[15,45],signals=["positive","null"],arms=["adaptive","costAdaptive","failure2","contextual","contextualUniform","pooled","pooledUniform"];
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
function build(){
 let s=fs.readFileSync(path.join(__dirname,"bai_life138_cost.js"),"utf8");
 A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),"8e11e00034e45a9800ec1f80da26096c9d604aa2");
 const once=(a,b)=>{A.equal(s.split(a).length,2,a);s=s.replace(a,()=>b);};
 once("let z=0,k=0,fails=0;","let z=0,k=0,fails=0,previous=0,ctx=0;const scores=[0,0,0,0],extra=['contextual','contextualUniform','pooled','pooledUniform'].includes(arm),contextual=arm==='contextual'||arm==='contextualUniform';");
 once('const adapt=arm==="adaptive"||arm==="costAdaptive",aware=arm==="costAdaptive"||arm==="costUniform";','ctx=contextual?2*Number(cue[0]===cue[1])+previous:0;const adapt=arm==="adaptive"||arm==="costAdaptive"||arm==="contextual"||arm==="pooled",aware=extra||arm==="costAdaptive"||arm==="costUniform";');
 once("clip(.5+k/.65,.05,.95)","clip(.5+(extra?scores[ctx]:k)/.65,.05,.95)");
 once('if(arm==="adaptive"||arm==="costAdaptive")z=', 'if(arm==="adaptive"||arm==="costAdaptive"||arm==="contextual"||arm==="pooled")z=');
 once("if(moved)fails=0;fails=r?0:fails+1;","if(extra)scores[ctx]=clip(.94*scores[ctx]+.06*((110*r-40-cost*Number(moved))/100-.1)*diff/q,-1,1);previous=r;if(moved)fails=0;fails=r?0:fails+1;");
 const end=s.indexOf("function summarize(rows)");A.ok(end>0);
 return new Function("require","__dirname",s.slice(0,end)+"\n;return {world,run,policy};")(require,__dirname);
}
function summarize(rows){
 A.equal(rows.length,1792);const map=new Map(rows.map(r=>[[r.seed,r.cap,r.cost,r.signal,r.arm].join("/"),r]));A.equal(map.size,1792);
 for(const r of rows){A.ok(seeds.includes(r.seed)&&caps.includes(r.cap)&&costs.includes(r.cost)&&signals.includes(r.signal)&&arms.includes(r.arm));A.equal(r.scheduled,N);A.equal(r.net,110*r.food-40*r.steps-r.cost*r.moves);A.equal(3*Math.min(2,r.cap)+r.added,r.discard+r.food+r.residual);A.equal(r.live,Number(r.energy>0));if(r.live)A.equal(r.steps,N);}
 const f=r=>r.food/N,e=r=>r.net/100/N,l=r=>r.live;
 const delta=(seed,c,k,s,b,m)=>m(map.get([seed,c,k,s,"contextual"].join("/")))-m(map.get([seed,c,k,s,b].join("/")));
 const pooled=(seed,s,b)=>avg(caps.flatMap(c=>costs.map(k=>delta(seed,c,k,s,b,e))));
 const gate=(name,fn,lo)=>{const d=seeds.map(fn),mean=avg(d),h=2.0395134463964077*Math.sqrt(d.reduce((s,v)=>s+(v-mean)**2,0)/31/32);return {name,mean,ci:[mean-h,mean+h],lo,pass:mean-h>lo}};
 const gates=[gate("positive energy/pooled",s=>pooled(s,"positive","pooled"),0),gate("positive energy/contextualUniform",s=>pooled(s,"positive","contextualUniform"),0),gate("cap1 survival/adaptive",s=>delta(s,1,45,"positive","adaptive",l),-.05),gate("cap1 energy/adaptive",s=>delta(s,1,45,"positive","adaptive",e),-.025),gate("cap4 energy/failure2",s=>delta(s,4,45,"positive","failure2",e),-.025),gate("null energy/pooled",s=>pooled(s,"null","pooled"),-.025)];
 const means={};for(const c of caps)for(const k of costs)for(const s of signals){means[c+"/"+k+"/"+s]={};for(const a of arms){const rr=seeds.map(seed=>map.get([seed,c,k,s,a].join("/")));means[c+"/"+k+"/"+s][a]={food:avg(rr.map(f)),survival:avg(rr.map(l)),energy:avg(rr.map(e)),moves:avg(rr.map(r=>r.moves/N)),deaths:rr.filter(r=>!r.live).length};}}
 return {stage:139,trials:rows.length,scheduled:rows.length*N,steps:rows.reduce((s,r)=>s+r.steps,0),gates,passed:gates.every(g=>g.pass),means};
}
function test(){
 const b=build(),w=b.world(),t=w(154900,128,"positive");
 for(const c of caps)for(const k of costs)for(const a of arms){const r=b.run(154900,"positive",a,t,c,k);A.deepEqual(r,b.run(154900,"positive",a,t,c,k));}
 let s=fs.readFileSync(path.join(__dirname,"bai_life138_cost.js"),"utf8");const original=new Function("require","__dirname",s.slice(0,s.indexOf("function summarize(rows)"))+"\n;return {run};")(require,__dirname);
 for(const c of caps)for(const k of costs)for(const a of ["adaptive","costAdaptive","failure2"])A.deepEqual(b.run(154900,"positive",a,t,c,k),original.run(154900,"positive",a,t,c,k));
 console.log("LIFE139 deterministic replay, ledger and 12 exact reference fixtures OK");
}
function main(out){const b=build(),w=b.world(),rows=[];for(const seed of seeds)for(const signal of signals){const t=w(seed,N,signal);for(const cap of caps)for(const cost of costs)for(const arm of arms)rows.push(b.run(seed,signal,arm,t,cap,cost));}const s=summarize(rows);fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(s,null,2));console.log(JSON.stringify(s));}
if(require.main===module){if(process.argv[2]==="test")test();else if(process.argv[2]==="run"&&process.argv[3])main(process.argv[3]);else throw Error("test|run OUT");}
