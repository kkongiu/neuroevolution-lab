"use strict";
const fs=require("node:fs"),path=require("node:path"),A=require("node:assert/strict"),crypto=require("node:crypto");
const N=3072,seeds=Array.from({length:32},(_,i)=>155000+i),caps=[1,4],costs=[15,45],signals=["positive","null"],arms=["contextual","failure2","TD0","TD8","TD8NoHistory"];
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
function base(){
 const s=fs.readFileSync(path.join(__dirname,"bai_life139_context.js"),"utf8");
 A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),"5fdbcb77c08cc74f5f4107f5df4c70f719094447");
 return new Function("require","__dirname",s.slice(0,s.indexOf("\nfunction summarize(rows)"))+"\n;return build();")(require,__dirname);
}
function learner(arm){
 const gamma=arm==="TD0"?0:.8,Q=Array.from({length:16},()=>[0,0,0]);let last=null,previous=0;
 function update(next){if(!last)return;const {s,a,r}=last;Q[s][a]+=.08*(r+gamma*(next===null?0:Math.max(...Q[next]))-Q[s][a]);last=null;}
 return {select(cue,loc,draw){
 const mask=Number(cue[0]===cue[1])+2*Number(cue[0]===loc)+4*Number(cue[1]===loc);
 const s=2*mask+(arm==="TD8NoHistory"?0:previous);update(s);
 const best=Math.max(...Q[s]),ties=Q[s].map((v,i)=>v===best?i:-1).filter(i=>i>=0);
 const p=[.05,.05,.05];for(const i of ties)p[i]+=.85/ties.length;
 const a=draw<p[0]?0:draw<p[0]+p[1]?1:2;
 return {s,a,action:(loc+a)%3};
 },feedback(s,a,r,net,terminal){previous=r;last={s,a,r:net};if(terminal)update(null);},Q};
}
function run(b,seed,signal,arm,tape,cap,cost){
 if(arm==="contextual"||arm==="failure2")return b.run(seed,signal,arm,tape,cap,cost);
 const P=learner(arm),stock=Array(3).fill(Math.min(2,cap));let net=0,energy=2700,steps=0,food=0,moves=0,loc=0,added=0,discard=0,live=1;
 for(const {cue,draw,refill} of tape){
 steps++;for(let i=0;i<3;i++){added+=refill[i];const total=stock[i]+refill[i];discard+=Math.max(0,total-cap);stock[i]=Math.min(cap,total);}
 const {s,a,action}=P.select(cue,loc,draw),moved=action!==loc,r=Number(stock[action]>0);stock[action]-=r;food+=r;moves+=Number(moved);
 const delta=110*r-40-cost*Number(moved);net+=delta;energy=Math.min(5000,energy+delta);loc=action;live=Number(energy>0);
 P.feedback(s,a,r,delta/100,!live||steps===tape.length);if(!live)break;
 }
 const residual=stock.reduce((a,b)=>a+b,0);A.equal(3*Math.min(2,cap)+added,discard+food+residual);A.equal(net,110*food-40*steps-cost*moves);
 return {seed,signal,arm,cap,cost,scheduled:tape.length,steps,food,moves,live,net,added,discard,residual,energy};
}
function summarize(rows){
 A.equal(rows.length,1280);const map=new Map(rows.map(r=>[[r.seed,r.cap,r.cost,r.signal,r.arm].join("/"),r]));A.equal(map.size,1280);
 for(const r of rows){A.ok(seeds.includes(r.seed)&&caps.includes(r.cap)&&costs.includes(r.cost)&&signals.includes(r.signal)&&arms.includes(r.arm));A.equal(r.scheduled,N);A.equal(r.net,110*r.food-40*r.steps-r.cost*r.moves);A.equal(3*Math.min(2,r.cap)+r.added,r.discard+r.food+r.residual);A.equal(r.live,Number(r.energy>0));if(r.live)A.equal(r.steps,N);}
 const f=r=>r.food/N,e=r=>r.net/100/N,l=r=>r.live;
 const delta=(seed,c,k,s,b,m)=>m(map.get([seed,c,k,s,"TD8"].join("/")))-m(map.get([seed,c,k,s,b].join("/")));
 const pooled=(seed,s,b)=>avg(caps.flatMap(c=>costs.map(k=>delta(seed,c,k,s,b,e))));
 const gate=(name,fn,lo)=>{const d=seeds.map(fn),mean=avg(d),h=2.0395134463964077*Math.sqrt(d.reduce((s,v)=>s+(v-mean)**2,0)/31/32);return {name,mean,ci:[mean-h,mean+h],lo,pass:mean-h>lo}};
 const gates=[gate("positive energy/TD0",s=>pooled(s,"positive","TD0"),0),gate("positive energy/TD8NoHistory",s=>pooled(s,"positive","TD8NoHistory"),0),gate("positive energy/contextual",s=>pooled(s,"positive","contextual"),-.025),gate("cap1 survival/contextual",s=>delta(s,1,45,"positive","contextual",l),-.05),gate("cap4 energy/failure2",s=>delta(s,4,45,"positive","failure2",e),-.025),gate("null energy/TD0",s=>pooled(s,"null","TD0"),-.025)];
 const means={};for(const c of caps)for(const k of costs)for(const s of signals){means[c+"/"+k+"/"+s]={};for(const a of arms){const rr=seeds.map(seed=>map.get([seed,c,k,s,a].join("/")));means[c+"/"+k+"/"+s][a]={food:avg(rr.map(f)),survival:avg(rr.map(l)),energy:avg(rr.map(e)),moves:avg(rr.map(r=>r.moves/N)),deaths:rr.filter(r=>!r.live).length};}}
 return {stage:140,trials:rows.length,scheduled:rows.length*N,steps:rows.reduce((s,r)=>s+r.steps,0),gates,passed:gates.every(g=>g.pass),means};
}
function test(){
 const p=learner("TD8"),a=p.select([0,0],0,0);p.feedback(a.s,a.a,1,.7,true);A.ok(Math.abs(p.Q[a.s][a.a]-.056)<1e-12);
 const b=base(),w=b.world(),t=w(155900,128,"positive");for(const c of caps)for(const k of costs)for(const a of arms){const r=run(b,155900,"positive",a,t,c,k);A.deepEqual(r,run(b,155900,"positive",a,t,c,k));}
 console.log("LIFE140 terminal update, deterministic replay and ledger OK");
}
function main(out){const b=base(),w=b.world(),rows=[];for(const seed of seeds)for(const signal of signals){const t=w(seed,N,signal);for(const cap of caps)for(const cost of costs)for(const arm of arms)rows.push(run(b,seed,signal,arm,t,cap,cost));}const s=summarize(rows);fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(s,null,2));console.log(JSON.stringify(s));}
if(require.main===module){if(process.argv[2]==="test")test();else if(process.argv[2]==="run"&&process.argv[3])main(process.argv[3]);else throw Error("test|run OUT");}
