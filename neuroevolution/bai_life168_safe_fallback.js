"use strict";
const A=require("node:assert/strict"),crypto=require("node:crypto"),fs=require("node:fs"),path=require("node:path");
const src=fs.readFileSync(path.join(__dirname,"bai_life167_maturation_shift.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"b4f1d0792f4776b157f02282408d710f3645b9f7");
const {tape,execute,known,learner,regimes,list,avg,ci,N,cut,decay}=new Function("require","__dirname",src.slice(0,src.indexOf("\nif(process.argv[2]"))+"\nreturn {tape,execute,known,learner,regimes,list,avg,ci,N,cut,decay};")(require,__dirname);
const arms=["model","direct","fixedModel","fixedDirect","guardModel","guardDirect","safe","oracle"];
const windows={pre:[128,256],early:[256,384],late:[384,512]};
function moments(){
 const x=new Map();
 function read(d,t){
  const a=x.get(d);if(!a)return [0,0,0,0];
  const w=decay**(t-a[4]);return [a[0]*w,a[1]*w*w,a[2]*w,a[3]*w];
 }
 return {observe(d,t,y){const [w,w2,z,z2]=read(d,t);x.set(d,[w+1,w2+1,z+y,z2+y*y,t]);},
  threshold(d,t){const [w,w2,z,z2]=read(d,t),eff=w2?w*w/w2:0;if(eff<2)return {hurdle:null,eff};
   const v=Math.max(900,z2/w-(z/w)**2);
   return {hurdle:1.28*Math.sqrt(v/eff),eff};}};
}
function scoreGate(edge,h){return h!==null&&edge>h?1:0;}
function simulate(seed,k,trace=false){
 const model=learner(false),direct=learner(true),m=moments();
 const ledger={seed,regime:k,postFeedback:0,observedInvestment:0,pairedScheduleChecks:0,
  windows:Object.fromEntries(Object.keys(windows).map(w=>[w,{n:0,net:Object.fromEntries(arms.map(a=>[a,0])),
   invested:Object.fromEntries(arms.map(a=>[a,0])),suppressedModel:0,suppressedDirect:0,shiftSamples:0}]))};
 const h=crypto.createHash("sha256"),events=[];
 for(let t=0;t<N;t++){
  const o=tape(seed,t),profile=o.p<regimes[k][+(t>=cut)]?"short":"long";
  const pair=[0,1].map(a=>execute(o,profile,a));
  A.ok(pair.every((e,a)=>e.net-e.crop===known(o,a)&&2700+e.min-a*o.price>0));ledger.pairedScheduleChecks+=2;
  const rr=pair.map((e,a)=>e.net-a*o.price),ms=model.score(o,t),ds=direct.score(o,t);
  const a=ms[1]-ms[0],b=ds[1]-ds[0],{hurdle,eff}=m.threshold(o.delay,t);
  const c={model:scoreGate(a,0),direct:scoreGate(b,0),fixedModel:scoreGate(a,20),fixedDirect:scoreGate(b,20),
   guardModel:scoreGate(a,hurdle),guardDirect:scoreGate(b,hurdle),safe:0,oracle:+(rr[1]>rr[0])};
  A.ok(c.guardModel<=c.model&&c.guardDirect<=c.direct&&c.fixedModel<=c.model&&c.fixedDirect<=c.direct);
  for(const [w,[l,r]] of Object.entries(windows))if(t>=l&&t<r&&o.delay>=3&&o.delay<=5){
   const z=ledger.windows[w];z.n++;z.suppressedModel+=c.model-c.guardModel;z.suppressedDirect+=c.direct-c.guardDirect;z.shiftSamples+=profile==="short";
   for(const k of arms){z.net[k]+=rr[c[k]];z.invested[k]+=c[k];}
  }
  const obs=pair[o.probe];
  const row=[t,o.delay,o.loc,o.cost,o.price,o.probe,profile,pair,rr,a,b,hurdle,eff,arms.map(k=>c[k])];
  h.update(JSON.stringify(row)+"\n");if(trace)events.push(row);
  model.learn(o,t,o.probe,obs);direct.learn(o,t,o.probe,obs);
  if(o.probe===1){m.observe(o.delay,t,obs.crop);ledger.observedInvestment++;}
  ledger.postFeedback++;
 }
 return {...ledger,traceHash:h.digest("hex"),...(trace?{events}:{})};
}
function summary(rows){
 A.equal(rows.length,256);A.equal(new Set(rows.map(r=>r.seed+"/"+r.regime)).size,256);
 const groups={};
 for(const [g,ks] of Object.entries({fastSlow:["fastSlow"],slowFast:["slowFast"],fast:["fast"],slow:["slow"],shift:["fastSlow","slowFast"],stationary:["fast","slow"]})){
  const rs=rows.filter(r=>ks.includes(r.regime)),ids=[...new Set(rs.map(r=>r.seed))];A.equal(ids.length,64);
  groups[g]={};
  for(const w of Object.keys(windows)){
   const vals=ids.map(seed=>rs.filter(r=>r.seed===seed).map(r=>r.windows[w])),ns=vals.map(xs=>xs.reduce((s,x)=>s+x.n,0));A.ok(ns.every(n=>n>0));
   const metrics=vals.map((xs,i)=>Object.fromEntries(arms.map(a=>[a,xs.reduce((s,x)=>s+x.net[a],0)/ns[i]])));
   const diff=(a,b)=>ci(metrics.map(m=>m[a]-m[b])),rsw=rs.map(r=>r.windows[w]);
   groups[g][w]={offers:ns.reduce((s,n)=>s+n,0),mean:Object.fromEntries(arms.map(a=>[a,avg(metrics.map(m=>m[a]))])),
    invested:Object.fromEntries(arms.map(a=>[a,rsw.reduce((s,x)=>s+x.invested[a],0)])),
    guardVsSafe:diff("guardModel","safe"),guardVsModel:diff("guardModel","model"),
    guardVsDirectGuard:diff("guardModel","guardDirect"),guardVsFixed:diff("guardModel","fixedModel"),
    fixedVsSafe:diff("fixedModel","safe"),modelVsSafe:diff("model","safe")};
  }
 }
 const d=groups.fastSlow.early,u=groups.slowFast.early,c=groups.shift.early;
 const gates={slowdownVsSafe:d.guardVsSafe.lo>-1,slowdownBenefit:d.guardVsModel.lo>1,
  accelerationNI:u.guardVsModel.lo>-1,matchedDirectNI:c.guardVsDirectGuard.lo>-2,fixedGuardNI:c.guardVsFixed.lo>-1,
  accounting:rows.every(r=>r.postFeedback===N&&r.pairedScheduleChecks===2*N&&r.observedInvestment<=N&&
   Object.values(r.windows).every(x=>x.invested.model-x.invested.guardModel===x.suppressedModel&&x.invested.direct-x.invested.guardDirect===x.suppressedDirect))};
 return {stage:168,worlds:rows.length,offers:rows.length*N,feedback:rows.length*N,gates,passed:Object.values(gates).every(Boolean),promotion:false,groups};
}
if(process.argv[2]==="test"){
 const x=simulate(190000,"fastSlow",true),y=simulate(190000,"fast",true);
 A.deepEqual(x,simulate(190000,"fastSlow",true));A.deepEqual(x.events.slice(0,cut),y.events.slice(0,cut));
 A.ok(x.events.every((r,i)=>r[0]===i&&r[13].length===arms.length));
 const m=moments();A.equal(m.threshold(4,0).hurdle,null);
 m.observe(4,0,260);m.observe(4,0,0);A.equal(m.threshold(4,0).eff,2);A.ok(m.threshold(4,0).hurdle>100);
 A.equal(m.threshold(5,0).hurdle,null);A.equal(scoreGate(100,null),0);A.equal(scoreGate(20,20),0);
 console.log("LIFE168 pass: shared pre-feedback decisions, conservative guard, paired tape, replay and ledgers");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=list(189000,64).flatMap(seed=>Object.keys(regimes).map(k=>simulate(seed,k)));
 fs.mkdirSync(out,{recursive:true});
 fs.writeFileSync(path.join(out,"world-ledgers.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summary(rows)));
}else throw Error("test | run OUT");
