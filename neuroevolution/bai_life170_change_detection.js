"use strict";
const A=require("node:assert/strict"),crypto=require("node:crypto"),fs=require("node:fs"),path=require("node:path");
function load(file,sha,expose){
 const s=fs.readFileSync(path.join(__dirname,file),"utf8");
 A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),sha);
 const end=s.indexOf("\nif(process.argv[2]");A.ok(end>0);
 return new Function("require","__dirname",s.slice(0,end)+"\nreturn "+expose+";")(require,__dirname);
}
const B=load("bai_life167_maturation_shift.js","b4f1d0792f4776b157f02282408d710f3645b9f7","{tape,execute,known,learner,regimes,list,avg,ci,N,cut}");
const F=load("bai_life169_confidence.js","1a6622f90dd74651454afd54101c3f049d32b981","{simulate,moments,confidence,scoreGate,arms}");
const {tape,execute,known,learner,regimes,list,avg,ci,N,cut}=B;
const arms=["model","confidenceModel","safe","ewma","detector","regimeOracle","hindsight"],windows={pre:[128,256],early:[256,384],late:[384,512]};
function detector(){
 let p=.5,e=0;
 return {read:()=>({p,e,estimate:e>0?.75:e<0?.25:.5}),observe(y){A.ok(y===0||y===1);p=.8*p+.2*y;e=Math.min(4,Math.max(-4,e+2*y-1));}};
}
const counts=()=>Object.fromEntries(arms.map(a=>[a,0]));
const bucket=()=>({n:0,net:counts(),invested:counts(),losses:counts(),missed:counts(),regret:counts()});
function add(z,rr,c){
 z.n++;const edge=rr[1]-rr[0],best=Math.max(...rr);
 for(const a of arms){const take=c[a];A.ok(take===0||take===1);z.net[a]+=rr[take];z.invested[a]+=take;z.losses[a]+=take*Math.max(0,-edge);z.missed[a]+=(1-take)*Math.max(0,edge);z.regret[a]+=best-rr[take];}
}
function check(z){for(const a of arms){A.equal(z.regret[a],z.losses[a]+z.missed[a]);A.ok(z.invested[a]<=z.n&&z.invested[a]>=0);}}
function simulate(seed,k,trace=false){
 const model=learner(false),m=F.moments(),cm=F.confidence(),D=detector(),events=[];
 const out={seed,regime:k,postFeedback:0,observedInvestment:0,informativeProbes:0,pairedScheduleChecks:0,
  firstProbe:null,firstCorrectDecision:null,firstCorrectAfterFeedback:null,alreadyCorrect:false,switches:0,stationaryWrong:0,stationaryUnresolved:0,stationaryN:0,
  windows:Object.fromEntries(Object.keys(windows).map(w=>[w,bucket()])),latency:{before:bucket(),after:bucket()}};
 const digest=crypto.createHash("sha256");
 for(let t=0;t<N;t++){
  const o=tape(seed,t),prob=regimes[k][+(t>=cut)],profile=o.p<prob?"short":"long",informative=o.delay>=3&&o.delay<=5;
  const pair=[0,1].map(a=>execute(o,profile,a));
  A.ok(pair.every((e,a)=>e.net-e.crop===known(o,a)&&2700+e.min-a*o.price>0));out.pairedScheduleChecks+=2;
  if(informative)A.equal(pair[1].crop,profile==="short"?260:0);
  const rr=pair.map((e,a)=>e.net-a*o.price),ms=model.score(o,t),edge=ms[1]-ms[0],base=known(o,1)-known(o,0)-o.price;
  const {eff}=m.threshold(o.delay,t),[bias,v]=cm.read(o.delay),d=D.read(),sign=Math.sign(d.e),target=prob>.5?1:-1;
  const c={model:+(edge>0),confidenceModel:F.scoreGate(edge+bias,eff>=2?1.28*v/Math.sqrt(eff):null),safe:0,
   ewma:+((informative?base+260*d.p:edge)>0),detector:+((informative?base+260*d.estimate:edge)>0),
   regimeOracle:+((informative?base+260*prob:edge)>0),hindsight:+(rr[1]>rr[0])};
  if(t===cut)out.alreadyCorrect=sign===target;
  if(t>=cut&&out.firstCorrectDecision===null&&sign===target)out.firstCorrectDecision=t;
  if((k==="fast"||k==="slow")&&t>=128){out.stationaryN++;out.stationaryWrong+=+(sign===-target);out.stationaryUnresolved+=+(sign===0);}
  if(informative){
   for(const [w,[l,r]] of Object.entries(windows))if(t>=l&&t<r)add(out.windows[w],rr,c);
   if(t>=cut&&t<384)add(out.latency[out.firstProbe===null?"before":"after"],rr,c);
  }
  const obs=pair[o.probe];
  const row=[t,o.delay,o.loc,o.cost,o.price,o.probe,profile,pair,rr,edge,d,arms.map(a=>c[a])];
  digest.update(JSON.stringify(row)+"\n");if(trace)events.push(row);
  model.learn(o,t,o.probe,obs);
  if(o.probe===1){
   out.observedInvestment++;cm.observe(o.delay,obs.crop-(edge-base));m.observe(o.delay,t,obs.crop);
   if(informative){
    out.informativeProbes++;if(t>=cut&&out.firstProbe===null)out.firstProbe=t;
    D.observe(+(obs.crop>0));const after=Math.sign(D.read().e);
    out.switches+=+(sign!==after);
    if(t>=cut&&out.firstCorrectAfterFeedback===null&&after===target)out.firstCorrectAfterFeedback=t;
   }
  }
  out.postFeedback++;
 }
 for(const z of [...Object.values(out.windows),...Object.values(out.latency)])check(z);
 A.equal(out.latency.before.n+out.latency.after.n,out.windows.early.n);
 return {...out,traceHash:digest.digest("hex"),...(trace?{events}:{})};
}
function summary(rows){
 A.equal(rows.length,256);A.equal(new Set(rows.map(r=>r.seed+"/"+r.regime)).size,256);
 const groups={};
 for(const [name,ks] of Object.entries({fastSlow:["fastSlow"],slowFast:["slowFast"],fast:["fast"],slow:["slow"],shift:["fastSlow","slowFast"],stationary:["fast","slow"]})){
  const rs=rows.filter(r=>ks.includes(r.regime)),ids=[...new Set(rs.map(r=>r.seed))];A.equal(ids.length,64);groups[name]={};
  for(const w of Object.keys(windows)){
   const grouped=ids.map(seed=>rs.filter(r=>r.seed===seed).map(r=>r.windows[w])),ns=grouped.map(xs=>xs.reduce((s,x)=>s+x.n,0));A.ok(ns.every(n=>n>0));
   const metrics=grouped.map((xs,i)=>Object.fromEntries(arms.map(a=>[a,xs.reduce((s,x)=>s+x.net[a],0)/ns[i]])));
   const diff=(a,b)=>ci(metrics.map(m=>m[a]-m[b])),zs=rs.map(r=>r.windows[w]);
   groups[name][w]={offers:ns.reduce((s,n)=>s+n,0),mean:Object.fromEntries(arms.map(a=>[a,avg(metrics.map(m=>m[a]))])),
    totals:Object.fromEntries(["invested","losses","missed","regret"].map(f=>[f,Object.fromEntries(arms.map(a=>[a,zs.reduce((s,z)=>s+z[f][a],0)]))])),
    detectorVsModel:diff("detector","model"),detectorVsConfidence:diff("detector","confidenceModel"),detectorVsEWMA:diff("detector","ewma"),oracleVsSafe:diff("regimeOracle","safe")};
  }
  const found=field=>rs.filter(r=>r[field]!==null),latency=Object.fromEntries(["before","after"].map(k=>[k,{offers:rs.reduce((s,r)=>s+r.latency[k].n,0),regret:Object.fromEntries(arms.map(a=>[a,rs.reduce((s,r)=>s+r.latency[k].regret[a],0)]))}]));
  groups[name].diagnostic={worlds:rs.length,alreadyCorrect:rs.filter(r=>r.alreadyCorrect).length,firstProbe:found("firstProbe").length,meanProbeLatency:avg(found("firstProbe").map(r=>r.firstProbe-cut)),
   firstCorrectDecision:found("firstCorrectDecision").length,meanCorrectDecisionLatency:avg(found("firstCorrectDecision").map(r=>r.firstCorrectDecision-cut)),
   firstCorrectAfterFeedback:found("firstCorrectAfterFeedback").length,meanCorrectAfterFeedbackLatency:avg(found("firstCorrectAfterFeedback").map(r=>r.firstCorrectAfterFeedback-cut)),
   switches:rs.reduce((s,r)=>s+r.switches,0),stationaryN:rs.reduce((s,r)=>s+r.stationaryN,0),stationaryWrong:rs.reduce((s,r)=>s+r.stationaryWrong,0),stationaryUnresolved:rs.reduce((s,r)=>s+r.stationaryUnresolved,0),latency};
 }
 const d=groups.fastSlow.early,u=groups.slowFast.early,c=groups.shift.early;
 const gates={slowdown:d.detectorVsModel.lo>0,acceleration:u.detectorVsModel.lo>0,confidence:c.detectorVsConfidence.lo>0,ewmaNI:c.detectorVsEWMA.lo>-1,stationaryNI:groups.stationary.early.detectorVsModel.lo>-1,oracleHeadroom:c.oracleVsSafe.lo>0,
  accounting:rows.every(r=>r.postFeedback===N&&r.pairedScheduleChecks===2*N&&r.informativeProbes<=r.observedInvestment&&r.observedInvestment<=N&&Object.values(r.windows).every(z=>arms.every(a=>z.regret[a]===z.losses[a]+z.missed[a])))};
 return {stage:170,worlds:rows.length,offers:rows.length*N,feedback:rows.length*N,gates,passed:Object.values(gates).every(Boolean),promotion:false,groups};
}
if(process.argv[2]==="test"){
 const d=detector();A.deepEqual(d.read(),{p:.5,e:0,estimate:.5});d.observe(1);A.equal(d.read().e,1);A.equal(d.read().estimate,.75);for(let i=0;i<10;i++)d.observe(0);A.equal(d.read().e,-4);A.equal(d.read().estimate,.25);
 for(const seed of [193900,193901])for(const k of Object.keys(regimes)){
  const x=simulate(seed,k,true),f=F.simulate(seed,k,true);A.deepEqual(x,simulate(seed,k,true));
  for(let i=0;i<N;i++){const a=x.events[i],b=f.events[i];A.equal(a[11][arms.indexOf("model")],b[13][F.arms.indexOf("model")]);A.equal(a[11][arms.indexOf("confidenceModel")],b[13][F.arms.indexOf("confidenceModel")]);}
  const stationary=k==="fastSlow"?"fast":k==="slowFast"?"slow":k;A.deepEqual(x.events.slice(0,cut),simulate(seed,stationary,true).events.slice(0,cut));
 }
 const fake=list(193000,64).flatMap(seed=>Object.keys(regimes).map(k=>({...simulate(193900,k),seed})));A.equal(summary(fake).offers,256*N);
 console.log("LIFE170 pass: detector fixture, exact LIFE169 decision parity, concealed shift, deterministic replay, regret accounting and summary");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=list(193000,64).flatMap(seed=>Object.keys(regimes).map(k=>simulate(seed,k)));fs.mkdirSync(out,{recursive:true});
 fs.writeFileSync(path.join(out,"world-ledgers.json"),JSON.stringify(rows));const report=JSON.stringify(summary(rows));fs.writeFileSync(path.join(out,"summary.json"),report);console.log(report);
}else throw Error("test | run OUT");
