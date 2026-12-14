"use strict";
const A=require("node:assert/strict"),crypto=require("node:crypto"),fs=require("node:fs"),path=require("node:path");
const src=fs.readFileSync(path.join(__dirname,"bai_life161_delayed_payoff.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"cf09143d6f24192b64c4c40ad9b1ca3f42a68c0c");
const {env,avg,ci}=new Function("require","__dirname",src.slice(0,src.indexOf("\nif(process.argv[2]"))+"\nreturn {env,avg,ci};")(require,__dirname);
const list=(start,n)=>Array.from({length:n},(_,i)=>start+i);
const trainSeeds=list(184000,64),holdSeeds=list(185000,64),delays=list(1,8),prices=[1,80,160,240,320],regimes=["informative","null"],arms=["action","pooled","direct","safe","oracle"];
function context(seed){
 const d=crypto.createHash("sha256").update("life166/context/"+seed).digest();
 return {profile:d[0]&1?"short":"long",loc:d[1]%3,cost:[15,45][d[2]&1],medium:d[3]%3};
}
function schedule(regime,delay,a){return Array.from({length:delay+1},(_,t)=>regime==="informative"&&a&&(t===0||t===delay)?1:0);}
function knownNet(regime,delay,a,loc,cost){
 let result=0;
 for(const x of schedule(regime,delay,a)){result+=(x===0?55:0)-40-cost*(x!==loc);loc=x;}
 return result;
}
function actual(seed,regime,delay,plan){
 const {profile,loc,cost,medium}=context(seed),E=env(profile,cost);
 let state=E.encode(loc,-1,medium),net=0,base=0,crop=0,moves=0,minNet=0,steps=0;
 for(const a of schedule(regime,delay,plan)){
  const e=E.step(state,a);state=e.next;net+=e.reward;moves+=e.move;steps++;
  if(a===1)crop+=e.food;else base+=e.food;
  minNet=Math.min(minNet,net);
 }
 A.equal(net,base+crop-40*steps-cost*moves);
 A.equal(net-crop,knownNet(regime,delay,plan,loc,cost));
 return {seed,regime,delay,plan,loc,cost,crop,net,steps,moves,minNet};
}
const make=seeds=>seeds.flatMap(seed=>regimes.flatMap(regime=>delays.flatMap(delay=>[0,1].map(a=>actual(seed,regime,delay,a)))));
function fit(rows){
 const groups=new Map();
 function add(k,r){const v=groups.get(k)??{n:0,success:0,crop:0,net:0};v.n++;v.success+=+(r.crop>0);v.crop+=r.crop;v.net+=r.net;groups.set(k,v);}
 for(const r of rows){
  const k=[r.regime,r.delay].join("/");
  add(k,r);add(k+"/"+r.plan,r);add(k+"/"+r.plan+"/"+r.loc+"/"+r.cost,r);
 }
 const probabilityTimesPayout=v=>((v.success+.5)/(v.n+1))*(v.success?v.crop/v.success:0);
 return (kind,regime,delay,loc,cost,price)=>{
  const k=[regime,delay].join("/");
  return [0,1].map(a=>{
   const g=groups.get(k+"/"+a),c=groups.get(k+"/"+a+"/"+loc+"/"+cost);
   const v=kind==="direct"?((c?.net??0)+4*g.net/g.n)/((c?.n??0)+4):
       knownNet(regime,delay,a,loc,cost)+probabilityTimesPayout(kind==="pooled"?groups.get(k):g);
   return v-price*a;
  });
 };
}
function evaluate(policy,seeds){
 const out=[];
 for(const seed of seeds)for(const regime of regimes)for(const delay of delays){
  const pair=[0,1].map(a=>actual(seed,regime,delay,a)),{loc,cost}=pair[0];
  for(const price of prices){
   const realized=pair.map((r,a)=>r.net-price*a);
   const scores=Object.fromEntries(["action","pooled","direct"].map(k=>[k,policy(k,regime,delay,loc,cost,price)]));
   const choice=Object.fromEntries(Object.entries(scores).map(([k,v])=>[k,+(v[1]>v[0])]));
   choice.safe=0;choice.oracle=+(realized[1]>realized[0]);
   const gains=Object.fromEntries(arms.map(k=>[k,realized[choice[k]]]));
   const viable=pair.every((r,a)=>2700+r.minNet-price*a>0);
   out.push({seed,regime,delay,loc,cost,price,pair,realized,scores,choice,gains,viable});
  }
 }
 return out;
}
function summary(rows){
 A.equal(rows.length,5120);
 A.equal(new Set(rows.map(r=>[r.seed,r.regime,r.delay,r.price].join("/"))).size,rows.length);
 const per={};
 for(const regime of regimes){
  const rs=rows.filter(r=>r.regime===regime),seeds=[...new Set(rs.map(r=>r.seed))].sort((a,b)=>a-b);
  A.equal(seeds.length,64);const contrast=(a,b)=>ci(seeds.map(s=>avg(rs.filter(r=>r.seed===s).map(r=>r.gains[a]-r.gains[b]))));
  per[regime]={offers:rs.length,mean:Object.fromEntries(arms.map(k=>[k,avg(rs.map(r=>r.gains[k]))])),
   invested:Object.fromEntries(arms.map(k=>[k,rs.reduce((s,r)=>s+r.choice[k],0)])),
   actionVsPooled:contrast("action","pooled"),actionVsDirect:contrast("action","direct"),oracleVsSafe:contrast("oracle","safe")};
 }
 const i=per.informative,n=per.null;
 const gates={actionContribution:i.actionVsPooled.lo>10,noninferiorDirect:i.actionVsDirect.lo>-5,headroom:i.oracleVsSafe.lo>10,
  nullSafe:n.invested.action===0,ledgerAndViability:rows.every(r=>r.viable&&arms.every(k=>r.gains[k]===r.realized[r.choice[k]]))};
 return {stage:166,trainSeeds:[trainSeeds[0],trainSeeds.at(-1)],holdSeeds:[holdSeeds[0],holdSeeds.at(-1)],offers:rows.length,distinctTestTrajectories:2048,gates,passed:Object.values(gates).every(Boolean),promotion:false,per};
}
if(process.argv[2]==="test"){
 const t=make(list(186000,8)),p=fit(t),a=evaluate(p,[186100]);
 A.equal(a.length,80);A.equal(t.length,256);A.ok(a.every(r=>r.viable&&r.realized.length===2));
 A.ok(a.filter(r=>r.regime==="null").every(r=>!r.choice.action&&r.realized[0]-r.realized[1]===r.price));
 A.deepEqual(a,evaluate(p,[186100]));
 for(const r of a){A.equal(r.gains.oracle,Math.max(...r.realized));A.equal(r.pair[0].crop,0);
  A.equal(r.scores.action.length,2);A.equal(r.scores.direct.length,2);
  if(r.regime==="informative"&&r.delay>=6)A.ok(r.pair[1].crop>0);}
 A.equal(summary(evaluate(p,list(186100,64))).offers,5120);
 console.log("LIFE166 pass: payoff ledger, fixed two-way decisions, null, holdout separation and determinism");
}else if(process.argv[2]==="run"&&process.argv[3]){
 A.ok(trainSeeds.every(x=>!holdSeeds.includes(x)));
 const training=make(trainSeeds),rows=evaluate(fit(training),holdSeeds),out=process.argv[3];
 fs.mkdirSync(out,{recursive:true});
 for(const [f,v] of Object.entries({training,worlds:rows,summary:summary(rows)}))fs.writeFileSync(path.join(out,f+".json"),JSON.stringify(v));
}else throw Error("test | run OUT");
