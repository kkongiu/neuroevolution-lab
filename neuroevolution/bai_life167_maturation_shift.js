"use strict";
const A=require("node:assert/strict"),crypto=require("node:crypto"),fs=require("node:fs"),path=require("node:path");
const src=fs.readFileSync(path.join(__dirname,"bai_life161_delayed_payoff.js"),"utf8");
A.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(src)+"\0").update(src).digest("hex"),"cf09143d6f24192b64c4c40ad9b1ca3f42a68c0c");
const {env,avg,ci}=new Function("require","__dirname",src.slice(0,src.indexOf("\nif(process.argv[2]"))+"\nreturn {env,avg,ci};")(require,__dirname);
const list=(s,n)=>Array.from({length:n},(_,i)=>s+i),N=512,cut=256,prices=[1,80,160,240,320],decay=.98;
const regimes={fastSlow:[.75,.25],slowFast:[.25,.75],fast:[.75,.75],slow:[.25,.25]},arms=["model","direct","frozen","safe","oracle"];
function tape(seed,t){
 const b=crypto.createHash("sha256").update("life167/"+seed+"/"+t).digest();
 return {delay:1+(b[0]&7),loc:b[1]%3,cost:[15,45][b[2]&1],price:prices[b[3]%5],probe:b[4]&1,medium:b[5]%3,p:b.readUInt32LE(6)/4294967296};
}
function execute(o,profile,a){
 const {loc,cost,delay,medium}=o,E=env(profile,cost);
 let s=E.encode(loc,-1,medium),crop=0,net=0,base=0,moves=0,min=0;
 for(let t=0;t<=delay;t++){
  const x=+(a&&(t===0||t===delay)),e=E.step(s,x);s=e.next;net+=e.reward;moves+=e.move;
  if(x)crop+=e.food;else base+=e.food;min=Math.min(min,net);
 }
 A.equal(net,crop+base-40*(delay+1)-cost*moves);A.ok(2700+min-a*o.price>0);
 return {net,crop,moves,min};
}
function known(o,a){
 const {delay,loc,cost}=o;
 return a?55*(delay-1)-40*(delay+1)-cost*(+(loc!==1)+2*+(delay>1)):15*(delay+1)-cost*+(loc!==0);
}
function learner(instant){
 const values=new Map();
 function read(k,t){const old=values.get(k);if(!old)return [0,0,0,0];const weight=decay**(t-old[4]);return old.slice(0,4).map(x=>x*weight);}
 const keys=(o,a)=>{const k=o.delay+"/"+a;return [k,k+"/"+o.loc+"/"+o.cost];};
 return {
 score(o,t){
  return [0,1].map(a=>{
   const [k,c]=keys(o,a),[n,hit,y,r]=read(k,t),[m,,,rr]=read(c,t);
   const v=instant?(rr+4*(n>0?r/n:known(o,a)))/(m+4):known(o,a)+(hit+.5)/(n+1)*(hit>0?y/hit:0);
   return v-a*o.price;
  });
 },
 learn(o,t,a,e){
  for(const k of keys(o,a)){const [n,h,y,r]=read(k,t);values.set(k,[n+1,h+ +(e.crop>0),y+e.crop,r+e.net,t]);}
 }
 };
}
function simulate(seed,k,trace=false){
 const model=learner(false),direct=learner(true),frozen=learner(false),rows=[];
 for(let t=0;t<N;t++){
  const o=tape(seed,t),profile=o.p<regimes[k][+(t>=cut)]?"short":"long";
  const pair=[0,1].map(a=>execute(o,profile,a));A.ok(pair.every((e,a)=>e.net-e.crop===known(o,a)));
  const realized=pair.map((e,a)=>e.net-a*o.price);
  const a=model.score(o,t),b=direct.score(o,t),f=frozen.score(o,Math.min(t,cut));
  const choice={model:+(a[1]>a[0]),direct:+(b[1]>b[0]),frozen:+(f[1]>f[0]),safe:0,oracle:+(realized[1]>realized[0])};
  const net=Object.fromEntries(arms.map(q=>[q,realized[choice[q]]]));
  const feedback=pair[o.probe];
  model.learn(o,t,o.probe,feedback);direct.learn(o,t,o.probe,feedback);if(t<cut)frozen.learn(o,t,o.probe,feedback);
  rows.push({t,delay:o.delay,loc:o.loc,cost:o.cost,price:o.price,probe:o.probe,profile,pair,choice,net,...(trace?{scores:[a,b,f]}:{})});
 }
 return {seed,regime:k,rows};
}
function summary(worlds){
 A.equal(worlds.length,256);A.equal(new Set(worlds.map(w=>[w.seed,w.regime].join("/"))).size,256);
 const wins={pre:[128,256],early:[256,384],late:[384,512]},out={};
 for(const cell of ["fastSlow","slowFast","fast","slow","shift","stationary"]){
  const rs=worlds.filter(w=>cell==="shift"?w.regime==="fastSlow"||w.regime==="slowFast":cell==="stationary"?w.regime==="fast"||w.regime==="slow":w.regime===cell);
  const ids=[...new Set(rs.map(r=>r.seed))];A.equal(ids.length,64);
  out[cell]={};
  for(const [w,[l,h]] of Object.entries(wins)){
   const grouped=ids.map(seed=>rs.filter(r=>r.seed===seed).flatMap(r=>r.rows.filter(x=>x.t>=l&&x.t<h&&x.delay>=3&&x.delay<=5)));
   A.ok(grouped.every(a=>a.length>0));
   const contrast=(a,b)=>ci(grouped.map(g=>avg(g.map(r=>r.net[a]-r.net[b]))));
   out[cell][w]={offers:grouped.reduce((n,g)=>n+g.length,0),
    mean:Object.fromEntries(arms.map(a=>[a,avg(grouped.map(g=>avg(g.map(r=>r.net[a]))))])),
    modelVsFrozen:contrast("model","frozen"),modelVsDirect:contrast("model","direct"),oracleVsSafe:contrast("oracle","safe")};
  }
 }
 const d=out.shift.early,z=out.stationary.early;
 const gates={adaptation:d.modelVsFrozen.lo>2,directNI:d.modelVsDirect.lo>-5,stationaryNI:z.modelVsFrozen.lo>-5,headroom:d.oracleVsSafe.lo>10,
 accounting:worlds.every(w=>w.rows.length===N&&w.rows.every((r,i)=>r.t===i&&r.pair.length===2&&r.pair.every((e,a)=>2700+e.min-a*r.price>0)&&arms.every(a=>r.net[a]===r.pair[r.choice[a]].net-r.choice[a]*r.price)))};
 return {stage:167,worlds:worlds.length,offers:worlds.length*N,feedback:worlds.length*N,gates,passed:Object.values(gates).every(Boolean),promotion:false,groups:out};
}
if(process.argv[2]==="test"){
 const x=simulate(188000,"fastSlow",true),y=simulate(188000,"fast",true);
 A.deepEqual(x.rows.slice(0,256),y.rows.slice(0,256));
 A.deepEqual(x,simulate(188000,"fastSlow",true));
 A.ok(x.rows.every(r=>r.scores.every(s=>s.length===2)));
 A.ok(x.rows.filter(r=>r.t<256).every(r=>r.choice.model===r.choice.frozen));
 A.ok(x.rows.slice(256).every((r,i)=>r.delay===y.rows[i+256].delay&&r.probe===y.rows[i+256].probe));
 console.log("LIFE167 pass: paired regimes, concealed shift, exact energy accounting and deterministic pre-feedback scoring");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],data=list(187000,64).flatMap(seed=>Object.keys(regimes).map(k=>simulate(seed,k)));
 fs.mkdirSync(out,{recursive:true});
 fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(data));
 const ledgers=data.map(({seed,regime,rows})=>({seed,regime,postFeedback:rows.length,
  wins:Object.fromEntries([["pre",128,256],["early",256,384],["late",384,512]].map(([k,a,b])=>{
   const selected=rows.filter(r=>r.t>=a&&r.t<b&&r.delay>=3&&r.delay<=5);
   return [k,{count:selected.length,sum:Object.fromEntries(arms.map(r=>[r,selected.reduce((m,x)=>m+x.net[r],0)]))}];
  }))}));
 fs.writeFileSync(path.join(out,"world-ledgers.json"),JSON.stringify(ledgers));
 fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summary(data)));
}else throw Error("test | run OUT");
