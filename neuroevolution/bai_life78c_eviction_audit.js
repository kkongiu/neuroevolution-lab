"use strict";
// LIFE78C: evaluate both eviction rules on the exact same pre-eviction state.
const PIN77="f420cd677d9ff69bd3a11b022d1e62fed66a8c62",PIN78="54409bad36b11a6b8f17f6c48147a606cfb65446";
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const assert={equal(a,b){if(a!==b)throw Error("assert "+a+" != "+b);},ok(a){if(!a)throw Error("assertion failed");}};
function edit(s,a,b){assert.equal(s.split(a).length,2);return s.replace(a,b);}
function load(source){return new Function(source+"\n;return {run,robustEnv,tape,rng,shuffle};")();}
function setup(source,runner){
 const block=runner.slice(runner.indexOf("function edit("),runner.indexOf("function loadSource("));
 const changed=new Function("source","assert",block+";return changed;")(source,assert);
 const base=load(source),wrapped=load(changed);
 const envCode=runner.slice(runner.indexOf("const ids ="),runner.indexOf("function fixtures()"))+runner.slice(runner.indexOf("function env("),runner.indexOf("function execute()"));
 const env=new Function("base",envCode+";return env;")(base);
 let traced=edit(changed,"persist=false){","persist=false,audit=null){");
 traced=edit(traced,"cache.delete(b.id);evictions++;",`if(audit){
   const sortBy=key=>[...cache.values()].sort((a,b)=>key(a)-key(b)||rank.get(a.id)-rank.get(b.id))[0];
   const r=sortBy(x=>x.log),c=sortBy(x=>x.persistence*Math.exp(-(time-x.last)/8192));
   const snapshot=x=>{const n=x.n.map(v=>v*.995),s=x.s.map(v=>v*.995),w=1/(1+Math.exp(-x.e)),pred=n.map((v,a)=>w*(s[a]+1)/(v+2)+(1-w)*G[a]);return [x.id,time-x.last,...n,x.log,x.persistence,...pred];};
   audit(time,b.id,snapshot(r),snapshot(c));
  }cache.delete(b.id);evictions++;`);
 return {base,wrapped,env,instrumented:load(traced)};
}
function evaluate(source,runner){
 const {base,wrapped,env,instrumented}=setup(source,runner);
 let fixtures=0,equivalence=0;for(const seed of [52800,52801])for(const p of ["tight","broad","weak","reversal"]){const E=base.robustEnv(seed,p),T=base.tape(seed,E);for(const a of ["triple_selective","cache_evidence_utility","cache_evidence_LRU"]){assert.equal(JSON.stringify(wrapped.run(seed,p,a,E,T)),JSON.stringify(base.run(seed,p,a,E,T)));fixtures++;}}
 const seeds=Array.from({length:32},(_,i)=>53900+i),profiles=["persistent","reversal"],rows=[],traces=[];
 const greedy=(pred,p)=>pred[0]===pred[1]?avg(p):p[Number(pred[1]>pred[0])];
 const expectedBrier=(pred,p)=>avg(p.map((v,a)=>v*(1-pred[a])**2+(1-v)*pred[a]**2));
 for(const seed of seeds)for(const profile of profiles){
   const E=env(seed,profile),T=base.tape(seed,E).map((o,i)=>({...o,rareReturn:E.stream[i].rareReturn}));
   const positions=Array.from({length:28},()=>[]);T.forEach((o,i)=>positions[o.id].push(i));
   function next(id,t){const p=positions[id];let lo=0,hi=p.length;while(lo<hi){const m=(lo+hi)>>1;if(p[m]<t)lo=m+1;else hi=m;}return lo<p.length?p[lo]:null;}
   function value(v,t){const i=next(v[0],t);if(i===null)return [null,0,0];const p=T[i].probs,pred=v.slice(6,8);return [i+1,greedy(pred,p)-greedy(E.global,p),expectedBrier(E.global,p)-expectedBrier(pred,p)];}
   for(const persist of [false,true]){
    const events=[];
    const out=instrumented.run(seed,profile,"triple_selective",E,T,persist,(t,actual,r,c)=>{
      assert.equal(actual,(persist?c:r)[0]);
      const rv=value(r,t),cv=value(c,t);events.push([t,actual,r,c,rv,cv]);
    });
    assert.equal(JSON.stringify(out),JSON.stringify(wrapped.run(seed,profile,"triple_selective",E,T,persist)));equivalence++;assert.equal(events.length,out.evictions);
    const metric=e=>{const [, ,r,c,rv,cv]=e;return {disagree:Number(r[0]!==c[0]),reward:cv[1]-rv[1],brier:cv[2]-rv[2],rareReward:(c[0]>=24?cv[1]:0)-(r[0]>=24?rv[1]:0),rareBrier:(c[0]>=24?cv[2]:0)-(r[0]>=24?rv[2]:0),rareVictim:Number(c[0]>=24)-Number(r[0]>=24),usefulRare:Number(c[0]>=24&&cv[1]>0)-Number(r[0]>=24&&rv[1]>0),refRare:Number(r[0]>=24),candRare:Number(c[0]>=24),refUsefulRare:Number(r[0]>=24&&rv[1]>0),candUsefulRare:Number(c[0]>=24&&cv[1]>0),refCensored:Number(rv[0]===null),candCensored:Number(cv[0]===null)};};
    const metrics=events.map(metric),keys=Object.keys(metrics[0]),dis=metrics.filter(x=>x.disagree);
    const means=Object.fromEntries(keys.map(k=>[k,avg(metrics.map(x=>x[k]))]));
    const counts=Object.fromEntries(keys.map(k=>[k,metrics.reduce((s,x)=>s+x[k],0)]));
    rows.push({seed,profile,trajectory:persist?"persistence":"frozen",evictions:events.length,means,counts,disagreeMeans:dis.length?Object.fromEntries(keys.map(k=>[k,avg(dis.map(x=>x[k]))])):null});
    traces.push({seed,profile,trajectory:persist?"persistence":"frozen",events});
   }
 }
 assert.equal(fixtures,24);assert.equal(equivalence,128);assert.equal(rows.length,128);
 const groups={};for(const profile of profiles)for(const trajectory of ["frozen","persistence"]){const rr=rows.filter(r=>r.profile===profile&&r.trajectory===trajectory);const metrics={};for(const k of Object.keys(rr[0].means)){const ds=rr.map(r=>r.means[k]),m=avg(ds),se=Math.sqrt(ds.reduce((z,v)=>z+(v-m)**2,0)/31/32);metrics[k]={mean:m,ci:[m-2.040*se,m+2.040*se],sum:rr.reduce((z,r)=>z+r.counts[k],0)};}groups[profile+"/"+trajectory]={evictions:rr.reduce((z,r)=>z+r.evictions,0),metrics};}
 return {fixtures,equivalence,trials:rows.length,decisions:rows.length*12288,groups,rows,traces,traceSchema:["time","actualVictimId","emaVictim:[id,age,decayedN0,decayedN1,log,persistence,p0,p1]","persistenceVictim:same","emaValue:[nextVisitTime,rewardAdvantage,brierAdvantage]","persistenceValue:same"]};
}
if(typeof require!=="undefined"&&require.main===module){const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");const read=(name,pin)=>{const s=fs.readFileSync(path.join(__dirname,name),"utf8");assert.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),pin);return s;};console.log(JSON.stringify(evaluate(read("bai_life77_robustness.js",PIN77),read("bai_life78_persistence_preflight.js",PIN78))));}
