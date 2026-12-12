"use strict";
// LIFE79 preregistration 59ba247420b690d736366908d2996311a1977cef.
const PIN77="f420cd677d9ff69bd3a11b022d1e62fed66a8c62",PIN78="54409bad36b11a6b8f17f6c48147a606cfb65446";
const assert={equal(a,b){if(a!==b)throw Error("assert "+a+" != "+b);},ok(a){if(!a)throw Error("assert failed");}};
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
function edit(s,a,b){assert.equal(s.split(a).length,2);return s.replace(a,b);}
function load(source){return new Function(source+"\n;return {run,robustEnv,tape,rng,shuffle};")();}
function evaluate(source,runner){
 const block=runner.slice(runner.indexOf("function edit("),runner.indexOf("function loadSource("));
 const changed=new Function("source","assert",block+";return changed;")(source,assert);
 const base=load(source),wrapped=load(changed);
 const envCode=runner.slice(runner.indexOf("const ids ="),runner.indexOf("function fixtures()"))+runner.slice(runner.indexOf("function env("),runner.indexOf("function execute()"));
 const env=new Function("base",envCode+";return env;")(base);
 let candidate=edit(changed,"persist=false){","persist=false,age=persist){");
 candidate=edit(candidate,"const key=b=>persist?b.persistence*Math.exp(-(time-b.last)/8192):utility?b.log:b.last;","const key=b=> (persist?b.persistence:utility?b.log:b.last)*(age?Math.exp(-(time-b.last)/8192):1);");
 const factorial=load(candidate);
 let fixtures=0,equivalence=0;
 for(const seed of [52800,52801])for(const p of ["tight","broad","weak","reversal"]){const E=base.robustEnv(seed,p),T=base.tape(seed,E);for(const a of ["triple_selective","cache_evidence_utility","cache_evidence_LRU"]){assert.equal(JSON.stringify(factorial.run(seed,p,a,E,T,false,false)),JSON.stringify(base.run(seed,p,a,E,T)));fixtures++;}}
 const seeds=Array.from({length:32},(_,i)=>54000+i),profiles=["persistent","reversal"],arms=[["EMA/raw",false,false],["EMA/age",false,true],["persistence/raw",true,false],["persistence/age",true,true]],rows=[];
 for(const seed of seeds)for(const profile of profiles){
   const E=env(seed,profile),T=base.tape(seed,E).map((o,i)=>({...o,rareReturn:E.stream[i].rareReturn}));
   for(const [arm,persist,age] of arms){
    const o=factorial.run(seed,profile,"triple_selective",E,T,persist,age);
    if(persist===age){assert.equal(JSON.stringify(o),JSON.stringify(wrapped.run(seed,profile,"triple_selective",E,T,persist)));equivalence++;}
    assert.equal(o.rare.n,64);assert.equal(o.all.n,12288);assert.equal(o.peak,8);assert.ok(o.evictions>=16);
    rows.push({seed,profile,arm,rare:o.rare.reward,actual:o.all.reward,post:o.post.reward,brier:o.all.brier,evictions:o.evictions,peak:o.peak,steps:o.all.n,rareSteps:o.rare.n});
   }
 }
 assert.equal(fixtures,24);assert.equal(equivalence,128);assert.equal(rows.length,256);
 const lookup=new Map(rows.map(r=>[r.seed+"/"+r.profile+"/"+r.arm,r]));assert.equal(lookup.size,256);
 const stat=d=>{const m=avg(d),h=2.040*Math.sqrt(d.reduce((z,v)=>z+(v-m)**2,0)/31/32);return {mean:m,ci:[m-h,m+h],differences:d};};
 const contrast=(terms,metric,ps)=>stat(seeds.map(seed=>avg(ps.map(p=>terms.reduce((z,[a,w])=>z+w*lookup.get(seed+"/"+p+"/"+a)[metric],0)))));
 const specs={persistenceRawMinusAge:[["persistence/raw",1],["persistence/age",-1]],emaRawMinusAge:[["EMA/raw",1],["EMA/age",-1]],interaction:[["persistence/raw",1],["persistence/age",-1],["EMA/raw",-1],["EMA/age",1]],persistenceRawMinusFrozen:[["persistence/raw",1],["EMA/raw",-1]],persistenceAgeMinusFrozen:[["persistence/age",1],["EMA/raw",-1]]};
 const contrasts={};for(const [name,terms] of Object.entries(specs)){contrasts[name]={};for(const [key,metric,ps] of [["persistentRare","rare",["persistent"]],["reversalRare","rare",["reversal"]],["pooledActual","actual",profiles],["reversalPost","post",["reversal"]],["pooledBrier","brier",profiles],["pooledEvictions","evictions",profiles]])contrasts[name][key]=contrast(terms,metric,ps);}
 const means={};for(const p of [...profiles,"pooled"])means[p]=Object.fromEntries(arms.map(([a])=>{const rr=rows.filter(r=>r.arm===a&&(p==="pooled"||r.profile===p));return [a,Object.fromEntries(["rare","actual","post","brier","evictions"].map(k=>[k,avg(rr.map(r=>r[k]))]))];}));
 return {fixtures,equivalence,trials:rows.length,decisions:rows.reduce((s,r)=>s+r.steps,0),means,contrasts,rows,promoted:false};
}
if(typeof require!=="undefined"&&require.main===module){const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");const read=(name,pin)=>{const s=fs.readFileSync(path.join(__dirname,name),"utf8");assert.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),pin);return s;};console.log(JSON.stringify(evaluate(read("bai_life77_robustness.js",PIN77),read("bai_life78_persistence_preflight.js",PIN78)),null,2));}
