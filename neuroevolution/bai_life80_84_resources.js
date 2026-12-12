"use strict";
// LIFE80–84 prospective protocol commit 6e24940cacc2f22e6c7d3be7dbdf8a4b9b262c36.
const PIN77="f420cd677d9ff69bd3a11b022d1e62fed66a8c62",PIN78="54409bad36b11a6b8f17f6c48147a606cfb65446";
const assert={equal(a,b){if(a!==b)throw Error("assert "+a+" != "+b);},ok(a){if(!a)throw Error("assertion failed");}};
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const same=(a,b)=>assert.equal(JSON.stringify(a),JSON.stringify(b));
function edit(s,a,b){assert.equal(s.split(a).length,2);return s.replace(a,b);}
function load(source){return new Function(source+"\n;return {run,robustEnv,tape,rng,shuffle};")();}
function setup(source,runner){
 const block=runner.slice(runner.indexOf("function edit("),runner.indexOf("function loadSource("));
 const changed=new Function("source","assert",block+";return changed;")(source,assert);
 const base=load(source),wrapped=load(changed);
 const envCode=runner.slice(runner.indexOf("const ids ="),runner.indexOf("function fixtures()"))+runner.slice(runner.indexOf("function env("),runner.indexOf("function execute()"));
 const oldEnv=new Function("base",envCode+";return env;")(base);
 const longEnv=new Function("base",edit(envCode,"192,193,194,195,384,385,386,387","320,321,322,323,640,641,642,643")+";return env;")(base);
 function env(seed,p){
   if(p==="long")return longEnv(seed,"persistent");
   const E=oldEnv(seed,p==="churn"?"reversal":p==="weak"?"persistent":p);
   if(p==="weak"||p==="churn")E.stream=E.stream.map((o,i)=>{
     if(o.id<24)return o;
     const b=Math.floor(i/16);
     return {...o,probs:p==="weak"?[.35,.65]:Math.floor(b/192)%2?[.85,.15]:[.15,.85]};
   });
   if(p==="churn")E.stream=E.stream.map((o,i)=>({...o,afterShift:i>=3072&&i%3072<128}));
   return E;
 }
 let s=edit(changed,"persist=false){","persist=false,opt={}){");
 s=edit(s,"const cap=E.cap??8;let time=0","const cap=opt.cap??E.cap??8;const budget=opt.budget??cap;let resourceTicks=0,budgetPeak=0,trimEvictions=0;let time=0");
 s=edit(s,"function admit(id){",`function consolidated(b){return b.slow>.03&&b.e>0;}
 function footprint(b){return 1+Number(opt.cost==="count"&&b.n[0]+b.n[1]>=16||opt.cost==="consolidation"&&consolidated(b));}
 function units(){let u=0;for(const b of cache.values())u+=footprint(b);return u;}
 function key(b){let v=persist?b.persistence*Math.exp(-(time-b.last)/8192):utility?b.log:b.last;
   if(opt.key==="lru")return b.last;
   if(opt.key==="normalized"&&v>0)v/=footprint(b);
   if(opt.bonus&&consolidated(b))v+=opt.bonus*Math.max(0,b.slow);
   if(opt.age)v-=.02*(1-Math.exp(-(time-b.last)/8192));
   return v;
 }
 function trim(){let u=units();while(u>budget){const b=[...cache.values()].sort((a,b)=>key(a)-key(b)||rank.get(a.id)-rank.get(b.id))[0];u-=footprint(b);cache.delete(b.id);evictions++;trimEvictions++;}if(u>budget||cache.size>cap)throw Error("budget");budgetPeak=Math.max(budgetPeak,u);}
 function admit(id){`);
 s=edit(s,"const key=b=>persist?b.persistence*Math.exp(-(time-b.last)/8192):utility?b.log:b.last;","");
 s=edit(s,"persistence:0,last:time","persistence:0,slow:0,last:time");
 s=edit(s,"time++;\n  let b=","time++;\n  const charge=units();if(charge>budget)throw Error('pre-action budget');resourceTicks+=charge;\n  let b=");
 s=edit(s,"b.persistence=Math.max",`const gain=ll(context[a],y)-ll(G[a],y);const alpha=opt.adaptive&&gain<0?.15:.02;b.slow=(1-alpha)*b.slow+alpha*gain;b.persistence=Math.max`);
 s=edit(s,"b.n[a]++;b.s[a]+=y;b.last=time;}","b.n[a]++;b.s[a]+=y;b.last=time;trim();}");
 s=edit(s,"cacheArm&&(peak!==cap||evictions<16)","cacheArm&&((!opt.cost&&peak!==cap)||peak>cap||evictions<16)");
 s=edit(s,"return out;","out.resourceTicks=resourceTicks;out.resource=resourceTicks/all.n;out.net=out.all.reward-.0005*out.resource;out.budget=budget;out.budgetPeak=budgetPeak;out.trimEvictions=trimEvictions;return out;");
 return {base,wrapped,env,run:load(s).run};
}
const uniform8={cap:8},uniform4={cap:4},uniform6={cap:6},lru8={cap:8,key:"lru"},count={cap:8,cost:"count"},countNormalized={...count,key:"normalized"};
const costOnly={cap:8,cost:"consolidation"},fixed={...costOnly,bonus:.25},adaptive={...fixed,adaptive:true},corrected={...adaptive,age:true};
const named={"EMA8":uniform8,"EMA4":uniform4,"EMA6":uniform6,"LRU8":lru8,"countEMA":count,"countNormalized":countNormalized,"costOnly":costOnly,"fixed":fixed,"adaptive":adaptive,"corrected":corrected};
const candidateNames=["fixed","adaptive","corrected"];
function configs(stage,selected){
 if(stage===80)return ["EMA4","EMA6","EMA8","LRU8"].map(n=>[n,named[n]]);
 if(stage===81)return ["EMA4","EMA8","LRU8","countEMA","countNormalized"].map(n=>[n,named[n]]);
 if(stage===82)return ["EMA4","EMA8","countEMA","costOnly","fixed"].map(n=>[n,named[n]]);
 if(stage===83)return ["EMA8","costOnly",...candidateNames].map(n=>[n,named[n]]);
 if(stage===84){assert.ok(candidateNames.includes(selected));return [["EMA8",uniform8],["EMA4",uniform4],["LRU8",lru8],[selected,named[selected]],["matchedCostOnly",{...named[selected],bonus:0}]];}
 throw Error("stage");
}
function fixtureCheck(S){
 let fixtures=0;const clean=o=>{const c={...o};for(const k of ["resourceTicks","resource","net","budget","budgetPeak","trimEvictions"])delete c[k];return c;};
 for(const seed of [52800,52801]){
   for(const p of ["tight","broad","weak","reversal"]){const E=S.base.robustEnv(seed,p),T=S.base.tape(seed,E);same(clean(S.run(seed,p,"triple_selective",E,T)),S.base.run(seed,p,"triple_selective",E,T));fixtures++;}
   for(const p of ["persistent","reversal"]){const E=S.env(seed,p),T=S.base.tape(seed,E).map((o,i)=>({...o,rareReturn:E.stream[i].rareReturn}));same(clean(S.run(seed,p,"triple_selective",E,T,false,uniform8)),S.wrapped.run(seed,p,"triple_selective",E,T,false));fixtures++;}
 }
 const E=S.env(54100,"persistent"),T=S.base.tape(54100,E).map((o,i)=>({...o,rareReturn:E.stream[i].rareReturn}));
 same(S.run(54100,"persistent","triple_selective",E,T,false,uniform8),S.run(54100,"persistent","triple_selective",E,T,false,uniform8));
 return {fixtures,determinism:1};
}
function evaluate(stage,source,runner,selection=null){
 const S=setup(source,runner),checks=stage===80?fixtureCheck(S):null;
 const N=stage===84?32:16,lo=54100+(stage-80)*100,seeds=Array.from({length:N},(_,i)=>lo+i),profiles=stage===84?["persistent","reversal","long","weak","churn"]:["persistent","reversal"],arms=configs(stage,selection?.name),rows=[];
 for(const seed of seeds)for(const p of profiles){
   const E=S.env(seed,p),T=S.base.tape(seed,E).map((o,i)=>({...o,rareReturn:E.stream[i].rareReturn}));
   assert.equal(T.filter(o=>o.rareReturn&&o.j<8).length,64);
   for(const [arm,opt] of arms){
     const o=S.run(seed,p,"triple_selective",E,T,false,opt);
     assert.equal(o.rare.n,64);assert.equal(o.all.n,12288);assert.ok(o.resource<=o.budget&&o.budgetPeak<=o.budget&&o.peak<=o.capacity&&o.resource>=0);
     rows.push({seed,profile:p,arm,rare:o.rare.reward,gross:o.all.reward,net:o.net,brier:o.all.brier,post:o.post.reward,resource:o.resource,resourceTicks:o.resourceTicks,budget:o.budget,budgetPeak:o.budgetPeak,peak:o.peak,evictions:o.evictions,trimEvictions:o.trimEvictions,steps:o.all.n,rareSteps:o.rare.n});
   }
 }
 assert.equal(rows.length,N*profiles.length*arms.length);
 const lookup=new Map(rows.map(r=>[r.seed+"/"+r.profile+"/"+r.arm,r]));assert.equal(lookup.size,rows.length);
 const metrics=["rare","gross","net","brier","post","resource","evictions","trimEvictions"],means={};
 for(const p of [...profiles,"pooled"])means[p]=Object.fromEntries(arms.map(([a])=>{const rr=rows.filter(r=>r.arm===a&&(p==="pooled"||r.profile===p));return [a,Object.fromEntries(metrics.map(k=>[k,avg(rr.map(r=>r[k]))]))];}));
 function contrast(a,b,m,ps=profiles){const d=seeds.map(seed=>avg(ps.map(p=>lookup.get(seed+"/"+p+"/"+a)[m]-lookup.get(seed+"/"+p+"/"+b)[m]))),v=avg(d),h=(N===32?2.040:2.131)*Math.sqrt(d.reduce((z,x)=>z+(x-v)**2,0)/(N-1)/N);return {mean:v,ci:[v-h,v+h],differences:d};}
 const comparisons={};
 for(const [a] of arms)for(const [b] of arms){if(a===b)continue;const key=a+" vs "+b;comparisons[key]={};for(const p of [...profiles,"pooled"]){comparisons[key][p]=Object.fromEntries(metrics.map(m=>[m,contrast(a,b,m,p==="pooled"?profiles:[p])]));}}
 let selected=null,gates=null,promoted=false;
 if(stage===83){
   const eligible=candidateNames.filter(n=>means.pooled[n].gross>=means.pooled.EMA8.gross-.005&&means.pooled[n].resource<=8);
   const pool=eligible.length?eligible:candidateNames;
   const name=pool.slice().sort((a,b)=>means.pooled[b].rare-means.pooled[a].rare||candidateNames.indexOf(a)-candidateNames.indexOf(b))[0];
   selected={name,eligible:eligible.includes(name),eligibleNames:eligible};
 }
 if(stage===84){
   assert.ok(selection&&typeof selection.eligible==="boolean");
   const a=selection.name;
   const g=(name,b,m,ps,margin)=>({name,control:b,metric:m,profiles:ps,margin,...contrast(a,b,m,ps)});
   gates=[g("persistent_long_rare_superiority","EMA8","rare",["persistent","long"],0),g("pooled_gross_noninferiority","EMA8","gross",profiles,-.005),g("reversal_churn_rare_noninferiority","EMA8","rare",["reversal","churn"],-.02),g("pooled_net_superiority","EMA8","net",profiles,0),g("rare_superiority_vs_cost_only","matchedCostOnly","rare",["persistent","long"],0)].map(x=>({...x,pass:x.ci[0]>x.margin}));
   gates.push({name:"budget_invariants",pass:rows.every(r=>r.budgetPeak<=r.budget&&r.resource<=r.budget)},{name:"selection_eligible",pass:selection.eligible});
   promoted=gates.every(g=>g.pass);
 }
 return {stage,checks,profiles,arms:arms.map(([n,opt])=>({name:n,opt})),seeds,trials:rows.length,decisions:rows.reduce((z,r)=>z+r.steps,0),means,comparisons,selected,gates,promoted,rows};
}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 const read=(name,pin)=>{const s=fs.readFileSync(path.join(__dirname,name),"utf8");assert.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),pin);return s;};
 const stage=Number(process.argv[2]);const selection=stage===84?JSON.parse(fs.readFileSync(process.argv[3],"utf8")).selected:null;
 console.log(JSON.stringify(evaluate(stage,read("bai_life77_robustness.js",PIN77),read("bai_life78_persistence_preflight.js",PIN78),selection),null,2));
}
