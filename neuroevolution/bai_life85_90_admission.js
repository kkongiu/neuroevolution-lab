"use strict";
// LIFE85–90 prospective protocol 01f7c28e78f9c85e5c57bba041a5bcfa32454dc5.
const PIN77="f420cd677d9ff69bd3a11b022d1e62fed66a8c62",PIN78="54409bad36b11a6b8f17f6c48147a606cfb65446",PIN84="9fee84124b6e56ed026494c246005648c41f899e";
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const assert={equal(a,b){if(a!==b)throw Error("assert "+a+" != "+b);},ok(a){if(!a)throw Error("assert failed");}};
function edit(s,a,b){assert.equal(s.split(a).length,2);return s.replace(a,b);}
function patchRuntime(s){
 s=edit(s,"let resourceTicks=0,budgetPeak=0,trimEvictions=0;","let resourceTicks=0,budgetPeak=0,trimEvictions=0,currentId=-1,births=0,graduates=0,rejections=0,probationReplaced=0,young1=0,young4=0,young8=0,selfTrim=0,removedAge=0,removedObservations=0,capacityRemovals=0;");
 s=edit(s,'function footprint(b){return 1+Number','function footprint(b){if(b.probation)return 1;return 1+Number');
 s=edit(s,'function trim(){let u=units();while(u>budget){const b=[...cache.values()].sort((a,b)=>key(a)-key(b)||rank.get(a.id)-rank.get(b.id))[0];u-=footprint(b);cache.delete(b.id);evictions++;trimEvictions++;}',`function remove(b,why){
   assertMemory(b);if(b.observed<=1)young1++;if(b.observed<4)young4++;if(b.observed<8)young8++;
   removedAge+=time-b.born;removedObservations+=b.observed;
   if(why==="trim"){trimEvictions++;if(b.id===currentId)selfTrim++;}
   if(why==="capacity")capacityRemovals++;
   if(why==="reject")rejections++;
   if(why==="replace")probationReplaced++;
   cache.delete(b.id);evictions++;
 }
 function assertMemory(b){if(!b||!cache.has(b.id)||!Number.isInteger(b.observed)||b.observed<0)throw Error("memory ledger");}
 function trim(){let u=units();while(u>budget){
   const all=[...cache.values()],protectedCurrent=b=>b.id===currentId&&(b.probation||(opt.protect&&b.observed<opt.protect));
   const other=all.filter(b=>!protectedCurrent(b));
   const b=(other.length?other:all).sort((a,b)=>key(a)-key(b)||rank.get(a.id)-rank.get(b.id))[0];
   u-=footprint(b);remove(b,"trim");
 }`);
 s=edit(s,'function admit(id){if(cache.has(id))return cache.get(id);if(cache.size>=cap){','function admit(id){if(cache.has(id))return cache.get(id);if(opt.probation){const prior=[...cache.values()].find(b=>b.probation);if(prior)remove(prior,"replace");}if(cache.size>=cap){');
 s=edit(s,'cache.delete(b.id);evictions++;}const b={id,n:[0,0],s:[0,0],e:-2,log:0,persistence:0,slow:0,last:time};','remove(b,"capacity");}const b={id,n:[0,0],s:[0,0],e:-2,log:0,persistence:0,slow:0,last:time,born:time,observed:0,probation:!!opt.probation};births++;');
 s=edit(s,'time++;\n  const charge=','time++;currentId=o.id;\n  const charge=');
 s=edit(s,'b.n[a]++;b.s[a]+=y;b.last=time;trim();}',`b.n[a]++;b.s[a]+=y;b.last=time;b.observed++;
   if(b.probation){
     let decide=false,keep=false;
     if(opt.probation==="adaptive"){
       if(b.observed>=4&&b.log>0&&b.e>0){decide=true;keep=true;}
       else if(b.observed>=4&&b.log<-.03){decide=true;}
       else if(b.observed>=16){decide=true;keep=b.log>0;}
     }else if(b.observed>=opt.probation){decide=true;keep=b.log>0;}
     if(decide){if(keep){b.probation=false;graduates++;}else remove(b,"reject");}
   }
   trim();
   if(opt.probation&&[...cache.values()].filter(x=>x.probation).length>1)throw Error("probation invariant");
 }`);
 s=edit(s,'(!opt.cost&&peak!==cap)','(!opt.cost&&!opt.probation&&peak!==cap)');
 s=edit(s,'out.trimEvictions=trimEvictions;return out;','out.trimEvictions=trimEvictions;if(births-evictions!==cache.size||capacityRemovals+trimEvictions+rejections+probationReplaced!==evictions)throw Error("removal ledger");out.audit={births,graduates,rejections,probationReplaced,young1,young4,young8,selfTrim,removedAge,removedObservations,capacityRemovals,remaining:cache.size};return out;');
 return s;
}
function setup(source,runner,resource){
 const code=resource.slice(0,resource.indexOf("const uniform8="));
 const patched=edit(code,"return {base,wrapped,env,run:load(s).run};","return {base,wrapped,env,original:load(s).run,run:load(patchRuntime(s)).run};");
 return new Function("patchRuntime",patched+";return setup;")(patchRuntime)(source,runner);
}
const EMA8={cap:8},EMA7={cap:7},count={cap:8,cost:"count"},fixed={cap:8,cost:"consolidation",bonus:.25},corrected={...fixed,adaptive:true,age:true},protected4={...corrected,protect:4},protected8={...corrected,protect:8},protected16={...corrected,protect:16},probation8={...corrected,probation:8},probation16={...corrected,probation:16},adaptiveProbation={...corrected,probation:"adaptive"},uniformProbation8={...probation8,cost:null},uniformAdaptive={...adaptiveProbation,cost:null},uniformMatched={...corrected,cost:null};
const named={EMA8,EMA7,count,fixed,corrected,protected4,protected8,protected16,probation8,probation16,adaptiveProbation,uniformProbation8,uniformAdaptive,uniformMatched};
const candidates=["protected8","probation8","adaptiveProbation","uniformProbation8","uniformAdaptive"];
function configuration(stage,selection){
 const A={85:["EMA8","count","fixed","corrected"],86:["corrected","protected4","protected8","protected16","EMA8"],87:["corrected","protected8","probation8","probation16","EMA8"],88:["corrected","probation8","adaptiveProbation","uniformProbation8","uniformAdaptive","EMA8"],89:["EMA8","corrected",...candidates]};
 if(stage!==90)return A[stage];
 assert.ok(candidates.includes(selection.name));return ["EMA8","corrected","EMA7",selection.name,...(selection.name.startsWith("uniform")?["uniformMatched"]:[])];
}
function evaluate(stage,source,runner,resource,selection=null){
 const S=setup(source,runner,resource),N=stage===90?32:stage===89?24:16,lo=54600+(stage-85)*100,seeds=Array.from({length:N},(_,i)=>lo+i),profiles=stage>=88?["persistent","reversal","long","weak","churn"]:["persistent","reversal","long"],arms=configuration(stage,selection),rows=[];
 let equivalence=0;
 for(const seed of seeds)for(const p of profiles){
   const E=S.env(seed,p),T=S.base.tape(seed,E).map((o,i)=>({...o,rareReturn:E.stream[i].rareReturn}));
   assert.equal(T.filter(o=>o.rareReturn&&o.j<8).length,64);
   for(const arm of arms){
     const opt=named[arm],o=S.run(seed,p,"triple_selective",E,T,false,opt);
     if(stage===85){const {audit,...rest}=o;assert.equal(JSON.stringify(rest),JSON.stringify(S.original(seed,p,"triple_selective",E,T,false,opt)));equivalence++;}
     assert.equal(o.rare.n,64);assert.equal(o.all.n,12288);assert.ok(o.resource<=o.budget&&o.budgetPeak<=o.budget&&o.peak<=o.capacity&&o.resource>=0);
     const a=o.audit;assert.ok(a.young1<=a.young4&&a.young4<=a.young8&&a.young8<=o.evictions&&a.selfTrim<=o.trimEvictions);
     rows.push({seed,profile:p,arm,rare:o.rare.reward,gross:o.all.reward,net:o.net,brier:o.all.brier,post:o.post.reward,resource:o.resource,budgetPeak:o.budgetPeak,evictions:o.evictions,trimEvictions:o.trimEvictions,steps:o.all.n,rareSteps:o.rare.n,...a,earlyFraction:a.young8/o.evictions,selfFraction:a.selfTrim/o.evictions});
   }
 }
 assert.equal(rows.length,N*profiles.length*arms.length);if(stage===85)assert.equal(equivalence,rows.length);
 const lookup=new Map(rows.map(r=>[r.seed+"/"+r.profile+"/"+r.arm,r]));assert.equal(lookup.size,rows.length);
 const metrics=["rare","gross","net","brier","post","resource","evictions","trimEvictions","births","graduates","rejections","probationReplaced","young1","young4","young8","selfTrim","removedAge","removedObservations","capacityRemovals","earlyFraction","selfFraction"],means={};
 for(const p of [...profiles,"pooled"])means[p]=Object.fromEntries(arms.map(a=>{const rr=rows.filter(r=>r.arm===a&&(p==="pooled"||r.profile===p));return [a,Object.fromEntries(metrics.map(k=>[k,avg(rr.map(r=>r[k]))]))];}));
 function contrast(a,b,m,ps=profiles){const d=seeds.map(seed=>avg(ps.map(p=>lookup.get(seed+"/"+p+"/"+a)[m]-lookup.get(seed+"/"+p+"/"+b)[m]))),v=avg(d),h=(N===32?2.040:N===24?2.069:2.131)*Math.sqrt(d.reduce((z,x)=>z+(x-v)**2,0)/(N-1)/N);return {mean:v,ci:[v-h,v+h],differences:d};}
 const comparisons={};
 for(const a of arms)for(const b of arms){if(a===b)continue;const key=a+" vs "+b;comparisons[key]={};for(const p of [...profiles,"pooled"]){comparisons[key][p]=Object.fromEntries(["rare","gross","net","brier","resource","evictions","selfTrim","earlyFraction"].map(m=>{const {differences,...stat}=contrast(a,b,m,p==="pooled"?profiles:[p]);return [m,stat];}));}}
 let selected=null,gates=null,promoted=false;
 if(stage===89){
   const eligible=candidates.filter(n=>means.pooled[n].gross>=means.pooled.EMA8.gross-.005&&means.pooled[n].rare>=means.pooled.EMA8.rare-.02&&means.pooled[n].resource<=8);
   const name=(eligible.length?eligible:candidates).slice().sort((a,b)=>means.pooled[b].rare-means.pooled[a].rare||means.pooled[b].gross-means.pooled[a].gross||candidates.indexOf(a)-candidates.indexOf(b))[0];
   selected={name,eligible:eligible.includes(name),eligibleNames:eligible};
 }
 if(stage===90){
   const a=selection.name,b=a.startsWith("uniform")?"uniformMatched":"corrected";
   const g=(name,b,m,ps,margin)=>({name,control:b,metric:m,profiles:ps,margin,...contrast(a,b,m,ps)});
   gates=[g("persistent_long_rare_superiority","EMA8","rare",["persistent","long"],0),g("pooled_gross_NI","EMA8","gross",profiles,-.005),g("reversal_churn_rare_NI","EMA8","rare",["reversal","churn"],-.02),g("pooled_net_NI","EMA8","net",profiles,-.005),g("rare_superiority_vs_matched",b,"rare",profiles,0)].map(x=>({...x,pass:x.ci[0]>x.margin}));
   gates.push({name:"budget",pass:rows.every(r=>r.budgetPeak<=8&&r.resource<=8)},{name:"selection_eligible",pass:selection.eligible});
   promoted=gates.every(g=>g.pass);
 }
 return {stage,equivalence,profiles,arms:arms.map(name=>({name,opt:named[name]})),seeds,trials:rows.length,decisions:rows.reduce((z,r)=>z+r.steps,0),means,comparisons,selected,gates,promoted,rows};
}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 const read=(name,pin)=>{const s=fs.readFileSync(path.join(__dirname,name),"utf8");assert.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),pin);return s;};
 const stage=Number(process.argv[2]),selection=stage===90?JSON.parse(fs.readFileSync(process.argv[3],"utf8")).selected:null;
 console.log(JSON.stringify(evaluate(stage,read("bai_life77_robustness.js",PIN77),read("bai_life78_persistence_preflight.js",PIN78),read("bai_life80_84_resources.js",PIN84),selection)));
}
