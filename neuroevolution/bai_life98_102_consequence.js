"use strict";
// LIFE98–102 protocol a2d5c5ede45ca0b727742db890dc4820cc9c5a38.
const PIN77="f420cd677d9ff69bd3a11b022d1e62fed66a8c62",PIN96="1978362ebf9f88f2399358158260ef3452d9e7db";
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const assert={equal(a,b){if(a!==b)throw Error("assert "+a+" != "+b);},ok(a){if(!a)throw Error("assert failed");}};
function edit(s,a,b){assert.equal(s.split(a).length,2);return s.replace(a,b);}
const range=n=>Array.from({length:n},(_,i)=>i);
function setup(source,sensory){
 const S=new Function(sensory+"\n;return {setup,environment,mapper,diagnostic,distance};")();
 const old=S.setup(source);
 let s=edit(source,"function run(seed,profile,arm,E,T){","function run(seed,profile,arm,E,T,agent,cues){");
 s=edit(s,"const all=M(),early=M(),post=M(),useful=M(),shift=M();","const all=M(),early=M(),post=M(),useful=M(),shift=M(),rare=M(),late=M();const assigned=[];");
 s=edit(s,"for(const o of T){\n  time++;","for(const raw of T){\n  const id=agent.assign(cues[time]);const o={...raw,id};assigned.push(id);time++;");
 s=edit(s,"if(o.afterShift)record(shift,a,p[a],y,o);","if(o.afterShift)record(shift,a,p[a],y,o);if(o.rareReturn&&o.j<8)record(rare,a,p[a],y,o);if(o.lateReturn&&o.j<8)record(late,a,p[a],y,o);");
 s=edit(s,"gn[a]++;gs[a]+=y;sn[a]++;ss[a]+=y;","gn[a]++;gs[a]+=y;sn[a]++;ss[a]+=y;agent.feedback(a,y);");
 s=edit(s,"cacheArm&&(peak!==cap||evictions<16)","cacheArm&&peak>cap");
 s=edit(s,"out.capacity=cap;return out;","out.capacity=cap;if(rare.n)out.rare={...rare,reward:rare.food/rare.n};out.late={...late,reward:late.n?late.food/late.n:0};out.assigned=assigned;return out;");
 const run=new Function(s+"\n;return run;")();
 return {...S,old,run};
}
function env(S,seed,profile){
 const z=S.environment(S.old.base,seed,profile==="alias"?"noisy":profile);
 if(profile==="alias")z.cues=z.cues.map((cue,i)=>{const id=z.E.stream[i].id;return id<24?cue:cue.map((v,k)=>v===-1?-1:v^z.codebook[id][k]^z.codebook[id-16][k]);});
 let block=-1;
 const T=S.old.base.tape(seed,z.E).map((o,i)=>{if(z.E.stream[i].j===0)block++;return {...o,rareReturn:z.E.stream[i].rareReturn,lateReturn:z.E.stream[i].rareReturn&&block>=384};});
 return {...z,T};
}
const modes={
 life96:{},freeze:{freezeAll:true},freezeUpdate:{freezeUpdate:true},change:{change:true},smooth:{smooth:true},resetSmooth:{smooth:true,reset:true},
 base14:{cap:14},split14:{cap:14,split:true},reset14:{cap:14,smooth:true,reset:true},resetSplit14:{cap:14,smooth:true,reset:true,split:true}
};
function agent(S,seed,name,G,oracleIds=null){
 const opt=modes[name]||{},cap=opt.cap||28,proto=[],smooth=Array(6).fill(.5);
 let t=0,prev=-1,prior=null,residual=0,feedbackCount=0,awaiting=false,allocations=0,allMissing=0,changeSignals=0;
 const baseIds=[],snapshot=[];
 return {
  assign(cue){
   assert.ok(!awaiting);assert.ok(Array.isArray(cue)&&cue.length===6&&cue.every(v=>v===-1||v===0||v===1));awaiting=true;
   const step=t++;let slot=0;
   if(name==="oracle")return oracleIds[step];
   if(name==="dual")return 0;
   if(name==="hash")return cue.reduce((s,v,i)=>s+(v===1?1<<i:0),0)%28;
   const missing=cue.every(v=>v===-1);if(missing)allMissing++;
   let overlap=0,diff=0;if(prior)for(let i=0;i<6;i++)if(cue[i]!==-1&&prior[i]!==-1){overlap++;diff+=Number(cue[i]!==prior[i]);}
   const changed=overlap>=3&&diff/overlap>.5;if(changed)changeSignals++;
   prior=cue.slice();
   if(opt.smooth)for(let i=0;i<6;i++)if(cue[i]!==-1)smooth[i]=opt.reset&&changed?cue[i]:.5*smooth[i]+.5*cue[i];else if(opt.reset&&changed)smooth[i]=.5;
   const observed=opt.smooth?cue.map((v,i)=>v===-1?-1:smooth[i]):cue;
   if(missing)slot=prev>=0?prev:0;
   else{
     const d=proto.map(q=>S.distance(observed,q)),min=d.length?Math.min(...d):Infinity;
     const frozen=step>=256,allowAlloc=!(frozen&&opt.freezeAll),allowUpdate=!(frozen&&(opt.freezeAll||opt.freezeUpdate));
     if(allowAlloc&&proto.length<cap&&min>.32){slot=proto.length;proto.push(cue.map(v=>v===-1?.5:v));allocations++;}
     else if(proto.length){
       let best=Infinity;for(let i=0;i<d.length;i++){const value=d[i]-(i===prev&&!(opt.change&&changed)?.10:0);if(value<best){best=value;slot=i;}}
       if(allowUpdate)for(let i=0;i<6;i++)if(cue[i]!==-1)proto[slot][i]=.92*proto[slot][i]+.08*cue[i];
     }
   }
   prev=slot;baseIds.push(slot);if(step===255)snapshot.push(JSON.stringify(proto));
   const id=opt.split?2*slot+Number(residual>0):slot;assert.ok(id>=0&&id<28&&proto.length<=cap);return id;
  },
  feedback(a,y){assert.ok(awaiting&&(a===0||a===1)&&(y===0||y===1));awaiting=false;feedbackCount++;if(opt.split)residual=.65*residual+.35*(a===1?1:-1)*(y-G[a]);},
  audit(){assert.ok(!awaiting&&feedbackCount===t);return {bank:proto.length,allocations,allMissing,changeSignals,feedbackCount,baseIds,snapshot:snapshot[0]??null};}
 };
}
function transition(ids,truth){
 let switches=0,tp=0,actual=0;
 for(let i=1;i<ids.length;i++){const a=truth[i]!==truth[i-1],b=ids[i]!==ids[i-1];actual+=Number(a);switches+=Number(b);tp+=Number(a&&b);}
 return {switches,precision:switches?tp/switches:0,recall:actual?tp/actual:0};
}
const profiles=["clean","noisy","ambiguous","interleaved","drift","reversal"],allProfiles=[...profiles,"alias"],candidates=["change","smooth","resetSmooth","split14","resetSplit14"],ablation={change:"life96",smooth:"life96",resetSmooth:"smooth",split14:"base14",resetSplit14:"reset14"};
function spec(stage,selection){
 if(stage===98)return [profiles,["life96","freeze","freezeUpdate"]];
 if(stage===99)return [profiles,["life96","change","smooth","resetSmooth"]];
 if(stage===100)return [allProfiles,["life96","base14","split14","reset14","resetSplit14"]];
 if(stage===101)return [allProfiles,["life96","change","smooth","resetSmooth","base14","split14","reset14","resetSplit14"]];
 if(stage===102){assert.ok(candidates.includes(selection.name));return [allProfiles,[...new Set(["life96",selection.name,ablation[selection.name],"oracle","dual","hash"])]];}
 throw Error("stage");
}
function evaluate(stage,source,sensory,selection=null){
 const S=setup(source,sensory),N=stage===102?32:stage===101?24:16,lo=56600+(stage-98)*100,seeds=range(N).map(i=>lo+i),[ps,arms]=spec(stage,selection),rows=[];
 let equivalence=0,prefixChecks=0,causalChecks=0,missingChecks=0;
 if(stage===98){const a=agent(S,1,"life96",[.75,.25]);assert.equal(a.assign([-1,-1,-1,-1,-1,-1]),0);a.feedback(0,1);a.assign([1,1,1,1,1,1]);a.feedback(0,1);const prev=a.audit().baseIds.at(-1);assert.equal(a.assign([-1,-1,-1,-1,-1,-1]),prev);a.feedback(0,1);missingChecks=2;}
 for(const seed of seeds)for(const p of ps){
   const {E,cues,T,codebook}=env(S,seed,p),truth=T.map(o=>o.id);let baseline=null,baseSnapshot=null;
   for(const name of arms){
     const A=agent(S,seed,name,E.global,name==="oracle"?truth:null);
     const o=S.run(seed,p,name==="dual"?"global_dual":"triple_selective",{...E,finalUseful:[]},T,A,cues),audit=A.audit();
     assert.equal(o.all.n,T.length);assert.equal(audit.feedbackCount,T.length);assert.ok(o.peak<=8&&audit.bank<=28&&o.rare.n>0&&o.late.n>0);
     if(stage===98){
       if(name==="life96"){
         baseline=o.assigned.slice(0,256);baseSnapshot=audit.snapshot;
         const map=S.mapper(S.old.base,seed,"temporal32",cues,null);assert.equal(JSON.stringify(o.assigned),JSON.stringify(map.ids));
         const historical=S.old.run(seed,p,"triple_selective",{...E,finalUseful:[]},T.map((v,i)=>({...v,id:map.ids[i]})));const {assigned,late,...rest}=o;
         assert.equal(JSON.stringify(rest),JSON.stringify(historical));equivalence++;
         const altered=cues.map((v,i)=>i<256?v:v.map(b=>b===-1?-1:1-b)),B=agent(S,seed,name,E.global);
         const pref=[];for(let i=0;i<256;i++){pref.push(B.assign(altered[i]));B.feedback(0,0);}assert.equal(JSON.stringify(pref),JSON.stringify(baseline));causalChecks++;
       }else{assert.equal(JSON.stringify(o.assigned.slice(0,256)),JSON.stringify(baseline));assert.equal(audit.snapshot,baseSnapshot);prefixChecks++;}
     }
     rows.push({seed,profile:p,arm:name,gross:o.all.reward,rare:o.rare.reward,late:o.late.reward,brier:o.all.brier,post:o.post.reward,expected:o.all.expected,evictions:o.evictions,peak:o.peak,steps:T.length,rareSteps:o.rare.n,lateSteps:o.late.n,bank:audit.bank,allocations:audit.allocations,allMissing:audit.allMissing,changeSignals:audit.changeSignals,...transition(o.assigned,truth),...S.diagnostic(o.assigned,truth)});
   }
 }
 assert.equal(rows.length,N*ps.length*arms.length);
 const lookup=new Map(rows.map(r=>[r.seed+"/"+r.profile+"/"+r.arm,r]));assert.equal(lookup.size,rows.length);
 const metrics=["gross","rare","late","brier","post","expected","evictions","purity","collision","bank","allocations","switches","precision","recall","changeSignals","steps","rareSteps","lateSteps"],means={};
 for(const p of [...ps,"pooled"])means[p]=Object.fromEntries(arms.map(a=>{const rr=rows.filter(r=>r.arm===a&&(p==="pooled"||r.profile===p));return [a,Object.fromEntries(metrics.map(k=>[k,avg(rr.map(r=>r[k]))]))];}));
 function contrast(a,b,m,profiles=ps){const d=seeds.map(seed=>avg(profiles.map(p=>lookup.get(seed+"/"+p+"/"+a)[m]-lookup.get(seed+"/"+p+"/"+b)[m]))),v=avg(d),h=(N===32?2.040:N===24?2.069:2.131)*Math.sqrt(d.reduce((z,x)=>z+(x-v)**2,0)/(N-1)/N);return {mean:v,ci:[v-h,v+h],differences:d};}
 const comparisons={};for(const a of arms)for(const b of arms)if(a!==b){const key=a+" vs "+b;comparisons[key]={};for(const p of [...ps,"pooled"])comparisons[key][p]=Object.fromEntries(["gross","rare","late","brier","purity","precision","recall","switches"].map(m=>{const {differences,...stat}=contrast(a,b,m,p==="pooled"?ps:[p]);return [m,stat];}));}
 let selected=null,gates=null,passed=false;
 if(stage===101){
   const eligible=candidates.filter(n=>means.pooled[n].gross>=means.pooled.life96.gross-.005&&means.pooled[n].rare>=means.pooled.life96.rare-.02);
   const hard=n=>avg(["interleaved","alias"].map(p=>means[p][n].rare));
   const name=(eligible.length?eligible:candidates).slice().sort((a,b)=>hard(b)-hard(a)||means.pooled[b].rare-means.pooled[a].rare||candidates.indexOf(a)-candidates.indexOf(b))[0];selected={name,eligible:eligible.includes(name),eligibleNames:eligible};
 }
 if(stage===102){
   const a=selection.name,g=(name,b,m,profiles,margin)=>({name,control:b,metric:m,profiles,margin,...contrast(a,b,m,profiles)});
   gates=[g("hard_rare_superiority","life96","rare",["interleaved","alias"],0),g("pooled_rare_NI","life96","rare",ps,-.02),g("gross_NI","life96","gross",ps,-.005),g("hard_rare_superiority_matched",ablation[a],"rare",["interleaved","alias"],0),g("noisy_ambiguous_NI","life96","rare",["noisy","ambiguous"],-.02)].map(x=>({...x,pass:x.ci[0]>x.margin}));
   gates.push({name:"selection_eligible",pass:selection.eligible},{name:"capacity_ledger",pass:rows.every(r=>r.peak<=8&&r.bank<=28&&r.rareSteps>0)});passed=gates.every(g=>g.pass);
 }
 return {stage,equivalence,prefixChecks,causalChecks,missingChecks,seeds,profiles:ps,arms,trials:rows.length,decisions:rows.reduce((s,r)=>s+r.steps,0),means,comparisons,selected,gates,passed,rows};
}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 const read=(name,pin)=>{const s=fs.readFileSync(path.join(__dirname,name),"utf8");assert.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),pin);return s;};
 const stage=Number(process.argv[2]),selection=stage===102?JSON.parse(fs.readFileSync(process.argv[3],"utf8")).selected:null;
 console.log(JSON.stringify(evaluate(stage,read("bai_life77_robustness.js",PIN77),read("bai_life91_96_sensory.js",PIN96),selection)));
}
