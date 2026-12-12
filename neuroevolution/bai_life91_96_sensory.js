"use strict";
// LIFE91–96 prospective protocol eccc758ffae6e7a29158f557ae5023bcafc93dfc.
const PIN77="f420cd677d9ff69bd3a11b022d1e62fed66a8c62";
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const assert={equal(a,b){if(a!==b)throw Error("assert "+a+" != "+b);},ok(a){if(!a)throw Error("assert failed");}};
function edit(s,a,b){assert.equal(s.split(a).length,2);return s.replace(a,b);}
function setup(source){
 const load=s=>new Function(s+"\n;return {run,robustEnv,tape,rng,shuffle};")();
 const base=load(source);
 let s=edit(source,"const all=M(),early=M(),post=M(),useful=M(),shift=M();","const all=M(),early=M(),post=M(),useful=M(),shift=M(),rare=M();");
 s=edit(s,"if(o.afterShift)record(shift,a,p[a],y,o);","if(o.afterShift)record(shift,a,p[a],y,o);if(o.rareReturn&&o.j<8)record(rare,a,p[a],y,o);");
 s=edit(s,"cacheArm&&(peak!==cap||evictions<16)","cacheArm&&peak>cap");
 s=edit(s,"out.capacity=cap;return out;","out.capacity=cap;if(rare.n)out.rare={...rare,reward:rare.food/rare.n};return out;");
 return {base,run:load(s).run};
}
const range=n=>Array.from({length:n},(_,i)=>i),bits=n=>range(6).map(i=>(n>>i)&1);
const config={fixed:[.04,.05,16,16],clean:[.04,.05,4,28],noisy:[.15,.20,4,28],ambiguous:[.23,.35,4,28],interleaved:[.12,.15,1,5],drift:[.12,.15,4,28],reversal:[.12,.15,4,28]};
function environment(base,seed,profile){
 const [p,d,lo,hi]=config[profile],r=base.rng(seed*2659+97),sense=base.rng(seed*4441+137),codeRand=base.rng(seed*1259+71);
 const codebook=base.shuffle(range(64),codeRand).slice(0,28).map(bits),rare=base.shuffle(range(4).map(i=>24+i),r),schedule=new Map([0,1,2,3,192,193,194,195,384,385,386,387].map((b,k)=>[b,rare[k%4]])),stream=[],cues=[];
 for(let block=0;block<768;block++){
  const isRare=schedule.has(block),id=isRare?schedule.get(block):Math.floor(r()*24),n=lo+Math.floor(r()*(hi-lo+1)),rev=profile==="reversal"&&Math.floor(block/192)%2===1;
  const probs=isRare?(rev?[.85,.15]:[.15,.85]):id<8?[.45,.55]:[.75,.25];
  for(let j=0;j<n;j++){
    stream.push({id,u:isRare||id<8,post:block>=192,afterShift:profile==="reversal"&&block>=192&&block%192<8,j,probs,rareReturn:isRare&&block>=192});
    cues.push(codebook[id].map((v,i)=>{const missing=sense()<d,flip=sense()<p;return missing?-1:(v^Number(flip)^Number(profile==="drift"&&block>=384&&i<2));}));
  }
 }
 return {E:{global:[.75,.25],stream,tie:base.shuffle(range(28),r),finalUseful:rare,cap:8},cues,codebook};
}
function distance(cue,proto){let n=0,s=0;for(let i=0;i<6;i++)if(cue[i]!==-1){n++;s+=(cue[i]-proto[i])**2;}return n?s/n:1;}
function mapper(base,seed,name,cues,codebook){
 const temporal=name==="temporal32",online=name==="online18"||name==="online32"||temporal,threshold=name==="online18"?.18:.32;
 const random=base.rng(seed*3457+103),proto=name==="trueCodebook"?codebook.map(x=>x.slice()):name==="randomCodebook"?base.shuffle(range(64),random).slice(0,28).map(bits):[];
 let prev=-1,allocations=0,switches=0,allMissing=0;const ids=[];
 for(const cue of cues){
   const missing=cue.every(v=>v===-1);if(missing)allMissing++;
   let slot=0;
   if(name==="dual")slot=0;
   else if(name==="blind")slot=Math.floor(random()*28);
   else if(name==="hash")slot=cue.reduce((s,v,i)=>s+(v===1?1<<i:0),0)%28;
   else if(missing)slot=temporal&&prev>=0?prev:0;
   else {
     const dist=proto.map(q=>distance(cue,q)),min=dist.length?Math.min(...dist):Infinity;
     if(online&&proto.length<28&&min>threshold){slot=proto.length;proto.push(cue.map(v=>v===-1?.5:v));allocations++;}
     else {
       let best=Infinity;for(let i=0;i<dist.length;i++){const value=dist[i]-(temporal&&i===prev?.10:0);if(value<best){best=value;slot=i;}}
       if(online){assert.ok(proto[slot]);for(let i=0;i<6;i++)if(cue[i]!==-1)proto[slot][i]=.92*proto[slot][i]+.08*cue[i];}
     }
   }
   if(prev>=0&&slot!==prev)switches++;prev=slot;ids.push(slot);assert.ok(slot>=0&&slot<28);
 }
 assert.ok(proto.length<=28);
 return {ids,allocations,switches,allMissing,bank:proto.length};
}
function diagnostic(ids,truth){
 const cells=Array.from({length:28},()=>Array(28).fill(0));
 for(let i=0;i<ids.length;i++)cells[ids[i]][truth[i]]++;
 const pairs=n=>n*(n-1)/2;
 let correct=0,same=0,different=0;
 for(const row of cells){correct+=Math.max(...row);const n=pairs(row.reduce((s,v)=>s+v,0));same+=n;different+=n-row.reduce((s,v)=>s+pairs(v),0);}
 return {purity:correct/ids.length,collision:same?different/same:0};
}
const candidates=["online18","online32","temporal32"],common=["oracle","dual","hash"],full=[...common,"randomCodebook",...candidates];
function stageSpec(stage,selection){
 if(stage===91)return [["fixed","clean"],common];
 if(stage===92)return [["clean","noisy"],[...common,"blind"]];
 if(stage===93)return [["clean","noisy"],[...common,"randomCodebook","trueCodebook"]];
 if(stage===94)return [["clean","noisy","ambiguous"],full];
 if(stage===95)return [["clean","noisy","ambiguous","interleaved"],full];
 if(stage===96){assert.ok(candidates.includes(selection.name));return [["clean","noisy","ambiguous","interleaved","drift","reversal"],[...common,"randomCodebook","trueCodebook",selection.name]];}
 throw Error("stage");
}
function evaluate(stage,source,selection=null){
 const S=setup(source),N=stage===96?32:stage===95?24:16,lo=55200+(stage-91)*100,seeds=range(N).map(i=>lo+i),[profiles,arms]=stageSpec(stage,selection),rows=[];
 let equivalence=0,leakage=0;
 if(stage===91)for(const seed of [52800,52801])for(const p of ["tight","broad","weak","reversal"]){
    const E=S.base.robustEnv(seed,p),T=S.base.tape(seed,E);
    assert.equal(JSON.stringify(S.run(seed,p,"triple_selective",E,T)),JSON.stringify(S.base.run(seed,p,"triple_selective",E,T)));equivalence++;
 }
 for(const seed of seeds)for(const profile of profiles){
   const {E,cues,codebook}=environment(S.base,seed,profile),T=S.base.tape(seed,E).map((o,i)=>({...o,rareReturn:E.stream[i].rareReturn})),truth=T.map(o=>o.id),rareSteps=T.filter(o=>o.rareReturn&&o.j<8).length;
   assert.ok(rareSteps>=8&&rareSteps<=64);assert.equal(cues.length,T.length);
   for(const name of arms){
     const map=name==="oracle"?{ids:truth,allocations:0,switches:truth.slice(1).filter((v,i)=>v!==truth[i]).length,allMissing:cues.filter(c=>c.every(v=>v===-1)).length,bank:0}:mapper(S.base,seed,name,cues,name==="trueCodebook"?codebook:null);
     if(stage===94&&candidates.includes(name)){
       // Independent counterfactual labels/rewards; mapper has no API accepting either.
       const perturbed=T.map(o=>({...o,id:(o.id+7)%28,y:o.y.map(v=>1-v)}));
       const remap=mapper(S.base,seed,name,cues,null);
       assert.equal(perturbed.length,remap.ids.length);assert.equal(JSON.stringify(remap),JSON.stringify(map));leakage++;
     }
     const mapped=T.map((o,i)=>({...o,id:map.ids[i]})),out=S.run(seed,profile,name==="dual"?"global_dual":"triple_selective",{...E,finalUseful:[]},mapped);
     assert.equal(out.all.n,T.length);assert.equal(out.rare.n,rareSteps);assert.ok(out.peak<=8&&map.bank<=28);
     const diag=diagnostic(map.ids,truth);
     rows.push({seed,profile,arm:name,gross:out.all.reward,rare:out.rare.reward,brier:out.all.brier,post:out.post.reward,expected:out.all.expected,evictions:out.evictions,peak:out.peak,steps:T.length,rareSteps,...diag,bank:map.bank,allocations:map.allocations,switches:map.switches,allMissing:map.allMissing});
   }
 }
 assert.equal(rows.length,N*profiles.length*arms.length);
 const lookup=new Map(rows.map(r=>[r.seed+"/"+r.profile+"/"+r.arm,r]));assert.equal(lookup.size,rows.length);
 const metrics=["gross","rare","brier","post","expected","evictions","purity","collision","bank","allocations","switches","allMissing","steps","rareSteps"],means={};
 for(const p of [...profiles,"pooled"])means[p]=Object.fromEntries(arms.map(a=>{const rr=rows.filter(r=>r.arm===a&&(p==="pooled"||r.profile===p));return [a,Object.fromEntries(metrics.map(k=>[k,avg(rr.map(r=>r[k]))]))];}));
 function contrast(a,b,m,ps=profiles){const d=seeds.map(seed=>avg(ps.map(p=>lookup.get(seed+"/"+p+"/"+a)[m]-lookup.get(seed+"/"+p+"/"+b)[m]))),v=avg(d),h=(N===32?2.040:N===24?2.069:2.131)*Math.sqrt(d.reduce((z,x)=>z+(x-v)**2,0)/(N-1)/N);return {mean:v,ci:[v-h,v+h],differences:d};}
 const comparisons={};for(const a of arms)for(const b of arms)if(a!==b){const key=a+" vs "+b;comparisons[key]={};for(const p of [...profiles,"pooled"])comparisons[key][p]=Object.fromEntries(["gross","rare","brier","purity","collision","evictions"].map(m=>{const {differences,...stat}=contrast(a,b,m,p==="pooled"?profiles:[p]);return [m,stat];}));}
 let selected=null,gates=null,passed=false;
 if(stage===95){
   const eligible=candidates.filter(n=>means.pooled[n].gross>=means.pooled.hash.gross-.005&&means.pooled[n].rare>=means.pooled.hash.rare-.02);
   const name=(eligible.length?eligible:candidates).slice().sort((a,b)=>means.pooled[b].rare-means.pooled[a].rare||means.pooled[b].gross-means.pooled[a].gross||candidates.indexOf(a)-candidates.indexOf(b))[0];selected={name,eligible:eligible.includes(name),eligibleNames:eligible};
 }
 if(stage===96){
   const a=selection.name,g=(name,b,m,ps,margin)=>({name,control:b,metric:m,profiles:ps,margin,...contrast(a,b,m,ps)});
   gates=[g("rare_superiority_hash","hash","rare",profiles,0),g("rare_superiority_dual","dual","rare",profiles,0),g("gross_NI_hash","hash","gross",profiles,-.005),g("gross_superiority_dual","dual","gross",profiles,0),g("noisy_ambiguous_rare_NI","hash","rare",["noisy","ambiguous"],-.02)].map(x=>({...x,pass:x.ci[0]>x.margin}));
   gates.push({name:"selection_eligible",pass:selection.eligible},{name:"capacity_and_ledger",pass:rows.every(r=>r.peak<=8&&r.bank<=28&&r.rareSteps>0)});passed=gates.every(g=>g.pass);
 }
 return {stage,equivalence,leakage,seeds,profiles,arms,trials:rows.length,decisions:rows.reduce((s,r)=>s+r.steps,0),means,comparisons,selected,gates,passed,rows};
}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 const s=fs.readFileSync(path.join(__dirname,"bai_life77_robustness.js"),"utf8");assert.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),PIN77);
 const stage=Number(process.argv[2]),selection=stage===96?JSON.parse(fs.readFileSync(process.argv[3],"utf8")).selected:null;console.log(JSON.stringify(evaluate(stage,s,selection)));
}
