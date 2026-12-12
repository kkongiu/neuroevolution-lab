"use strict";
// Controlled bridge only. See docs/BAI_LIFE63_68_CONTROLLED_PROTOCOL.md.
const ARMS={63:["instinct","fixed_decay","triple","F65_readout","hybrid","frozen_F65_readout"],64:["instinct","fixed_decay","triple","F65_readout","hybrid","frozen_F65_readout"],65:["triple","triple_utility","triple_age","triple_random","fixed_decay","hybrid"],66:["triple","triple_utility","triple_age","triple_random","fixed_decay","hybrid"],67:["triple","triple_utility","triple_age","triple_random","fixed_decay","hybrid"],68:["triple","hybrid","F65_readout","frozen_F65_readout","tanh","GRU","LSTM","fixed_decay"]};
const H=360, REGIMES=["recurring","lifetime"];
function rng(seed){let x=seed>>>0;return ()=>{x=(x+0x6D2B79F5)>>>0;let z=x;z=Math.imul(z^(z>>>15),z|1);z^=z+Math.imul(z^(z>>>7),z|61);return ((z^(z>>>14))>>>0)/4294967296;};}
const avg=x=>x.reduce((a,b)=>a+b,0)/x.length;
const sigmoid=x=>1/(1+Math.exp(-x));
const ll=(p,y)=>Math.log(y?p:1-p);
const norm=x=>{const z=x.reduce((a,b)=>a+b,0);if(!(z>0))throw Error("norm");return x.map(v=>v/z);};
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const dist=(a,b)=>Number((a&1)!==(b&1))+Number((a&2)!==(b&2));
function world(seed,regime,n){
 const r=rng(seed*7919+191), patches=[0,1,2,3], sig=[0,1,2,3];
 for(const a of [patches,sig])for(let i=3;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}
 const sequence=regime==="recurring"?[0,1,0,1,0,1]:[0,1,2,3,0,1];
 const starts=Array.from({length:n},()=>Math.floor(r()*4));
 const draws=Array.from({length:H},(_,t)=>{const k=sequence[Math.floor(t/60)],best=patches[k],cue=sig[k]^(r()<.2?1:0)^(r()<.2?2:0);return {best,cue,agents:Array.from({length:n},()=>({food:Array.from({length:4},()=>r()),danger:Array.from({length:4},()=>r()),eps:r(),pick:r(),tie:r()}))};});
 return {starts,draws};
}
function reservoir(kind,seed,coreFactory){
 const r=rng(seed*1237+917),n=16;
 let h=Array(n).fill(0),cell=Array(n).fill(0),net=null;
 if(kind==="F65_readout"||kind==="hybrid"||kind==="frozen_F65_readout")net=coreFactory().make(n,"ring",seed*13+1,{scales:3});
 const gates=kind==="GRU"?3:kind==="LSTM"?4:1;
 const mats=Array.from({length:gates},()=>Array.from({length:n},()=>Array.from({length:n+4},()=> (r()*2-1)*Math.sqrt(3/(n+4)))));
 const read=Array.from({length:4},()=>Array(n+1).fill(0));
 let features=Array(n+1).fill(0),ticks=0;
 function step(input){
   ticks++;
   if(net){const clamp=Array(n).fill(null);input.forEach((v,i)=>clamp[i]=v);net.step({clamp,supply:12,mode:"none",grow:false,freeze:kind==="frozen_F65_readout",reserveActivation:true});h=Array.from(net.s);}
   else if(kind==="tanh")h=mats[0].map(w=>Math.tanh(dot(w,[...input,...h])));
   else if(kind==="GRU"){const x=[...input,...h],z=mats[0].map(w=>sigmoid(dot(w,x))),reset=mats[1].map(w=>sigmoid(dot(w,x))),candidate=mats[2].map(w=>Math.tanh(dot(w,[...input,...h.map((v,j)=>v*reset[j])])));h=h.map((v,j)=>(1-z[j])*v+z[j]*candidate[j]);}
   else if(kind==="LSTM"){const x=[...input,...h],i=mats[0].map(w=>sigmoid(dot(w,x))),f=mats[1].map(w=>sigmoid(dot(w,x)+1)),o=mats[2].map(w=>sigmoid(dot(w,x))),g=mats[3].map(w=>Math.tanh(dot(w,x)));cell=cell.map((v,j)=>f[j]*v+i[j]*g[j]);h=cell.map((v,j)=>o[j]*Math.tanh(v));}
   features=[1,...h];
 }
 function predict(k){return sigmoid(dot(read[k],features));}
 function learn(k,y){const p=predict(k);for(let j=0;j<features.length;j++)read[k][j]+=.15*(y-p)*features[j];}
 function stats(){if(!net)return {ticks,internalCost:0,internalAudits:0};const z=net.stats();if(z.audits!==ticks)throw Error("core audit coverage");return {ticks,internalCost:z.cost,internalAudits:z.audits,internalSignals:z.signals};}
 return {step,predict,learn,stats};
}
function agent(arm,seed,start,stage,coreFactory){
 const triple=arm.startsWith("triple")||arm==="hybrid", recycling=arm==="triple_utility"||arm==="triple_age"||arm==="triple_random";
 const usesReservoir=["F65_readout","hybrid","frozen_F65_readout","tanh","GRU","LSTM"].includes(arm);
 const res=usesReservoir?reservoir(arm,seed,coreFactory):null,pr=rng(seed*2137+983),rr=rng(seed*877+123);
 const bank=Array.from({length:8},()=>Array.from({length:4},()=>({n:2,s:1+(pr()*2-1)*.1})));
 const mem=Array.from({length:4},()=>({n:0,s:0,nf:0,sf:0,t:0}));
 const utility=Array(8).fill(0),usage=Array(8).fill(0),lastUsed=Array(8).fill(0),scores=[0,0,0],weightsSum=[0,0,0];
 let belief=Array(8).fill(1/8),patch=start,energy=18,alive=true,last=0,steps=0,food=0,cost=0,dangerCost=0,spill=0,returnFood=0,recycles=0,moves=0,pre=null,deadAt=null,visited=new Set([start]);
 const weights=()=>{const z=Math.max(...scores);return norm(scores.map(x=>Math.exp(3*(x-z))));};
 function trace(k,t){const m=mem[k],f=2**(-(t-m.t)/20),nf=m.nf*f,sf=m.sf*f;return {nf,sf,fast:(sf+1)/(nf+2),slow:(m.s+1)/(m.n+2)};}
 function pp(j,k){const m=bank[j][k];return (m.s+1)/(m.n+2);}
 function experts(k,t){const q=trace(k,t);return [belief.reduce((s,p,j)=>s+p*pp(j,k),0),q.fast,q.slow];}
 function choose(t,cue,d){
   if(!alive)return null;
   if(res)res.step([cue&1?1:-1,cue&2?1:-1,last?1:-1,energy<9?1:-1]);
   if(triple)belief=norm(belief.map((p,j)=>{const z=dist(j%4,cue);return (.98*p+.02/8)*.2**z*.8**(2-z);}));
   const choices=[patch,(patch+3)%4,(patch+1)%4],random=choices[Math.floor(d.pick*3)],w=triple?weights():null;
   function predict(k){const q=trace(k,t);if(triple){const v=dot(w,experts(k,t));return res?.5*v+.5*res.predict(k):v;}return res?res.predict(k):q.fast;}
   function score(k){const q=trace(k,t),m=mem[k],bonus=triple?(1-w[2])*.4/Math.sqrt(1+q.nf)+w[2]*.4/Math.sqrt(1+m.n):.4/Math.sqrt(1+q.nf);return (predict(k)+bonus)/(k===patch?1:1.25);}
   let dest;
   if(d.eps<.1)dest=random;
   else if(arm==="instinct")dest=last?patch:choices[1+Math.floor(d.pick*2)];
   else{const sc=choices.map(score),top=Math.max(...sc),ties=choices.filter((_,i)=>Math.abs(sc[i]-top)<1e-12);dest=ties[Math.floor(d.tie*ties.length)];}
   pre={dest,w,ex:triple?experts(dest,t):null,q:trace(dest,t)};
   return dest;
 }
 function feedback(t,y,hazard){
   if(!alive||!pre)throw Error("feedback");
   const {dest,w,ex,q}=pre,m=mem[dest];
   if(triple){
     for(let j=0;j<3;j++){weightsSum[j]+=w[j];scores[j]=.95*scores[j]+ll(ex[j],y);}
     const oldPred=bank.map((_,j)=>pp(j,dest));
     belief=norm(belief.map((p,j)=>p*(y?oldPred[j]:1-oldPred[j])));
     const assign=norm(belief.map(p=>p*p)),winner=belief.indexOf(Math.max(...belief));lastUsed[winner]=t;
     for(let j=0;j<8;j++){const b=bank[j][dest];utility[j]=.95*utility[j]+.05*assign[j]*(ll(oldPred[j],y)-ll(q.fast,y));usage[j]=.95*usage[j]+.05*assign[j];b.n+=assign[j];b.s+=assign[j]*y;}
     if(recycling&&(steps+1)%60===0){
       const low=usage.map((v,j)=>v<.15?j:-1).filter(j=>j>=0),eligible=low.filter(j=>utility[j]<-.005);
       if(eligible.length){
         let j=arm==="triple_utility"?eligible.reduce((a,b)=>utility[b]<utility[a]?b:a):arm==="triple_age"?low.reduce((a,b)=>lastUsed[b]<lastUsed[a]?b:a):low[Math.floor(rr()*low.length)];
         for(const b of bank[j]){b.n=2;b.s=1;}
         utility[j]=0;usage[j]=0;lastUsed[j]=t;belief[j]=1/8;belief=norm(belief);recycles++;
       }
     }
   }
   if(res)res.learn(dest,y);
   mem[dest]={n:m.n+1,s:m.s+y,nf:q.nf+1,sf:q.sf+y,t};
   const moved=dest!==patch,expense=(moved?1.25:1)+hazard;
   steps++;food+=y;cost+=expense;dangerCost+=hazard;moves+=Number(moved);visited.add(dest);
   if(t>=240&&t%60<30)returnFood+=y;
   if(stage>=64){const v=energy+3*y-expense;spill+=Math.max(0,v-30);energy=Math.min(30,v);if(energy<=0){alive=false;deadAt=t;}}
   patch=dest;last=y;pre=null;
 }
 function finish(){
   if(stage>=64&&Math.abs(18+3*food-cost-spill-energy)>1e-8)throw Error("organism energy ledger");
   const z=res?res.stats():{ticks:0,internalCost:0,internalAudits:0};
   return {steps,food,cost,dangerCost,energy,spill,alive:Number(alive),returnFood,recycles,moves,deadAt,visited:visited.size,weights:triple?weightsSum.map(x=>x/Math.max(1,steps)):null,...z};
 }
 return {choose,feedback,finish};
}
function trial(stage,seed,regime,arm,W,coreFactory){
 const n=stage===67?2:1,agents=Array.from({length:n},(_,i)=>agent(arm,seed*7+i+1,W.starts[i],stage,coreFactory));
 for(let t=0;t<H;t++){
   const d=W.draws[t],dest=agents.map((a,i)=>a.choose(t,d.cue,d.agents[i])),taken=new Set();
   for(let z=0;z<n;z++){const i=(z+t)%n,k=dest[i];if(k===null)continue;const draw=d.agents[i],good=k===d.best;let y=Number(draw.food[k]<(good?.75:.20));if(n>1&&taken.has(k))y=0;if(y)taken.add(k);const hazard=stage>=64&&draw.danger[k]<(good?.02:.10)?3:0;agents[i].feedback(t,y,hazard);}
 }
 const details=agents.map(a=>a.finish()),sum=k=>details.reduce((s,x)=>s+x[k],0),cost=sum("cost"),food=sum("food");
 return {stage,seed,regime,arm,food,cost,eff:food/cost,survival:sum("alive")/n,returnScore:sum("returnFood")/(60*n),steps:sum("steps"),scheduled:H*n,energy:sum("energy")/n,dangerCost:sum("dangerCost"),recycles:sum("recycles"),internalCost:sum("internalCost"),internalAudits:sum("internalAudits"),moves:sum("moves"),details};
}
function aggregate(stage,rows){
 const arms=ARMS[stage],seeds=Array.from({length:16},(_,i)=>45000+stage*100+i);
 if(rows.length!==32*arms.length||new Set(rows.map(r=>r.seed+"/"+r.regime+"/"+r.arm)).size!==rows.length)throw Error("coverage");
 const lookup=new Map(rows.map(r=>[r.seed+"/"+r.regime+"/"+r.arm,r])),means={};
 for(const regime of [...REGIMES,"all"]){means[regime]={};for(const arm of arms){const rr=rows.filter(r=>r.arm===arm&&(regime==="all"||r.regime===regime));means[regime][arm]=Object.fromEntries(["eff","survival","returnScore","steps","energy","food","cost","dangerCost","recycles","internalCost","internalAudits","moves"].map(k=>[k,avg(rr.map(r=>r[k]))]));}}
 function contrast(a,b,k,rs=REGIMES){const ds=seeds.map(seed=>avg(rs.map(r=>lookup.get(seed+"/"+r+"/"+a)[k]-lookup.get(seed+"/"+r+"/"+b)[k]))),m=avg(ds),se=Math.sqrt(ds.reduce((s,x)=>s+(x-m)**2,0)/15/16);return {mean:m,ci:[m-2.131*se,m+2.131*se],differences:ds};}
 const specs={
  63:[["hybrid","triple","eff",0],["F65_readout","frozen_F65_readout","eff",0]],
  64:[["hybrid","triple","eff",0],["hybrid","triple","survival",-.10]],
  65:[["triple_utility","triple","eff",0],["triple_utility","triple_age","eff",0],["triple_utility","triple_random","eff",0]],
  66:[["triple_utility","triple","returnScore",0,["lifetime"]],["triple_utility","triple","eff",-.025]],
  67:[["triple_utility","triple","eff",0],["triple_utility","triple","survival",-.10]],
  68:[["triple","GRU","eff",0],["triple","LSTM","eff",0],["hybrid","frozen_F65_readout","eff",0]]
 }[stage];
 const gates=specs.map(([a,b,k,margin,rs])=>({a,b,k,margin,regimes:rs||REGIMES,...contrast(a,b,k,rs)})).map(g=>({...g,pass:g.ci[0]>g.margin}));
 return {stage,means,gates,passed:gates.filter(g=>g.pass).length,total:gates.length,promote:gates.every(g=>g.pass),trials:rows.length,scheduled:rows.reduce((s,r)=>s+r.scheduled,0),decisions:rows.reduce((s,r)=>s+r.steps,0),internalAudits:rows.reduce((s,r)=>s+r.internalAudits,0)};
}
function runStage(stage,coreFactory){
 const rows=[],n=stage===67?2:1;for(let i=0;i<16;i++){const seed=45000+stage*100+i;for(const regime of REGIMES){const W=world(seed,regime,n);for(const arm of ARMS[stage])rows.push(trial(stage,seed,regime,arm,W,coreFactory));}}
 return {rows,summary:aggregate(stage,rows)};
}
if(typeof require!=="undefined"&&require.main===module){const core=require("./bai_life25_f65_core.js");for(let s=63;s<=68;s++)console.log(JSON.stringify(runStage(s,core)));}
